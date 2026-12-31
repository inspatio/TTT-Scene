"""DMD rollout/replay with generated burn-in and camera-selected history.

The source DMD step sampling, re-noising and blockwise gradient boundary are
preserved. History is a detached immutable rollout snapshot during replay.
"""
from contextlib import nullcontext
from utils.context_activation_store import ContextActivationStore

import torch

from trainer.self_forcing_pipeline import SelfForcingTrainingPipeline
from utils.related_block_selector import select_related_blocks, gather_blocks, clear_related_cache, gather_history_camera
from wan.tttlinear.cache_utils import FSDPOpaqueCache


class PastAugSelfForcingPipeline(SelfForcingTrainingPipeline):
    def __init__(self, denoising_step_list, scheduler, generator,
                 num_frame_per_block=3, same_step_across_blocks=False,
                 last_step_only=False, num_blocks=7, t2v_mode=False,
                 burnin_shift_target_freqs=False, context_activation_cpu_offload=False,
                 context_gpu_budget_gib=8, context_cpu_budget_gib=96,
                 context_gpu_headroom_gib=40):
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = list(denoising_step_list)
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list.pop()
        self.num_frame_per_block = num_frame_per_block
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.num_blocks = num_blocks
        self.t2v_mode = t2v_mode
        self.burnin_shift_target_freqs = bool(burnin_shift_target_freqs)
        self.context_activation_cpu_offload = bool(context_activation_cpu_offload)
        self.context_store_options = dict(gpu_budget_gib=context_gpu_budget_gib,
                                          cpu_budget_gib=context_cpu_budget_gib,
                                          gpu_headroom_gib=context_gpu_headroom_gib)
        self.frame_seq_length = 1560
        self.total_frames = self.num_blocks * self.num_frame_per_block
        self.exact_kv_cache = None
        self.linear_kv_cache = None  # TTT state shares the opaque per-layer cache.
        self.debug_print_max_steps = 2
        self.retrieval_config = dict(generator.retrieval_config)

    @property
    def suffix(self):
        return '_t2v' if self.t2v_mode else ''

    def _initialize_kv_cache(self, batch_size, dtype, device):
        config = self.generator.model.config
        size = self.frame_seq_length * self.num_frame_per_block
        shape = (batch_size, size, config.num_attention_heads, config.attention_head_dim)
        caches = []
        for block in self.generator.model.blocks:
            names = ['ref_k', 'ref_v']
            # Sanalast removes direct last K/V from mixed-layer Softmax. Pure
            # Softmax layers retain exact last K/V; TTT-MLP layers use their
            # recurrent state plus a projected last-K convolution prefix.
            attention_mode = getattr(block.attn1, 'attention_mode', 'softmax')
            if attention_mode == 'softmax' or getattr(block.attn1, 'ttt_query_conditioning', False):
                names += ['target_k', 'target_v']
            caches.append(FSDPOpaqueCache({
                name: torch.zeros(shape, device=device, dtype=dtype) for name in names
            }))
        self.exact_kv_cache = caches

    def clear_kv_cache(self):
        self.exact_kv_cache = None
        self.linear_kv_cache = None

    def apply_burnin_from_batch(self, batch, **conditional_dict):
        burnin_blocks = int(batch.get('burnin_blocks' + self.suffix, 0))
        if not burnin_blocks:
            return
        history = batch['pastaug_history' + self.suffix]
        selections = batch['pastaug_selections' + self.suffix]
        for index in range(burnin_blocks):
            self._prepare_block(
                index,
                batch,
                history,
                selections[index],
                conditional_dict,
                track_grad=False,
            )

    def _conditions(self, batch, frames, device, dtype):
        if self.t2v_mode:
            return None
        conditions = batch.get('fullkv_conditions')
        if conditions is None:
            conditions = {
                'image_latent': batch['image_latent'],
                'render_latent': batch['render_latent'],
                'camera': self._build_scope_camera_embedding(
                    batch, latent_frames=frames, device=device, dtype=dtype),
            }
        if any(value.shape[1] != frames for value in conditions.values()):
            raise ValueError('Full video conditions must cover burn-in and training frames')
        return conditions

    @staticmethod
    def _build_scope_camera_embedding(batch, latent_frames, device, dtype):
        from wan.tttlinear.scope_rt import build_scope_rt_from_batch
        return build_scope_rt_from_batch(batch, latent_frames, device, dtype)

    def _selection(self, batch, block_index, frames, device):
        if not getattr(self.generator.model.config, "retrieval_enabled", True):
            return None
        geometry = batch.get('fullkv_geometry')
        if geometry is not None:
            w2c = geometry['w2c'][:, :frames].to(device=device, dtype=torch.float32)
            intrinsics = geometry['intrinsics'][:, :frames].to(device=device, dtype=torch.float32)
            height, width = int(geometry['height']), int(geometry['width'])
        else:
            camera_key = ('target_extrinsics_recam' if 'target_extrinsics_recam' in batch
                          else 'target_extrinsics')
            w2c = batch[camera_key][:, ::4][:, :frames].to(device=device, dtype=torch.float32)
            intrinsics = batch['intrinsics'][:, ::4][:, :frames].to(device=device, dtype=torch.float32)
            height, width = batch['target_video'].shape[-2:]
        if w2c.shape[1] != frames or intrinsics.shape[1] != frames:
            raise ValueError('Camera and intrinsics must cover all latent frames')
        return select_related_blocks(w2c, intrinsics, block_index, self.num_frame_per_block,
                                     height, width, **self.retrieval_config)

    def _gather_history(self, values, indices):
        return gather_blocks(values.permute(0, 2, 1, 3, 4), indices,
                             self.num_frame_per_block).permute(0, 2, 1, 3, 4).detach().clone()

    def _prepare_block(self, block_index, batch, history, selection, conditioning, *, track_grad):
        """Commit previous history once, then encode replaceable related KV."""
        chunk = self.num_frame_per_block
        start = block_index * chunk
        stop = start + chunk
        device, dtype = history.device, history.dtype
        previous = history[:, start-chunk:start].detach().clone() if block_index else None
        conditions = self._conditions(batch, history.shape[1], device, dtype)
        reference = render = camera = None
        if conditions is not None:
            reference = conditions['image_latent'][:, start:stop].to(device=device, dtype=dtype)
            render = conditions['render_latent'][:, start:stop].to(device=device, dtype=dtype)
            camera = conditions['camera'].to(device=device, dtype=dtype)
        times = torch.zeros(history.shape[0], chunk, device=device, dtype=torch.long)
        clear_related_cache(self.exact_kv_cache)
        common = dict(conditional_dict=conditioning, timestep=times, cache=self.exact_kv_cache,
                      freqs_offset=start, has_reference=not self.t2v_mode,
                      differentiable_ttt_write=track_grad)
        # Cache writes cannot be checkpoint-replayed: they mutate recurrent state.
        # Keep their autograd graph, but store saved tensors losslessly on CPU.
        # Live KV/TTT state stays on the GPU and retains its gradient connections.
        offload = (track_grad and torch.is_grad_enabled()
                   and self.context_activation_cpu_offload and history.is_cuda)
        saved_tensors = ContextActivationStore(**self.context_store_options) if offload else nullcontext()
        with saved_tensors, nullcontext() if track_grad else torch.no_grad():
            if previous is not None:
                self.generator(noisy_image_or_video=previous,
                               reference_latent_input=reference,
                               cam_emb=(camera[:, start-chunk:start] if camera is not None
                                   and ((getattr(self.generator.model.config, 'ttt_query_conditioning', False)
                                         and getattr(self.generator.model.config, 'ttt_camera_mode', 'q') == 'qk')
                                        or getattr(self.generator.model.config, 'softmax_history_camera', False)) else None),
                               cache_phase='context_target' if self.t2v_mode else 'context',
                               cache_tokens=0, **common)
            elif reference is not None:
                self.generator(noisy_image_or_video=reference,
                               cache_phase='context_ref', cache_tokens=0, **common)

        # All FSDP ranks must execute the same related-context forward, even
        # when their camera retrieval misses. Invalid slots are cleared below.
        if getattr(self.generator.model.config, "retrieval_enabled", True) and selection is not None and (block_index >= 1 if selection.index.ndim == 2 else block_index >= 2):
            if selection.index.ndim == 2:
                if bool((selection.index < 0).any()) or bool((selection.index >= start-1).any()):
                    raise ValueError('Retrieved frames must precede the recent anchor')
            elif bool((selection.index[selection.valid] < 0).any()) or bool((selection.index > block_index-2).any()):
                raise ValueError('Retrieval must exclude previous/current/future blocks')
            related = self._gather_history(history, selection.index)
            related_render = self._gather_history(
                conditions['render_latent'].to(device=device, dtype=dtype), selection.index)
            with torch.no_grad():
                self.generator(noisy_image_or_video=related, conditional_dict=conditioning,
                               timestep=torch.zeros(related.shape[:2], device=device, dtype=torch.long),
                               cache=self.exact_kv_cache, cache_phase='context_related',
                               cache_tokens=0, render_latent_input=related_render,
                               cam_emb=(gather_history_camera(camera, selection.index, chunk)
                                   if getattr(self.generator.model.config, "softmax_history_camera", False) else None),
                               freqs_offset=start, has_reference=True)
            if not bool(selection.valid.all()):
                clear_related_cache(self.exact_kv_cache)
        return dict(cache=self.exact_kv_cache, cache_phase='predict',
                    cache_tokens=self.frame_seq_length * chunk if block_index else 0,
                    render_latent_input=render, cam_emb=camera[:, start:stop] if camera is not None else None,
                    freqs_offset=start, has_reference=not self.t2v_mode)

    @torch.no_grad()
    def inference_with_trajectory(self, noise, batch, debug_step=None, burnin_blocks=0, step_noise=None, **conditional_dict):
        batch_size, frames = noise.shape[:2]
        chunk = self.num_frame_per_block
        burnin_blocks = int(burnin_blocks)
        if frames % chunk or frames <= 0 or burnin_blocks < 0:
            raise ValueError('Invalid augmented video or burn-in length')
        if burnin_blocks and not self.burnin_shift_target_freqs:
            raise ValueError('Generated burn-in requires continuous target positions')
        if self.t2v_mode and burnin_blocks:
            raise ValueError('The T2V branch has no burn-in')
        if batch_size != 1:
            raise ValueError('Camera retrieval currently requires batch_size=1 per rank')
        burnin_frames = burnin_blocks * chunk
        gt_prefix = batch.get('gt_burnin_prefix') if batch.get('use_gt_burnin', False) else None
        if gt_prefix is not None:
            if burnin_blocks != 7 or gt_prefix.shape != (batch_size, burnin_frames, *noise.shape[2:]):
                raise ValueError('GT prefix must cover exactly the seven burn-in blocks')
            gt_prefix = gt_prefix.to(device=noise.device, dtype=noise.dtype).detach()
        elif batch.get('use_gt_burnin', False):
            raise ValueError('GT prefix requested but missing')
        batch['burnin_prefix_source'] = 'paired_target_gt' if gt_prefix is not None else 'current_generator'

        self.total_frames = burnin_frames + frames
        patch = self.generator.model.config.patch_size
        self.frame_seq_length = (noise.shape[-2] // patch[1]) * (noise.shape[-1] // patch[2])
        self._initialize_kv_cache(batch_size, noise.dtype, noise.device)
        exits = self.generate_step_list(frames // chunk, len(self.denoising_step_list), noise.device, sync=True)
        history = noise.new_zeros(batch_size, self.total_frames, *noise.shape[2:])
        noise_before = torch.zeros_like(noise)
        selections = []
        for index in range(self.total_frames // chunk):
            selection = (
                None
                if self.t2v_mode
                else self._selection(batch, index, self.total_frames, noise.device)
            )
            selections.append(selection)
            kwargs = self._prepare_block(
                index, batch, history, selection, conditional_dict, track_grad=False
            )
            start, stop = index * chunk, (index+1) * chunk
            train_index = index - burnin_blocks
            if train_index < 0:
                noisy = torch.randn_like(noise[:, :chunk])
                steps = self.denoising_step_list
            else:
                train_start = train_index * chunk
                noisy = noise[:, train_start:train_start + chunk]
                steps = self.denoising_step_list[:exits[train_index]+1]
            for step_index, step in enumerate(steps):
                times = torch.full((batch_size, chunk), step, device=noise.device, dtype=torch.long)
                _, prediction = self.generator(noisy_image_or_video=noisy, conditional_dict=conditional_dict,
                                               timestep=times, **kwargs)
                if step_index == len(steps)-1:
                    if train_index >= 0:
                        train_start = train_index * chunk
                        noise_before[:, train_start:train_start + chunk] = noisy
                else:
                    noisy = self.scheduler.add_noise(
                        prediction.flatten(0, 1), (step_noise(index, step_index, prediction.flatten(0, 1))
                                                   if step_noise else torch.randn_like(prediction.flatten(0, 1))),
                        steps[step_index+1] * torch.ones(batch_size*chunk, device=noise.device, dtype=torch.long)
                    ).unflatten(0, prediction.shape[:2])
            # Keep the ordinary predictions / random draws for paired main RNG.
            # Only commit GT in the prefix; all target blocks remain generated.
            history[:, start:stop] = (gt_prefix[:, start:stop]
                                     if gt_prefix is not None and train_index < 0 else prediction)
        output = history[:, burnin_frames:].detach().clone()
        batch['noise'+self.suffix] = noise_before.detach()
        batch['output'+self.suffix] = output
        # DMD overwrites output during block replay. Keep this independent so
        # previous/retrieved history is exactly the original rollout history.
        batch['pastaug_history'+self.suffix] = history.detach().clone()
        batch['pastaug_selections'+self.suffix] = selections
        batch['burnin_output'+self.suffix] = history[:, :burnin_frames].detach().clone()
        batch['timestep'+self.suffix] = (self.denoising_step_list[exits[0]] if self.same_step_across_blocks
                                        else torch.tensor(exits, device=noise.device, dtype=torch.long))
        batch['burnin_blocks'+self.suffix] = burnin_blocks
        batch['target_freqs_base_blocks'+self.suffix] = burnin_blocks
        if not self.same_step_across_blocks:
            lower, upper = None, None
        else:
            def index_of(step):
                return 1000 - torch.argmin((self.scheduler.timesteps.to(noise.device) - step).abs()).item()
            lower = index_of(self.denoising_step_list[exits[0]])
            upper = 0 if exits[0] == len(self.denoising_step_list)-1 else index_of(self.denoising_step_list[exits[0]+1])
        return output, lower, upper

    def inference_block_train(self, block_index, batch, debug_step=None, **conditional_dict):
        chunk = self.num_frame_per_block
        noisy = batch['noise'+self.suffix][:, block_index*chunk:(block_index+1)*chunk]
        step = batch['timestep'+self.suffix]
        if torch.is_tensor(step) and step.ndim > 0:
            step = self.denoising_step_list[int(step[block_index].item())]
        history = batch['pastaug_history'+self.suffix]
        burnin_blocks = int(batch['burnin_blocks'+self.suffix])
        global_index = burnin_blocks + block_index
        selection = batch['pastaug_selections'+self.suffix][global_index]
        kwargs = self._prepare_block(
            global_index,
            batch,
            history,
            selection,
            conditional_dict,
            track_grad=(block_index > 0 or burnin_blocks == 0),
        )
        times = torch.full(noisy.shape[:2], step, device=noisy.device, dtype=torch.long)
        _, prediction = self.generator(noisy_image_or_video=noisy, conditional_dict=conditional_dict,
                                       timestep=times, **kwargs)
        return prediction
