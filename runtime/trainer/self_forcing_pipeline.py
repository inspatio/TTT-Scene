from contextlib import nullcontext
from typing import List

import torch
import torch.distributed as dist

from utils.scheduler import SchedulerInterface
from utils.wan_wrapper import WanDiffusionWrapper


def denoise_block(
    generator,
    scheduler,
    noisy_input,
    conditional_dict,
    exact_kv_cache,
    linear_kv_cache=None,
    *,
    context_frames=None,
    context_no_grad=True,
    context_freqs_offset=0,
    context_kv_size_0=0,
    linear_context_frames=None,
    linear_context_no_grad=True,
    linear_context_freqs_offset=0,
    render_block=None,
    cam_emb_block=None,
    denoising_kv_size=0,
    denoising_kv_size_0=0,
    denoising_steps=None,
    track_last_step_grad=True,
    freqs_offset=0,
    linear_freqs_offset=None,
):
    batch_size, num_frames = noisy_input.shape[:2]
    device = noisy_input.device
    noise_before_last_step = None

    if context_frames is not None:
        times_zero = torch.zeros([context_frames.shape[0], context_frames.shape[1]], device=device, dtype=torch.int64)
        context_manager = torch.no_grad() if context_no_grad else nullcontext()
        with context_manager:
            generator(
                noisy_image_or_video=context_frames,
                conditional_dict=conditional_dict,
                timestep=times_zero,
                exact_kv_cache=exact_kv_cache,
                linear_kv_cache=None,
                kv_size=(context_kv_size_0, -1),
                render_latent_input=render_block,
                freqs_offset=context_freqs_offset,
            )

    if linear_context_frames is not None:
        times_zero = torch.zeros(
            [linear_context_frames.shape[0], linear_context_frames.shape[1]],
            device=device,
            dtype=torch.int64,
        )
        context_manager = torch.no_grad() if linear_context_no_grad else nullcontext()
        with context_manager:
            generator(
                noisy_image_or_video=linear_context_frames,
                conditional_dict=conditional_dict,
                timestep=times_zero,
                exact_kv_cache=None,
                linear_kv_cache=linear_kv_cache,
                kv_size=(0, -1),
                render_latent_input=None,
                freqs_offset=linear_context_freqs_offset,
                linear_freqs_offset=linear_context_freqs_offset,
            )

    for index, current_timestep in enumerate(denoising_steps):
        is_last_step = index == len(denoising_steps) - 1
        timestep = torch.full(
            [batch_size, num_frames],
            fill_value=current_timestep,
            device=device,
            dtype=torch.int64,
        )
        context_manager = nullcontext() if (is_last_step and track_last_step_grad) else torch.no_grad()
        with context_manager:
            _, denoised_pred = generator(
                noisy_image_or_video=noisy_input,
                conditional_dict=conditional_dict,
                timestep=timestep,
                exact_kv_cache=exact_kv_cache,
                linear_kv_cache=linear_kv_cache,
                kv_size=(denoising_kv_size_0, denoising_kv_size),
                render_latent_input=render_block,
                cam_emb=cam_emb_block,
                freqs_offset=freqs_offset,
                linear_freqs_offset=linear_freqs_offset,
            )

        if is_last_step:
            noise_before_last_step = noisy_input.clone()
        else:
            next_timestep = denoising_steps[index + 1]
            noisy_input = scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                next_timestep * torch.ones([batch_size * num_frames], device=device, dtype=torch.long),
            ).unflatten(0, denoised_pred.shape[:2])

    return denoised_pred, noise_before_last_step


class SelfForcingTrainingPipeline:
    def __init__(
        self,
        denoising_step_list: List[int],
        scheduler: SchedulerInterface,
        generator: WanDiffusionWrapper,
        num_frame_per_block=3,
        same_step_across_blocks: bool = False,
        last_step_only: bool = False,
        num_blocks: int = 4,
        t2v_mode: bool = False,
        burnin_shift_target_freqs: bool = False,
    ):
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = list(denoising_step_list)
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]

        self.num_transformer_blocks = len(self.generator.model.blocks)
        self.num_heads = self.generator.model.config.num_heads
        self.head_dim = self.generator.model.config.dim // self.num_heads
        self.linear_history_ratio = float(getattr(self.generator.model.config, "linear_history_ratio", 0.0))
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.num_blocks = num_blocks
        self.t2v_mode = t2v_mode
        self.burnin_shift_target_freqs = bool(burnin_shift_target_freqs)
        self.exact_kv_cache = None
        self.linear_kv_cache = None
        self._burnin_recent = None
        self.kv_cache_size = self.frame_seq_length * 6
        self.debug_print_max_steps = 2

    def _get_ref_freqs_offset(self):
        return 0

    def _get_recent_freqs_offset(self):
        return self.num_frame_per_block

    def _get_current_freqs_offset(self):
        return self.num_frame_per_block * 2

    def _get_video_block_freqs_offset(self, block_index: int):
        return block_index * self.num_frame_per_block

    def _get_target_block_index(self, block_index: int, target_freqs_base_blocks: int = 0):
        if self.burnin_shift_target_freqs:
            return int(target_freqs_base_blocks) + int(block_index)
        return int(block_index)

    def _should_debug_print(self, debug_step):
        if debug_step is None or debug_step >= self.debug_print_max_steps:
            return False
        if not dist.is_available() or not dist.is_initialized():
            return True
        return dist.get_rank() == 0

    def _debug_print_block_offsets(self, phase: str, block_index: int, debug_step, has_ref: bool):
        if not self._should_debug_print(debug_step):
            return
        ref_offset = self._get_ref_freqs_offset() if has_ref else None
        recent_offset = self._get_recent_freqs_offset()
        current_offset = self._get_current_freqs_offset()
        video_offset = self._get_video_block_freqs_offset(block_index)
        mode = "t2v" if self.t2v_mode else "v2v"
        print(
            f"[freqs_debug][step {debug_step:06d}][{mode}][{phase}] "
            f"block_index={block_index} "
            f"ref_offset={ref_offset} "
            f"recent_offset={recent_offset} "
            f"current_offset={current_offset} "
            f"linear_offset={video_offset} "
            f"linear_range=[{video_offset},{video_offset + self.num_frame_per_block - 1}]"
        )

    def generate_step_list(self, num_blocks, num_denoising_steps, device, *, sync: bool):
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank == 0 or not sync:
            indices = torch.randint(0, num_denoising_steps, size=(num_blocks,), device=device)
            if self.last_step_only:
                indices.fill_(num_denoising_steps - 1)
            if self.same_step_across_blocks:
                indices.fill_(indices[0])
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)
        if sync and dist.is_available() and dist.is_initialized():
            dist.broadcast(indices, src=0)
        return indices.tolist()

    def _get_available_block_index(self, tensor, block_index: int):
        num_available_blocks = max(1, tensor.shape[1] // self.num_frame_per_block)
        return block_index % num_available_blocks

    def _slice_conditioning_block(self, tensor, block_index: int):
        mapped_index = self._get_available_block_index(tensor, block_index)
        start = mapped_index * self.num_frame_per_block
        stop = start + self.num_frame_per_block
        return tensor[:, start:stop]

    @staticmethod
    def _build_pose12_camera_embedding(batch: dict, latent_frames: int, device, dtype, prefix: str = ""):
        camera_key = f"{prefix}target_extrinsics_recam"
        if camera_key not in batch:
            camera_key = f"{prefix}target_extrinsics"
        target_camera = batch[camera_key].to(device=device, dtype=torch.float32)
        cam_emb = target_camera[:, ::4, :3, :].reshape(target_camera.shape[0], -1, 12)
        if cam_emb.shape[1] > latent_frames:
            cam_emb = cam_emb[:, :latent_frames]
        elif cam_emb.shape[1] < latent_frames:
            raise ValueError(
                f"{camera_key} provides {cam_emb.shape[1]} pose tokens, "
                f"but latent video has {latent_frames} frames"
            )
        return cam_emb.to(device=device, dtype=dtype)

    def _commit_linear_history(self, history_frames, linear_freqs_offset, conditional_dict, *, no_grad=True):
        if history_frames is None or self.linear_history_ratio == 0.0 or self.linear_kv_cache is None:
            return

        times_zero = torch.zeros(
            [history_frames.shape[0], history_frames.shape[1]],
            device=history_frames.device,
            dtype=torch.int64,
        )
        context_manager = torch.no_grad() if no_grad else nullcontext()
        with context_manager:
            self.generator(
                noisy_image_or_video=history_frames,
                conditional_dict=conditional_dict,
                timestep=times_zero,
                exact_kv_cache=None,
                linear_kv_cache=self.linear_kv_cache,
                kv_size=(0, -1),
                render_latent_input=None,
                freqs_offset=linear_freqs_offset,
                linear_freqs_offset=linear_freqs_offset,
            )

    def _run_burnin(self, batch_size, noise_shape, burnin_blocks, device, dtype, batch, debug_step, conditional_dict):
        suffix = "_t2v" if self.t2v_mode else ""
        if burnin_blocks <= 0:
            batch["burnin_output" + suffix] = None
            batch["burnin_blocks" + suffix] = 0
            return 0

        _, _, num_channels, height, width = noise_shape
        burnin_outputs = []
        burnin_exit_flags = self.generate_step_list(
            burnin_blocks,
            len(self.denoising_step_list),
            device,
            sync=False,
        )

        if not self.t2v_mode:
            ref_latent = batch.get("burnin_image_latent", batch["image_latent"]).to(device=device, dtype=dtype)
            render_latent = batch.get("burnin_render_latent", batch["render_latent"]).to(device=device, dtype=dtype)
            burnin_cam_emb = self._build_pose12_camera_embedding(
                batch,
                latent_frames=ref_latent.shape[1],
                device=device,
                dtype=dtype,
                prefix="burnin_",
            )
            burnin_blocks = min(
                burnin_blocks,
                ref_latent.shape[1] // self.num_frame_per_block,
                render_latent.shape[1] // self.num_frame_per_block,
                burnin_cam_emb.shape[1] // self.num_frame_per_block,
            )
            if burnin_blocks <= 0:
                batch["burnin_output" + suffix] = None
                batch["burnin_blocks" + suffix] = 0
                return 0

        last_pred = None
        for burnin_index in range(burnin_blocks):
            self._debug_print_block_offsets(
                phase="burnin",
                block_index=burnin_index,
                debug_step=debug_step,
                has_ref=(self.t2v_mode is False),
            )
            noisy_input = torch.randn(
                [batch_size, self.num_frame_per_block, num_channels, height, width],
                device=device,
                dtype=dtype,
            )

            if not self.t2v_mode:
                ref_block = self._slice_conditioning_block(ref_latent, burnin_index)
                render_block = self._slice_conditioning_block(render_latent, burnin_index)
                cam_emb_block = self._slice_conditioning_block(burnin_cam_emb, burnin_index)
            else:
                render_block = None
                cam_emb_block = None

            kv_size = 0 if self.t2v_mode else self.frame_seq_length * self.num_frame_per_block
            if last_pred is not None:
                kv_size += self.frame_seq_length * self.num_frame_per_block

            context_frames = None
            context_freqs_offset = 0 if not self.t2v_mode else self._get_recent_freqs_offset()
            if not self.t2v_mode:
                if last_pred is None:
                    context_frames = ref_block
                else:
                    context_frames = self._prepare_context_for_caching(last_pred, ref_block)
            elif last_pred is not None:
                context_frames = last_pred

            active_linear_kv_cache = self.linear_kv_cache if self.linear_history_ratio != 0.0 else None
            linear_context_frames = (
                self._prepare_linear_history_context(last_pred)
                if last_pred is not None and active_linear_kv_cache is not None
                else None
            )

            block_exit = burnin_exit_flags[burnin_index]
            denoised_pred, _ = denoise_block(
                self.generator,
                self.scheduler,
                noisy_input,
                conditional_dict,
                self.exact_kv_cache,
                active_linear_kv_cache,
                context_frames=context_frames,
                context_no_grad=True,
                context_freqs_offset=context_freqs_offset,
                context_kv_size_0=0,
                linear_context_frames=linear_context_frames,
                linear_context_no_grad=True,
                linear_context_freqs_offset=self._get_video_block_freqs_offset(burnin_index - 1) if burnin_index > 0 else 0,
                render_block=render_block,
                cam_emb_block=cam_emb_block,
                denoising_kv_size=kv_size,
                denoising_steps=self.denoising_step_list[: block_exit + 1],
                freqs_offset=self._get_current_freqs_offset(),
                linear_freqs_offset=self._get_video_block_freqs_offset(burnin_index),
            )
            last_pred = denoised_pred.detach()
            burnin_outputs.append(last_pred)

        if last_pred is not None:
            self._commit_linear_history(
                self._prepare_linear_history_context(last_pred),
                self._get_video_block_freqs_offset(burnin_blocks - 1),
                conditional_dict,
                no_grad=True,
            )

        # The final burn-in block is the most recent exact context.  The
        # DeltaNet lag-1 cache already keeps it pending (while exposing only
        # earlier blocks to the readable history), so target block 0 must
        # replay this block through exact Softmax and must not prefill it into
        # linear history a second time.
        self._burnin_recent = last_pred

        burnin_output = torch.cat(burnin_outputs, dim=1).detach()
        batch["burnin_output" + suffix] = burnin_output
        batch["burnin_blocks" + suffix] = int(burnin_blocks)
        return int(burnin_blocks)

    def apply_burnin_from_batch(self, batch: dict, **conditional_dict):
        suffix = "_t2v" if self.t2v_mode else ""
        burnin_output = batch.get("burnin_output" + suffix)
        self._burnin_recent = None
        if burnin_output is None:
            return

        burnin_output = burnin_output.to(
            device=self.exact_kv_cache[0]["v"].device,
            dtype=self.exact_kv_cache[0]["v"].dtype,
        )
        burnin_blocks = burnin_output.shape[1] // self.num_frame_per_block
        self._burnin_recent = burnin_output[:, -self.num_frame_per_block:]
        if self.linear_history_ratio == 0.0:
            return
        for burnin_index in range(burnin_blocks):
            start = burnin_index * self.num_frame_per_block
            stop = start + self.num_frame_per_block
            burnin_block = burnin_output[:, start:stop]
            self._commit_linear_history(
                self._prepare_linear_history_context(burnin_block),
                self._get_video_block_freqs_offset(burnin_index),
                conditional_dict,
                no_grad=True,
            )

    def inference_with_trajectory(self, noise: torch.Tensor, batch: dict, debug_step=None, burnin_blocks: int = 0, **conditional_dict):
        suffix = "_t2v" if self.t2v_mode else ""
        batch_size, num_frames = noise.shape[:2]
        assert num_frames % self.num_frame_per_block == 0

        output = torch.zeros_like(noise)
        noise_before = torch.zeros_like(noise)
        self._initialize_kv_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        self._burnin_recent = None

        exit_flags = self.generate_step_list(
            num_frames // self.num_frame_per_block,
            len(self.denoising_step_list),
            noise.device,
            sync=True,
        )

        actual_burnin_blocks = self._run_burnin(
            batch_size,
            noise.shape,
            burnin_blocks,
            noise.device,
            noise.dtype,
            batch,
            debug_step,
            conditional_dict,
        )
        actual_burnin_blocks = int(actual_burnin_blocks)
        batch["target_freqs_base_blocks" + suffix] = actual_burnin_blocks if self.burnin_shift_target_freqs else 0

        if not self.t2v_mode:
            ref_latent = batch["image_latent"].to(device=noise.device, dtype=noise.dtype)
            render_latent = batch["render_latent"].to(device=noise.device, dtype=noise.dtype)
            cam_emb = self._build_pose12_camera_embedding(
                batch,
                latent_frames=ref_latent.shape[1],
                device=noise.device,
                dtype=noise.dtype,
            )

        last_pred = self._burnin_recent
        for block_index in range(num_frames // self.num_frame_per_block):
            start = block_index * self.num_frame_per_block
            stop = start + self.num_frame_per_block
            noisy_input = noise[:, start:stop]
            self._debug_print_block_offsets(
                phase="rollout",
                block_index=block_index,
                debug_step=debug_step,
                has_ref=(self.t2v_mode is False),
            )

            if not self.t2v_mode:
                ref_block = ref_latent[:, start:stop]
                render_block = render_latent[:, start:stop]
                cam_emb_block = cam_emb[:, start:stop]
            else:
                render_block = None
                cam_emb_block = None

            kv_size = 0 if self.t2v_mode else self.frame_seq_length * self.num_frame_per_block
            if last_pred is not None:
                kv_size += self.frame_seq_length * self.num_frame_per_block

            context_frames = None
            context_freqs_offset = 0 if not self.t2v_mode else self._get_recent_freqs_offset()
            if not self.t2v_mode:
                if last_pred is None:
                    context_frames = ref_block
                else:
                    context_frames = self._prepare_context_for_caching(last_pred, ref_block)
            elif last_pred is not None:
                context_frames = last_pred

            active_linear_kv_cache = self.linear_kv_cache if self.linear_history_ratio != 0.0 else None
            linear_context_frames = (
                self._prepare_linear_history_context(last_pred)
                if block_index > 0 and active_linear_kv_cache is not None
                else None
            )

            block_exit = exit_flags[block_index]
            denoising_steps = self.denoising_step_list[: block_exit + 1]
            target_block_index = self._get_target_block_index(block_index, actual_burnin_blocks)
            linear_freqs_offset = self._get_video_block_freqs_offset(target_block_index)
            linear_context_freqs_offset = (
                self._get_video_block_freqs_offset(target_block_index - 1)
                if block_index > 0
                else 0
            )
            denoised_pred, noise_before_last = denoise_block(
                self.generator,
                self.scheduler,
                noisy_input,
                conditional_dict,
                self.exact_kv_cache,
                active_linear_kv_cache,
                context_frames=context_frames,
                context_no_grad=True,
                context_freqs_offset=context_freqs_offset,
                context_kv_size_0=0,
                linear_context_frames=linear_context_frames,
                linear_context_no_grad=True,
                linear_context_freqs_offset=linear_context_freqs_offset,
                render_block=render_block,
                cam_emb_block=cam_emb_block,
                denoising_kv_size=kv_size,
                denoising_steps=denoising_steps,
                freqs_offset=self._get_current_freqs_offset(),
                linear_freqs_offset=linear_freqs_offset,
            )
            output[:, start:stop] = denoised_pred
            if noise_before_last is not None:
                noise_before[:, start:stop] = noise_before_last
            last_pred = denoised_pred.clone().detach()

        batch["noise" + suffix] = noise_before.detach()
        batch["output" + suffix] = output.detach()
        if self.same_step_across_blocks:
            batch["timestep" + suffix] = self.denoising_step_list[exit_flags[0]]
        else:
            batch["timestep" + suffix] = torch.tensor(exit_flags, device=noise.device, dtype=torch.long)

        if not self.same_step_across_blocks:
            denoised_timestep_from, denoised_timestep_to = None, None
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.to(noise.device) - self.denoising_step_list[exit_flags[0]]).abs()
            ).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.to(noise.device) - self.denoising_step_list[exit_flags[0] + 1]).abs()
            ).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.to(noise.device) - self.denoising_step_list[exit_flags[0]]).abs()
            ).item()
        return output, denoised_timestep_from, denoised_timestep_to

    def inference_block_train(self, block_index: int, batch: dict, debug_step=None, **conditional_dict):
        suffix = "_t2v" if self.t2v_mode else ""
        noise = batch["noise" + suffix]
        current_timestep = batch["timestep" + suffix]
        if torch.is_tensor(current_timestep) and current_timestep.ndim > 0:
            current_timestep = self.denoising_step_list[int(current_timestep[block_index].item())]
        start = block_index * self.num_frame_per_block
        stop = start + self.num_frame_per_block
        noisy_input = noise[:, start:stop]
        self._debug_print_block_offsets(
            phase="train",
            block_index=block_index,
            debug_step=debug_step,
            has_ref=(self.t2v_mode is False),
        )

        if not self.t2v_mode:
            output = batch["output"].to(device=noise.device, dtype=noise.dtype)
            ref_latent = batch["image_latent"].to(device=noise.device, dtype=noise.dtype)
            render_latent = batch["render_latent"].to(device=noise.device, dtype=noise.dtype)
            cam_emb = self._build_pose12_camera_embedding(
                batch,
                latent_frames=ref_latent.shape[1],
                device=noise.device,
                dtype=noise.dtype,
            )
            ref_block = ref_latent[:, start:stop]
            render_block = render_latent[:, start:stop]
            cam_emb_block = cam_emb[:, start:stop]
        else:
            output = batch["output_t2v"].to(device=noise.device, dtype=noise.dtype)
            render_block = None
            cam_emb_block = None

        burnin_output = batch.get("burnin_output" + suffix)
        burnin_recent = None
        if burnin_output is not None and burnin_output.shape[1] >= self.num_frame_per_block:
            burnin_recent = burnin_output[:, -self.num_frame_per_block:].to(
                device=noise.device,
                dtype=noise.dtype,
            )

        if block_index == 0:
            recent_frame = burnin_recent
        else:
            recent_frame = output[:, start - self.num_frame_per_block:start]

        kv_size = 0 if self.t2v_mode else self.frame_seq_length * self.num_frame_per_block
        if recent_frame is not None:
            kv_size += self.frame_seq_length * self.num_frame_per_block

        context_frames = None
        context_freqs_offset = 0 if not self.t2v_mode else self._get_recent_freqs_offset()
        if not self.t2v_mode:
            if recent_frame is None:
                context_frames = ref_block
            else:
                context_frames = self._prepare_context_for_caching(recent_frame, ref_block)
        elif recent_frame is not None:
            context_frames = recent_frame

        active_linear_kv_cache = self.linear_kv_cache if self.linear_history_ratio != 0.0 else None
        linear_context_frames = (
            self._prepare_linear_history_context(recent_frame)
            if block_index > 0 and active_linear_kv_cache is not None
            else None
        )

        target_freqs_base_blocks = int(batch.get("target_freqs_base_blocks" + suffix, 0))
        target_block_index = self._get_target_block_index(block_index, target_freqs_base_blocks)
        linear_freqs_offset = self._get_video_block_freqs_offset(target_block_index)
        linear_context_freqs_offset = (
            self._get_video_block_freqs_offset(target_block_index - 1)
            if block_index > 0
            else 0
        )
        denoised_pred, _ = denoise_block(
            self.generator,
            self.scheduler,
            noisy_input,
            conditional_dict,
            self.exact_kv_cache,
            active_linear_kv_cache,
            context_frames=context_frames,
            context_no_grad=False,
            context_freqs_offset=context_freqs_offset,
            context_kv_size_0=0,
            linear_context_frames=linear_context_frames,
            linear_context_no_grad=False,
            linear_context_freqs_offset=linear_context_freqs_offset,
            render_block=render_block,
            cam_emb_block=cam_emb_block,
            denoising_kv_size=kv_size,
            denoising_steps=[current_timestep],
            track_last_step_grad=True,
            freqs_offset=self._get_current_freqs_offset(),
            linear_freqs_offset=linear_freqs_offset,
        )
        return denoised_pred

    def detach_kv_cache(self):
        for cache in (self.exact_kv_cache, self.linear_kv_cache):
            if cache is None:
                continue
            for block_cache in cache:
                for key, value in block_cache.items():
                    if torch.is_tensor(value):
                        block_cache[key] = value.detach()

    def clear_kv_cache(self):
        self._zero_kv_cache()
        self._burnin_recent = None

    def _prepare_context_for_caching(self, last_pred, ref_block):
        if self.t2v_mode:
            return last_pred
        last_pred_padded = self._prepare_linear_history_context(last_pred)
        return torch.cat([ref_block, last_pred_padded], dim=1)

    def _prepare_linear_history_context(self, last_pred):
        if self.t2v_mode:
            return last_pred
        zero_latents = torch.zeros_like(last_pred)
        return torch.cat([last_pred, zero_latents[:, :, :4], zero_latents], dim=2)

    def _zero_kv_cache(self):
        if self.exact_kv_cache is not None:
            for block_cache in self.exact_kv_cache:
                block_cache["k"].detach_().zero_()
                block_cache["v"].detach_().zero_()
        if self.linear_kv_cache is not None:
            for block, block_cache in zip(self.generator.model.blocks, self.linear_kv_cache):
                if getattr(block, "self_attn_impl", "softmax") == "linear" and getattr(
                    block.self_attn, "linear_memory_impl", "deltanet"
                ) == "ttt":
                    for key in ("ttt_W1", "ttt_b1", "ttt_W2", "ttt_b2"):
                        block_cache.pop(key, None)
                    block_cache["_ttt_initialized"] = False
                    continue
                hist_state = block_cache.get("hist_state")
                if hist_state is not None:
                    hist_state.detach_().zero_()
                hist_z_state = block_cache.get("hist_z_state")
                if hist_z_state is not None:
                    hist_z_state.detach_().zero_()
                if "pending_state" in block_cache:
                    block_cache["pending_state"] = None
                if "pending_z_state" in block_cache:
                    block_cache["pending_z_state"] = None

    def _initialize_kv_cache(self, batch_size, dtype, device):
        device = torch.empty((), device=device).device
        if (
            self.exact_kv_cache is not None
            and self.linear_kv_cache is not None
            and len(self.exact_kv_cache) == self.num_transformer_blocks
            and len(self.linear_kv_cache) == self.num_transformer_blocks
        ):
            first_cache = self.exact_kv_cache[0]["k"]
            if (
                first_cache.shape[0] == batch_size
                and first_cache.dtype == dtype
                and first_cache.device == device
            ):
                self._zero_kv_cache()
                return

        assert self.exact_kv_cache is None and self.linear_kv_cache is None, (
            "KV cache already allocated with mismatched shape/dtype/device. "
            "Cache should only be allocated once."
        )
        self.exact_kv_cache = []
        self.linear_kv_cache = []
        for block in self.generator.model.blocks:
            self.exact_kv_cache.append(
                {
                    "k": torch.zeros(
                        [batch_size, self.kv_cache_size, self.num_heads, self.head_dim],
                        dtype=dtype,
                        device=device,
                    ),
                    "v": torch.zeros(
                        [batch_size, self.kv_cache_size, self.num_heads, self.head_dim],
                        dtype=dtype,
                        device=device,
                    ),
                }
            )
            if getattr(block, "self_attn_impl", "softmax") == "linear":
                if getattr(block.self_attn, "linear_memory_impl", "deltanet") == "ttt":
                    self.linear_kv_cache.append({"_ttt_initialized": False})
                else:
                    self.linear_kv_cache.append({
                        "hist_state": torch.zeros(
                            [batch_size, self.num_heads, self.head_dim, self.head_dim],
                            dtype=torch.float32,
                            device=device,
                        ),
                        "hist_z_state": torch.zeros(
                            [batch_size, self.num_heads, self.head_dim, 1],
                            dtype=torch.float32,
                            device=device,
                        ),
                        "pending_state": None,
                        "pending_z_state": None,
                    })
            else:
                self.linear_kv_cache.append({})
