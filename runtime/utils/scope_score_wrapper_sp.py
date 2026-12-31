"""DMD score API over the native ReCamMaster source-first ScopeRT DiT."""
import json
import os

import torch
import torch.distributed as dist

from wan.modules.scope_model_sp import WanModel, DiTBlock, precompute_freqs_cis_3d
from utils.scheduler import FlowMatchScheduler
from utils.wan_wrapper import WanDiffusionWrapper, MODEL_FOLDER, load_weight_state_dict


class ScopeScoreModel(WanModel):
    @staticmethod
    def get_transformer_module():
        return {DiTBlock}


class ScopeScoreDiffusionWrapper(WanDiffusionWrapper):
    def __init__(self, model_name='Wan2.1-T2V-1.3B', *, ckpt_path,
                 timestep_shift=5.0, model_kwargs=None):
        torch.nn.Module.__init__(self)
        with open(os.path.join(MODEL_FOLDER, model_name, 'config.json')) as handle:
            config = json.load(handle)
        architecture = {key: config[key] for key in
                        ('dim', 'ffn_dim', 'freq_dim', 'num_heads', 'num_layers', 'eps')}
        architecture.update(in_dim=36, out_dim=16, text_dim=config.get('text_dim', 4096),
                            patch_size=tuple(config.get('patch_size', (1, 2, 2))),
                            has_image_input=False, scope_config={'hidden_dim': 64, 'scale': 1.0})
        architecture.update(dict(model_kwargs or {}))
        with torch.device('meta'):
            self.model = ScopeScoreModel(**architecture)
        self.model.to_empty(device='cpu')
        # Native RoPE tables are ordinary tensors, not registered buffers;
        # to_empty cannot materialize tables created under the meta context.
        self.model.freqs = precompute_freqs_cis_3d(architecture['dim'] // architecture['num_heads'])
        self.initialization_report = None
        if not dist.is_initialized() or dist.get_rank() == 0:
            state = load_weight_state_dict(str(ckpt_path))
            # Native full DiT export: no dropping keys, camera reinitialization,
            # or permissive shape adaptation when switching teacher weights.
            self.model.load_state_dict(state, strict=True)
            self.initialization_report = dict(checkpoint=str(ckpt_path), tensors=len(state),
                                              missing=0, unexpected=0)
            print('[scope_score_init] ' + json.dumps(self.initialization_report), flush=True)
        if dist.is_initialized():
            dist.barrier()
        self.uniform_timestep = True
        self.gradient_checkpointing = False
        self._model_accepts_cam_emb = True
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0., extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.post_init()

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(self, noisy_image_or_video, conditional_dict, timestep, *,
                image_latent_input=None, render_latent_input=None, cam_emb=None):
        target = noisy_image_or_video.permute(0, 2, 1, 3, 4)
        if target.shape[1] != 16:
            raise ValueError('DMD noisy target must have 16 latent channels')
        batch, _, frames, height, width = target.shape
        render = (target.new_zeros(batch, 20, frames, height, width)
                  if render_latent_input is None else render_latent_input.permute(0, 2, 1, 3, 4).to(target))
        if render.shape != (batch, 20, frames, height, width):
            raise ValueError('DMD render must have 4 mask + 16 latent channels aligned with target')
        model_input = torch.cat([target, render], dim=1)
        source_frames = 0
        if image_latent_input is not None:
            source = image_latent_input.permute(0, 2, 1, 3, 4).to(target)
            if source.shape[1] == 16:
                source = torch.cat([source, source.new_zeros(batch, 20, source.shape[2], height, width)], dim=1)
            if source.shape[1] != 36 or source.shape[0] != batch or source.shape[-2:] != (height, width):
                raise ValueError('DMD source must contain 16 or 36 aligned channels')
            source_frames = source.shape[2]
            model_input = torch.cat([source, model_input], dim=2)
        camera = None
        if cam_emb is not None:
            if cam_emb.shape != (batch, frames, 48):
                raise ValueError('ScopeRT score camera must have shape [B,target_frames,48]')
            camera = dict(scope_rt_embedding=cam_emb, source_frames=source_frames,
                          target_frames=frames, patches_y=height // 2, patches_x=width // 2)
        flow = self.model(
            model_input, timestep=timestep[:, 0].to(target), context=conditional_dict['prompt_embeds'],
            camera_condition=camera, source_frames=source_frames,
            if_input_source=source_frames > 0,
            use_gradient_checkpointing=self.gradient_checkpointing,
        )[:, :, source_frames:source_frames + frames].permute(0, 2, 1, 3, 4)
        x0 = self._convert_flow_pred_to_x0(
            flow.flatten(0, 1), noisy_image_or_video.flatten(0, 1), timestep.flatten(0, 1),
        ).unflatten(0, flow.shape[:2])
        return flow, x0
