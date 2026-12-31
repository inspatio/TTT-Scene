"""The verified persistent TTT AR generator behind the original DMD flow API."""
import json
import os
import re

import torch
import torch.distributed as dist
from safetensors.torch import load_file

from wan.tttlinear.wanvideo_transformer_sp import WanTransformer3DModel
from wan.tttlinear.wanvideo_module_sp import WanTransformerBlock
from utils.wan_wrapper import WanDiffusionWrapper, MODEL_FOLDER, load_weight_state_dict
from utils.scheduler import FlowMatchScheduler
from utils.tttlinear_weights import convert_base_keys

# These are the exported trainable parameters of the ViGen source run. DMD
# still trains every generator parameter, exactly like the source DMD trainer.
EXPORTED_PARTS = ('attn1',
                  'patch_embedding', 'ref_target_type_embedding',
                  'temporal_ffn')


def assemble_initial_weights(model, base_checkpoint, init_checkpoint, *,
                             allow_legacy_ttt_query_init=False,
                             allow_temporal_ablation_init=False):
    """Never silently initialize missing frozen or TTT parameters at random."""
    base_checkpoint, init_checkpoint = str(base_checkpoint), str(init_checkpoint)
    expected = model.state_dict()
    base = convert_base_keys(load_weight_state_dict(base_checkpoint))
    overlay = load_file(init_checkpoint)
    removed = {}
    if allow_temporal_ablation_init:
        if (getattr(model.config, 'ttt_k_conv_enabled', False)
                or getattr(model.config, 'temporal_ffn_enabled', False)):
            raise ValueError('Temporal ablation initialization requires both convolutions disabled')
        pattern = re.compile(
            r'blocks\.\d+\.(?:attn1\.ttt_k_conv\.conv|temporal_ffn\.t_conv)\.weight')
        for label, weights in (('base', base), ('overlay', overlay)):
            removed[label] = sorted(
                name for name in weights if name not in expected and pattern.fullmatch(name))
            for name in removed[label]:
                del weights[name]
    # Match donor bootstrap filtering of obsolete pre-TTT self-attention keys.
    base = {k: v for k, v in base.items()
            if k in expected or not (k.startswith('blocks.') and '.attn1.' in k)}
    required = {name for name, _ in model.named_parameters()
                if any(part in name for part in EXPORTED_PARTS)}
    missing_export = sorted(required - overlay.keys())
    unexpected = sorted((base.keys() | overlay.keys()) - expected.keys())
    state = dict(base)
    state.update(overlay)
    migration = None
    if allow_legacy_ttt_query_init and not getattr(model.config, 'ttt_query_conditioning', False):
        raise ValueError('Legacy query migration requires a query-conditioned model')
    if (allow_legacy_ttt_query_init and getattr(model.config, 'ttt_query_conditioning', False)
            and not any('.ttt_query_' in name for name in overlay)):
        from wan.tttlinear.query_initialization import complete_legacy_query_state
        state, migration = complete_legacy_query_state(model, state)
        missing_export = sorted(set(missing_export) - set(migration['initialized_keys']))
    missing = sorted(expected.keys() - state.keys())
    mismatch = {k: (tuple(v.shape), tuple(expected[k].shape))
                for k, v in state.items() if k in expected and v.shape != expected[k].shape}
    if missing_export or unexpected or missing or mismatch:
        raise RuntimeError(f'Incomplete generator initialization: '
                           f'missing_export={missing_export[:12]}, missing={missing[:12]}, '
                           f'unexpected={unexpected[:12]}, shapes={mismatch}')
    model.load_state_dict(state, strict=True)
    report = dict(base_checkpoint=str(base_checkpoint), init_checkpoint=str(init_checkpoint),
                  total_tensors=len(expected), overlay_tensors=len(overlay),
                  required_export_tensors=len(required),
                  base_only_tensors=len(expected.keys() - overlay.keys()),
                  missing=0, unexpected=0, shape_mismatches=0)
    if migration is not None:
        report['legacy_query_migration'] = migration
    if allow_temporal_ablation_init:
        report['temporal_ablation_removed_keys'] = removed
    print('[pastaug_init] ' + json.dumps(report), flush=True)
    return report


class DMDTTTLinearModel(WanTransformer3DModel):
    @staticmethod
    def get_transformer_module():
        return {WanTransformerBlock}


class TTTLinearDiffusionWrapper(WanDiffusionWrapper):
    def __init__(self, model_name='Wan2.1-T2V-14B', *, base_checkpoint,
                 init_checkpoint, model_kwargs=None, retrieval=None,
                 self_attn_impl='hybrid_ttt_linear', is_causal=True,
                 timestep_shift=5.0, allow_legacy_ttt_query_init=False,
                 allow_temporal_ablation_init=False):
        torch.nn.Module.__init__(self)
        if not is_causal or self_attn_impl not in {'hybrid_ttt_linear', 'hybrid_ttt_mlp'}:
            raise ValueError('This adapter is only for a persistent TTT AR generator')
        from pathlib import Path
        architecture_file = Path(__file__).resolve().parents[2] / 'checkpoints/14B/architecture.json'
        with open(architecture_file) as f:
            config = json.load(f)
        architecture = dict(
            patch_size=tuple(config.get('patch_size', (1, 2, 2))),
            num_attention_heads=config['num_heads'],
            attention_head_dim=config['dim'] // config['num_heads'],
            in_channels=36, out_channels=16, text_dim=config.get('text_dim', 4096),
            freq_dim=config['freq_dim'], ffn_dim=config['ffn_dim'],
            num_layers=config['num_layers'], eps=config.get('eps', 1e-6),
        )
        architecture.update(dict(model_kwargs or {}))
        architecture['self_attn_impl'] = self_attn_impl
        with torch.device('meta'):
            self.model = DMDTTTLinearModel(**architecture)
        self.model.to_empty(device='cpu')
        self.retrieval_config = dict(retrieval or {})
        self.initialization_report = None
        if not dist.is_initialized() or dist.get_rank() == 0:
            self.initialization_report = assemble_initial_weights(
                self.model, base_checkpoint, init_checkpoint,
                allow_legacy_ttt_query_init=allow_legacy_ttt_query_init,
                allow_temporal_ablation_init=allow_temporal_ablation_init)
        if dist.is_initialized():
            dist.barrier()
        self.uniform_timestep = False
        self._model_accepts_cam_emb = True
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0., extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)
        self.post_init()

    def enable_gradient_checkpointing(self):
        self.model.enable_gradient_checkpointing()

    def forward(self, noisy_image_or_video, conditional_dict, timestep, *,
                cache, cache_phase='predict', cache_tokens=0,
                reference_latent_input=None, render_latent_input=None,
                cam_emb=None, freqs_offset=0, has_reference=True,
                differentiable_ttt_write=False, timestep_value=None):
        memory_camera_write = (getattr(self.model.config, 'ttt_query_conditioning', False)
            and getattr(self.model.config, 'ttt_camera_mode', 'q') == 'qk'
            and cache_phase in ('context', 'context_target'))
        history_camera_write = (getattr(self.model.config, 'softmax_history_camera', False)
            and cache_phase in ('context', 'context_target', 'context_related'))
        if cache_phase != 'predict' and not (memory_camera_write or history_camera_write):
            cam_emb = None
        # DMD uses B,T,C,H,W; the donor uses B,C,T,H,W. Condition/render
        # padding follows the donor: 16 target + 4 mask + 16 rendered channels.
        target = noisy_image_or_video.permute(0, 2, 1, 3, 4)
        if target.shape[1] == 16:
            if render_latent_input is None:
                render = target.new_zeros(target.shape[0], 20, *target.shape[2:])
            else:
                render = render_latent_input.permute(0, 2, 1, 3, 4).to(target)
            target = torch.cat([target, render], dim=1)
        if target.shape[1] != 36:
            raise ValueError(f'Expected 36 input channels, got {target.shape}')
        reference = (reference_latent_input.permute(0, 2, 1, 3, 4)
                     if reference_latent_input is not None else None)
        host_time_args = ({'inference_timestep_value': timestep_value}
                          if getattr(self.model, '_supports_host_timestep_cache', False) else {})
        result = self.model(
            hidden_states=target, reference_hidden_states=reference,
            timestep=timestep, encoder_hidden_states=conditional_dict['prompt_embeds'],
            return_dict=False, cam_emb=cam_emb, chunk_size=target.shape[2],
            kv_cache=cache, kv_size=int(cache_tokens), freqs_offset=int(freqs_offset),
            cache_mode=True, cache_write=cache_phase != 'predict', cache_phase=cache_phase,
            has_reference=has_reference, differentiable_ttt_write=differentiable_ttt_write, **host_time_args,
        )[0]
        # Context calls only prepare caches; x0 is unused (and input may have 36 channels).
        if cache_phase != 'predict':
            return result, None
        flow = result.permute(0, 2, 1, 3, 4)
        x0 = self._convert_flow_pred_to_x0(
            flow.flatten(0, 1), noisy_image_or_video.flatten(0, 1), timestep.flatten(0, 1)
        ).unflatten(0, flow.shape[:2])
        return flow, x0
