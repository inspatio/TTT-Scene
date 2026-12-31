"""Explicit, deterministic conversion of a legacy 23/7 generator to serial TTT.

New-format checkpoints must be complete. Only known additions to a legacy
generator may be initialized; missing trained tensors are always fatal.
"""
import torch


def complete_legacy_query_state(model, state, seed=20260929):
    from .ttt_mlp_attention import WanMLPSelfAttention

    if not model.config.ttt_query_conditioning:
        raise ValueError("Legacy query migration requires ttt_query_conditioning=True")
    if any('.ttt_query_' in key for key in state):
        raise ValueError("A new-format query checkpoint must load strictly, without migration")
    expected = model.state_dict()
    missing = set(expected) - state.keys()
    added = {}
    converted_layers = []
    for index, block in enumerate(model.blocks):
        attn = block.attn1
        prefix = f'blocks.{index}.attn1.'
        was_softmax = (index + 1) % model.config.softmax_every_n == 0
        allowed = {key for key in expected if key.startswith(prefix + 'ttt_query_')}
        if was_softmax:
            legacy_ttt = {key for key in state if key.startswith(prefix + 'ttt_')}
            if legacy_ttt:
                raise ValueError(f"Unexpected legacy TTT keys in pure-softmax layer {index}")
            allowed |= {key for key in expected if key.startswith(prefix + 'ttt_')}
            converted_layers.append(index)
        layer_missing = {key for key in missing if key.startswith(prefix)}
        if layer_missing - allowed:
            raise ValueError(f"Missing trained attention tensors: {sorted(layer_missing - allowed)[:12]}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + index)
            fresh = WanMLPSelfAttention(
                dim=attn.to_q.in_features, heads=attn.heads,
                dim_head=attn.inner_dim // attn.heads,
                eps=getattr(attn.norm_q, 'eps', 1e-6),
                ttt_norm_eps=attn.ttt_norm_eps, ttt_history_ratio=attn.ttt_history_ratio,
                ttt_output_gate_init=attn.ttt_output_gate_init,
                ttt_output_gate_floor=attn.ttt_output_gate_floor,
                ttt_base_lr=attn.ttt_base_lr,
                ttt_mini_batch_size=attn.ttt_mini_batch_size,
                ttt_scan_checkpoint_group_size=attn.ttt_scan_checkpoint_group_size,
                ttt_update_granularity=attn.ttt_update_granularity,
                ttt_backward_enabled=attn.ttt_backward_enabled,
                ttt_backward_gate_init=model.config.ttt_backward_gate_init,
                ttt_k_conv_enabled=attn.ttt_k_conv_enabled,
                ttt_query_conditioning=True, ttt_camera_mode=attn.ttt_camera_mode,
                ttt_query_gate_init=attn.ttt_query_gate_init)
        fresh_state = fresh.state_dict()
        for key in layer_missing:
            local = key[len(prefix):]
            if local.startswith(('ttt_to_q.', 'ttt_to_k.', 'ttt_to_v.',
                                 'ttt_norm_q.', 'ttt_norm_k.', 'ttt_to_out.')):
                source = prefix + local.removeprefix('ttt_')
                if source not in state:
                    raise ValueError(f"Missing source projection {source}")
                added[key] = state[source].clone()
            else:
                added[key] = fresh_state[local].clone()
    remaining = missing - added.keys()
    unexpected = state.keys() - expected.keys()
    if remaining or unexpected:
        raise ValueError(f"Invalid legacy checkpoint: missing={sorted(remaining)[:12]}, unexpected={sorted(unexpected)[:12]}")
    return {**state, **added}, dict(
        initialized_keys=sorted(added), converted_layers_zero_based=converted_layers,
        migration_seed=seed, retained_tensor_count=len(state))
