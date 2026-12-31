"""TTT-conditioned queries with an exact ref/related/last/noisy memory bank.

In qk mode TTT and softmax share the existing ScopeRT weights; none mode
keeps camera conditioning in softmax only. Only prediction queries use TTT readouts. Clean encodings populate exact K/V;
only committed clean target tokens update persistent TTT state. Prediction
retains the existing temporary forward adaptation and local reverse branch.
"""
import torch
from torch import nn

from .scope_rt import RTCoordinatePE, inject_scope_rt
from .wanvideo_module import apply_rotary_emb


class TTTQueryCameraAdapter(nn.Module):
    """Independent zero-initialized camera residual in TTT's query space."""
    feature_dim = 52
    eps = 1e-6

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(52, 64), nn.SiLU(), nn.Linear(64, dim))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, query, rt_embedding):
        if rt_embedding is None:
            return query
        frames = rt_embedding.shape[1]
        if frames <= 0 or query.shape[1] % frames or rt_embedding.shape[0] != query.shape[0]:
            raise ValueError("TTT query camera must cover complete current frames")
        # Exactly the same relative-RT features as ScopeRT, with independent
        # weights; no Softmax-space camera residual is reused here.
        features = RTCoordinatePE.encode_features(self, rt_embedding)
        delta = self.mlp(features.to(dtype=self.mlp[0].weight.dtype))
        delta = delta.repeat_interleave(query.shape[1] // frames, dim=1)
        return query + delta.reshape_as(query).to(dtype=query.dtype)


def _save_camera(cache, name, camera):
    # Store poses, not camera-conditioned features: clean attention stays unchanged.
    if camera is None:
        cache.pop(name, None)
    else:
        cache[name] = camera.detach().clone()


def _history_key(attn, key, camera, current_camera):
    if not attn.softmax_history_camera:
        return key
    if camera is None:
        if current_camera is not None:
            raise ValueError("History camera is missing for a camera-conditioned prediction")
        return key  # T2V path
    # Recompute the shared encoder at read time so gradients reach its parameters.
    # Never modify the cached K/V or the history clean encoding (including later layers).
    return inject_scope_rt(key, key, attn.scope_rt_encoder, camera, key.shape[1])[1]


def serial_query_attention(attn, hidden, rotary, cache, kv_size, cache_write,
                           layout, camera_kwargs, attention):
    phase = layout['phase']
    memory_enabled = getattr(attn, 'ttt_memory_enabled', True)
    n = int(layout.get('target_tokens', 0))
    ref_n = int(layout.get('ref_tokens', 0))
    rope = rotary['softmax']
    k = attn.norm_k(attn.to_k(hidden)).unflatten(2, (attn.heads, -1))
    k = apply_rotary_emb(k, *rope)
    v = attn.to_v(hidden).unflatten(2, (attn.heads, -1))

    if phase != 'predict':
        if not cache_write:
            raise ValueError(f"Clean {phase} encoding requires cache_write=True")
        q = attn.norm_q(attn.to_q(hidden)).unflatten(2, (attn.heads, -1))
        q = apply_rotary_emb(q, *rope)
        if phase == 'context_related':
            if int(layout.get('related_tokens', 0)) != hidden.shape[1]:
                raise ValueError("Related token count does not match its encoding")
            cache['related_k'] = k.detach().clone()
            cache['related_v'] = v.detach().clone()
            if attn.softmax_history_camera:
                _save_camera(cache, 'related_camera', camera_kwargs.get('scope_rt_embedding'))
            exact = attention(q=q, k=k, v=v, window_size=(-1, -1))
        elif phase == 'context_ref':
            if ref_n <= 0 or hidden.shape[1] != ref_n:
                raise ValueError("Invalid reference context")
            cache.pop('ttt_last_k_raw', None)
            cache.pop('ttt_last_spatial_tokens', None)
            cache.pop('last_camera', None)
            cache['ref_k'][:, :ref_n] = k
            cache['ref_v'][:, :ref_n] = v
            exact = attention(q=q, k=k, v=v, window_size=(-1, -1))
        elif phase in ('context', 'context_target'):
            joint = phase == 'context'
            if n <= 0 or ref_n != (n if joint else 0) or hidden.shape[1] != n + ref_n:
                raise ValueError("Invalid committed target context")
            end = kv_size + n
            if 'target_k' not in cache or end > cache['target_k'].shape[1]:
                raise ValueError("TTT query attention requires an allocated exact last K/V cache")
            cache['target_k'][:, kv_size:end] = k[:, :n]
            cache['target_v'][:, kv_size:end] = v[:, :n]
            if attn.softmax_history_camera:
                camera = camera_kwargs.get('scope_rt_embedding')
                _save_camera(cache, 'last_camera', None if camera is None else camera[:, -1:])
            if joint:
                cache['ref_k'][:, kv_size:end] = k[:, n:]
                cache['ref_v'][:, kv_size:end] = v[:, n:]
                exact_k, exact_v = torch.cat([k[:, n:], k[:, :n]], 1), torch.cat([v[:, n:], v[:, :n]], 1)
            else:
                exact_k, exact_v = k, v
            exact = attention(q=q, k=exact_k, v=exact_v, window_size=(-1, -1))
            if memory_enabled:
                if attn.ttt_k_conv_enabled:
                    # Retain only the last real frame for cross-chunk K convolution.
                    cache['ttt_last_k_raw'] = attn.ttt_to_k(hidden[:, :n])[:, -int(layout['spatial_tokens']):].detach().clone()
                    cache['ttt_last_spatial_tokens'] = int(layout['spatial_tokens'])
                _, kt, vt = attn._project_ttt(hidden, rotary)
                kt, vt = kt[:, :n], vt[:, :n]
                write_kwargs = {}
                camera = camera_kwargs.get("scope_rt_embedding")
                if attn.ttt_camera_mode == "qk" and camera is not None:
                    if attn.ttt_reconstruction_key == "pre_camera":
                        write_kwargs["reconstruction_key"] = kt
                    _, kt = inject_scope_rt(kt, kt, attn.scope_rt_encoder, camera, n)
                attn._ttt_update_cache(
                    cache, kt, vt, hidden[:, :n],
                    track_grad=bool(layout.get('differentiable_ttt_write', False)),
                    spatial_tokens=layout.get('spatial_tokens'), **write_kwargs)
        else:
            raise ValueError(f"Unsupported TTT query cache phase {phase!r}")
        return attn.to_out[1](attn.to_out[0](exact.flatten(2).to(q.dtype)))

    if cache_write or n <= 0 or hidden.shape[1] != n:
        raise ValueError("Prediction must read history without committing noisy state")
    spatial = int(layout['spatial_tokens'])
    camera = camera_kwargs.get('scope_rt_embedding')
    history = None
    gated_memory = torch.zeros_like(hidden)
    if memory_enabled:
        prefix = cache.get('ttt_last_k_raw') if attn.ttt_k_conv_enabled else None
        if prefix is not None and cache['ttt_last_spatial_tokens'] != spatial:
            raise ValueError("Last K prefix and current spatial grids differ")

        # The TTT Q/K have global time RoPE. Softmax Q below is independently
        # projected, with local role-slot RoPE: never rotate the same Q twice.
        qt, kt, vt = attn._project_ttt(hidden, rotary, key_prefix=prefix, spatial_tokens=spatial)
        write_kwargs = {}
        if camera is not None:
            if camera_kwargs.get('scope_start_token', 0) != 0 or camera_kwargs.get('scope_target_tokens') != n:
                raise ValueError("Prediction camera must cover the current noisy chunk")
            if attn.ttt_camera_mode == "q":
                qt = attn.ttt_query_camera(qt, camera)
            if attn.ttt_camera_mode == "qk":
                if attn.ttt_reconstruction_key == "pre_camera":
                    write_kwargs["reconstruction_key"] = kt
                qt, kt = inject_scope_rt(qt, kt, attn.scope_rt_encoder, camera, n)
        history = attn._ttt_update_then_read(
            cache, qt, kt, vt, vt.dtype, hidden,
            track_grad=torch.is_grad_enabled(), spatial_tokens=spatial, **write_kwargs)
        memory = attn.ttt_to_out[1](attn.ttt_to_out[0](history.flatten(2)))
        memory = attn.ttt_history_ratio * memory
        if attn.ttt_backward_enabled:
            memory = memory + attn._backward_output(qt, kt, vt, hidden, spatial, **write_kwargs).to(memory.dtype)
        gated_memory = torch.tanh(attn.ttt_query_gate).to(hidden.dtype) * memory.to(hidden.dtype)
    # Keep the same learned gate and amplitude; change only its insertion point.
    query_hidden = hidden if attn.ttt_fusion_mode == "additive" else hidden + gated_memory
    q = attn.norm_q(attn.to_q(query_hidden)).unflatten(2, (attn.heads, -1))
    q = apply_rotary_emb(q, *rope)
    if camera is not None:
        q, k = inject_scope_rt(q, k, attn.scope_rt_encoder, camera, n)

    start = max(0, kv_size - n)
    keys, values = [], []
    if layout.get('has_reference', True):
        keys.append(cache['ref_k'][:, start:start+n])
        values.append(cache['ref_v'][:, start:start+n])
    if getattr(attn, 'retrieval_enabled', True) and 'related_k' in cache:
        keys.append(_history_key(attn, cache['related_k'], cache.get('related_camera'), camera))
        values.append(cache['related_v'])
    if kv_size > 0:
        recent_start = max(0, kv_size - spatial)
        keys.append(_history_key(attn, cache['target_k'][:, recent_start:kv_size],
                                 cache.get('last_camera'), camera))
        values.append(cache['target_v'][:, recent_start:kv_size])
    keys.append(k)
    values.append(v)
    exact = attention(q=q, k=torch.cat(keys, 1), v=torch.cat(values, 1), window_size=(-1, -1))
    if history is not None:
        attn._record_ttt_output_norms(exact, history)
    output = attn.to_out[1](attn.to_out[0](exact.flatten(2).to(q.dtype)))
    return output + gated_memory.to(output.dtype) if attn.ttt_fusion_mode == "additive" else output
