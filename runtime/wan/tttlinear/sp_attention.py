"""Ulysses adapter for the existing no-camera-TTT, additive AR attention.

Only execution placement changes: projections/norms run on local rows, exact
attention and ordered TTT run on local heads, output projections on local rows.
Parameter names and full parameter shapes remain unchanged for FSDP/checkpoints.
"""
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from utils.sequence_parallel import get_sp, rows_to_heads, heads_to_rows
from .attention import flash_attention
from .wanvideo_module import apply_rotary_emb
from .ttt_mlp import TTTMLPState, ttt_mlp_scan, ttt_mlp_backward_delta


def inject_head_scope(q, k, encoder, camera, count, start=0, context=None):
    context = context or get_sp()
    if camera is None:
        return q, k
    count, start = int(count), int(start)
    frames = camera.shape[1]
    if frames <= 0 or count % frames or start < 0 or start + count > q.shape[1]:
        raise ValueError("Camera poses must cover complete target frames")
    dtype = encoder.q_mlp[0].weight.dtype
    autocast = (torch.autocast(q.device.type, dtype=dtype)
                if dtype in (torch.float16, torch.bfloat16) else nullcontext())
    with autocast:
        dq, dk = encoder(camera.to(device=q.device, dtype=q.dtype))
    from utils.sequence_parallel import total_heads
    heads, width = total_heads(), q.shape[3]
    dq, dk = [v.reshape(v.shape[0], frames, heads, width)[:, :, context.head_slice(heads)]
              .repeat_interleave(count // frames, dim=1) for v in (dq, dk)]
    q, k = q.clone(), k.clone()
    q[:, start:start + count] = q[:, start:start + count] + dq
    k[:, start:start + count] = k[:, start:start + count] + dk
    return q, k


def _project(attn, hidden, total, name, context, norm=None):
    value = getattr(attn, name)(hidden)
    if norm:
        value = getattr(attn, norm)(value)
    return rows_to_heads(value.unflatten(2, (attn.heads, -1)), total, context)


def _ttt_local(attn, hidden, context, prefix=None, spatial=None, projections=None):
    if projections is None:
        projections = (attn.ttt_to_q(hidden), attn.ttt_to_k(hidden), attn.ttt_to_v(hidden))
    q = attn.ttt_norm_q(projections[0]).unflatten(2, (attn.heads, -1))
    raw_k = projections[1]
    if attn.ttt_k_conv_enabled and spatial is not None:
        if spatial % context.size:
            raise ValueError("Temporal K convolution requires spatial_tokens divisible by SP")
        raw_k = attn.ttt_k_conv(raw_k, prefix, spatial // context.size)
    k = attn.ttt_norm_k(raw_k).unflatten(2, (attn.heads, -1))
    v = projections[2].unflatten(2, (attn.heads, -1))
    return torch.cat((q, k, v), -1)


def _ttt_project(attn, hidden, total, rotary, context, prefix=None, spatial=None, packed=None):
    if packed is None:
        packed = rows_to_heads(_ttt_local(attn, hidden, context, prefix, spatial), total, context)
    q, k, v = [x.contiguous() for x in packed.chunk(3, -1)]
    q, k = attn._ttt_qk(q, k, v, rotary)
    return q, k, v


def _reference_shards(attn, context):
    return context.size if getattr(attn, "_reference_numerics", False) else 1


def _local_eta(attn, hidden, total, context):
    # Narrow GEMMs can change reduction order on short shards. Restore the
    # unsharded row count only for the two sensitive reference projections.
    if _reference_shards(attn, context) > 1:
        padded = F.pad(hidden, (0, 0, 0, total - hidden.size(1)))
        return attn._ttt_eta(padded)[:, :, :hidden.size(1)].contiguous()
    return attn._ttt_eta(hidden)


def _eta(attn, hidden, total, context):
    local = _local_eta(attn, hidden, total, context).permute(0, 2, 1, 3)
    return rows_to_heads(local, total, context).permute(0, 2, 1, 3).contiguous()


def _state(attn, cache, batch, context, fresh=False):
    sl = context.head_slice(attn.heads)
    if fresh:
        return TTTMLPState(*(getattr(attn, name)[sl].float()[None]
                             .expand(batch, -1, -1, -1).clone() for name in attn.state_names))
    if not cache.get("_ttt_initialized", False):
        for name in attn.state_names:
            cache[name] = getattr(attn, name)[sl].detach().float()[None].expand(
                batch, -1, -1, -1).clone()
        cache["_ttt_initialized"] = True
    return TTTMLPState(*(attn._cache_with_init_grad(cache[name], getattr(attn, name)[sl])
                         for name in attn.state_names))


def _scan(attn, q, k, v, hidden, cache, context, spatial, *, write, track_grad=True, eta=None, return_heads=False):
    sl = context.head_slice(attn.heads)
    with nullcontext() if track_grad else torch.no_grad():
        state = _state(attn, cache, k.shape[0], context)
        result, state = ttt_mlp_scan(
            q.permute(0, 2, 1, 3).contiguous(), k.permute(0, 2, 1, 3).contiguous(),
            v.permute(0, 2, 1, 3).contiguous(), (_eta(attn, hidden, k.shape[1], context) if eta is None else eta),
            attn.ttt_norm_weight[sl], attn.ttt_norm_bias[sl], state,
            attn.ttt_mini_batch_size, attn.ttt_norm_eps, attn.ttt_scan_checkpoint_group_size,
            return_output=not write, update_granularity=attn.ttt_update_granularity,
            spatial_tokens=spatial, checkpoint_enabled=getattr(attn, "ttt_gradient_checkpointing", True),
            reference_shards=_reference_shards(attn, context))
        if write:
            for state_name, state_value in zip(attn.state_names, state.tensors()):
                cache[state_name] = state_value
            return None
        # Prediction adapts a temporary state; the live history is unchanged.
        if return_heads:
            return result.permute(0, 2, 1, 3).to(v.dtype)
        local = heads_to_rows(result.permute(0, 2, 1, 3).to(v.dtype), context)
        return attn._apply_ttt_history_output_gate(local, hidden, k.size(1) if _reference_shards(attn, context) > 1 else None)


def _reverse(attn, q, k, v, hidden, context, spatial, eta=None, return_heads=False):
    sl = context.head_slice(attn.heads)
    delta = ttt_mlp_backward_delta(
        q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3),
        (_eta(attn, hidden, q.shape[1], context) if eta is None else eta), attn.ttt_norm_weight[sl],
        attn.ttt_norm_bias[sl], _state(attn, {}, q.shape[0], context, fresh=True),
        spatial, attn.ttt_mini_batch_size, attn.ttt_norm_eps, attn.ttt_scan_checkpoint_group_size,
        update_granularity=attn.ttt_update_granularity,
        checkpoint_enabled=getattr(attn, "ttt_gradient_checkpointing", True),
        reference_shards=_reference_shards(attn, context))
    if return_heads:
        return delta.permute(0, 2, 1, 3)
    delta = heads_to_rows(delta.permute(0, 2, 1, 3), context).flatten(2)
    projected = F.linear(delta, attn.ttt_to_out[0].weight, bias=None)
    return projected * torch.tanh(attn.ttt_backward_gate).to(projected.dtype)


def sp_serial_attention(attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                        rotary_emb=None, kv_cache=None, kv_size=0, chunk_attention_layout=None,
                        cache_write=True, cache_target_tokens=None, chunk_cache_mode=False,
                        chunk_cache_layout=None, **camera_kwargs):
    context = get_sp()
    if not (attn.ttt_query_conditioning and attn.ttt_camera_mode == "none"
            and attn.ttt_fusion_mode == "additive" and not attn.softmax_history_camera):
        raise ValueError("SP adapter is scoped to the baseline no-TTT-camera additive architecture")
    if not chunk_cache_mode or chunk_attention_layout is not None or kv_cache is None:
        raise ValueError("SP generator requires the baseline AR cache-mode pipeline")
    layout, cache, hidden = chunk_cache_layout, kv_cache, hidden_states
    phase = layout["phase"]
    n, ref_n = int(layout.get("target_tokens", 0)), int(layout.get("ref_tokens", 0))
    total = int(layout.get("related_tokens", 0)) if phase == "context_related" else n + ref_n
    if phase == "predict":
        total = n
    if hidden.shape[1] != context.counts(total)[context.rank]:
        raise ValueError("Local hidden rows do not match the global AR layout")
    rope = rotary_emb["softmax"]
    packed_projections = None
    if phase == 'predict' and getattr(attn, 'ttt_memory_enabled', True) and hasattr(attn, '_packed_qkv_weight'):
        packed_projections = F.linear(hidden, attn._packed_qkv_weight, attn._packed_qkv_bias).chunk(6, dim=-1)
        soft_projections = packed_projections[:3]
    else:
        soft_projections = (attn.to_q(hidden), attn.to_k(hidden), attn.to_v(hidden))
    q_local = attn.norm_q(soft_projections[0]).unflatten(2, (attn.heads, -1))
    k_local = attn.norm_k(soft_projections[1]).unflatten(2, (attn.heads, -1))
    v_local = soft_projections[2].unflatten(2, (attn.heads, -1))
    local_qkv = torch.cat((q_local, k_local, v_local), -1)
    ttt_packed = None
    ttt_eta_packed = None
    if phase == "predict" and getattr(attn, "ttt_memory_enabled", True):
        spatial = int(layout["spatial_tokens"])
        prefix = cache.get("ttt_last_k_raw") if attn.ttt_k_conv_enabled else None
        if prefix is not None and cache["ttt_last_spatial_tokens"] != spatial:
            raise ValueError("Temporal K prefix spatial grid changed")
        ttt_local = _ttt_local(attn, hidden, context, prefix, spatial, None if packed_projections is None else packed_projections[3:])
        # Transport FP32 eta losslessly as two BF16-sized raw words. No
        # numeric cast is performed; the receiver reconstructs the FP32 bits.
        eta_local = _local_eta(attn, hidden, total, context).permute(0, 2, 1, 3).contiguous()
        eta_words = eta_local.squeeze(-1).contiguous().view(torch.bfloat16).reshape(*eta_local.shape[:-1], 2)
        merged = rows_to_heads(torch.cat((local_qkv, ttt_local, eta_words, torch.zeros_like(eta_words).repeat(1,1,1,3)), -1), total, context)
        soft_packed, ttt_packed, eta_received, _padding = merged.split((local_qkv.shape[-1], ttt_local.shape[-1], 2, 6), -1)
        ttt_eta_packed = eta_received.contiguous().view(torch.float32).permute(0, 2, 1, 3).contiguous()
    else:
        soft_packed = rows_to_heads(local_qkv, total, context)
    q, k, v = [x.contiguous() for x in soft_packed.chunk(3, -1)]
    q, k = apply_rotary_emb(q, *rope), apply_rotary_emb(k, *rope)
    if phase != "predict":
        if not cache_write:
            raise ValueError("Clean context must commit its cache")
        if phase == "context_related":
            cache["related_k"], cache["related_v"] = k.detach().clone(), v.detach().clone()
            exact = flash_attention(q=q, k=k, v=v, window_size=(-1, -1))
        elif phase == "context_ref":
            cache.pop("ttt_last_k_raw", None)
            cache.pop("ttt_last_spatial_tokens", None)
            cache.pop("last_camera", None)
            cache["ref_k"][:, :ref_n], cache["ref_v"][:, :ref_n] = k, v
            exact = flash_attention(q=q, k=k, v=v, window_size=(-1, -1))
        elif phase in ("context", "context_target"):
            joint, end = phase == "context", kv_size + n
            cache["target_k"][:, kv_size:end] = k[:, :n]
            cache["target_v"][:, kv_size:end] = v[:, :n]
            if joint:
                cache["ref_k"][:, kv_size:end], cache["ref_v"][:, kv_size:end] = k[:, n:], v[:, n:]
                exact_k, exact_v = torch.cat([k[:, n:], k[:, :n]], 1), torch.cat([v[:, n:], v[:, :n]], 1)
            else:
                exact_k, exact_v = k, v
            exact = flash_attention(q=q, k=exact_k, v=exact_v, window_size=(-1, -1))
            if getattr(attn, "ttt_memory_enabled", True):
                spatial = int(layout["spatial_tokens"])
                if spatial % context.size:
                    raise ValueError("Frame spatial tokens must divide SP for the temporal prefix")
                local_target = hidden[:, :context.counts(n)[context.rank]]
                if attn.ttt_k_conv_enabled:
                    cache["ttt_last_k_raw"] = attn.ttt_to_k(local_target)[:, -spatial // context.size:].detach().clone()
                    cache["ttt_last_spatial_tokens"] = spatial
                _, kt, vt = _ttt_project(attn, hidden, total, rotary_emb, context)
                _scan(attn, kt[:, :n], kt[:, :n], vt[:, :n], local_target, cache,
                      context, spatial, write=True,
                      track_grad=bool(layout.get("differentiable_ttt_write", False)))
        else:
            raise ValueError(f"Unsupported context phase {phase}")
        exact = heads_to_rows(exact, context)
        return attn.to_out[1](attn.to_out[0](exact.flatten(2).to(q.dtype)))
    if cache_write or n <= 0:
        raise ValueError("Prediction must not commit noisy history")
    spatial = int(layout["spatial_tokens"])
    gated_memory = torch.zeros_like(hidden)
    if getattr(attn, "ttt_memory_enabled", True):
        prefix = cache.get("ttt_last_k_raw") if attn.ttt_k_conv_enabled else None
        if prefix is not None and cache["ttt_last_spatial_tokens"] != spatial:
            raise ValueError("Temporal K prefix spatial grid changed")
        qt, kt, vt = _ttt_project(attn, hidden, total, rotary_emb, context,
                                 prefix=prefix, spatial=spatial, packed=ttt_packed)
        eta = ttt_eta_packed if ttt_eta_packed is not None else _eta(attn, hidden, total, context)
        if not getattr(attn,'_reference_numerics',False) and attn.ttt_backward_enabled and n == 3 * spatial and attn.ttt_update_granularity == 'frame' and not torch.is_grad_enabled():
            from .ttt_mlp import ttt_mlp_bidirectional
            sl = context.head_slice(attn.heads)
            history, reverse = ttt_mlp_bidirectional(
                qt.permute(0, 2, 1, 3).contiguous(), kt.permute(0, 2, 1, 3).contiguous(),
                vt.permute(0, 2, 1, 3).contiguous(), eta,
                attn.ttt_norm_weight[sl], attn.ttt_norm_bias[sl],
                _state(attn, dict(cache), qt.shape[0], context),
                _state(attn, {}, qt.shape[0], context, fresh=True), spatial, attn.ttt_norm_eps)
            history_heads = history.permute(0, 2, 1, 3)
            reverse_heads = reverse.permute(0, 2, 1, 3)
        else:
            history_heads = _scan(attn, qt, kt, vt, hidden, dict(cache), context, spatial,
                                  write=False, eta=eta, return_heads=True)
            reverse_heads = (_reverse(attn, qt, kt, vt, hidden, context, spatial,
                                      eta=eta, return_heads=True)
                             if attn.ttt_backward_enabled else torch.zeros_like(history_heads))
    q, k = inject_head_scope(q, k, attn.scope_rt_encoder,
                             camera_kwargs.get("scope_rt_embedding"), n, context=context)
    start = max(0, kv_size - n)
    keys, values = [], []
    if layout.get("has_reference", True):
        keys.append(cache["ref_k"][:, start:start + n])
        values.append(cache["ref_v"][:, start:start + n])
    if getattr(attn, "retrieval_enabled", True) and "related_k" in cache:
        keys.append(cache["related_k"])
        values.append(cache["related_v"])
    if kv_size > 0:
        start = max(0, kv_size - spatial)
        keys.append(cache["target_k"][:, start:kv_size])
        values.append(cache["target_v"][:, start:kv_size])
    if attn.attention_mode=='softmax' and kv_size>0:
        # Match the original pure-softmax layers: recent full block first.
        # Mixed TTT layers keep their one-frame recent anchor.
        recent_start=max(0,kv_size-n)
        keys=[cache['target_k'][:,recent_start:kv_size]]+keys[:-1]
        values=[cache['target_v'][:,recent_start:kv_size]]+values[:-1]
    keys.append(k)
    values.append(v)
    exact = flash_attention(q=q, k=torch.cat(keys, 1), v=torch.cat(values, 1), window_size=(-1,-1))
    if getattr(attn, "ttt_memory_enabled", True):
        merged = heads_to_rows(torch.cat((exact.to(history_heads.dtype),history_heads,reverse_heads),-1),context)
        exact, history, reverse = [x.contiguous() for x in merged.chunk(3, -1)]
        history = attn._apply_ttt_history_output_gate(
            history, hidden, total if _reference_shards(attn, context) > 1 else None)
        memory = attn.ttt_history_ratio * attn.ttt_to_out[1](attn.ttt_to_out[0](history.flatten(2)))
        if attn.ttt_backward_enabled:
            reverse = F.linear(reverse.flatten(2), attn.ttt_to_out[0].weight, bias=None)
            reverse = reverse * torch.tanh(attn.ttt_backward_gate).to(reverse.dtype)
            memory = memory + reverse.to(memory.dtype)
        gated_memory = torch.tanh(attn.ttt_query_gate).to(hidden.dtype) * memory.to(hidden.dtype)
    else:
        exact = heads_to_rows(exact, context)
    output = attn.to_out[1](attn.to_out[0](exact.flatten(2).to(q.dtype)))
    return output + gated_memory.to(output.dtype)
