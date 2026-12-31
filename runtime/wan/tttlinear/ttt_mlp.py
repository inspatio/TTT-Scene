from .fastmm import fp32_bmm
from .fusedmm import fused_bmm
"Persistent TTT-MLP, following ttt-video-dit's noncausal mini-batch update.\n\nEach mini-batch updates W1/b1 and W2/b2 using gradients at the *old* state,\nthen reads its queries through the updated two-layer GELU network. Only the\ncaller decides whether the returned state is committed or discarded.\n"
from dataclasses import dataclass
from functools import lru_cache
import math
import os
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .ttt_linear import layer_norm_fp32, layer_norm_l2_grad_fp32

@dataclass
class TTTMLPState:
    w1: torch.Tensor
    b1: torch.Tensor
    w2: torch.Tensor
    b2: torch.Tensor

    def tensors(self):
        return (self.w1, self.b1, self.w2, self.b2)

def gelu_grad(x):
    c = math.sqrt(2.0 / math.pi)
    t = torch.tanh(c * (x + 0.044715 * x.pow(3)))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t.square()) * c * (1 + 3 * 0.044715 * x.square())

def _run_group(q, k, v, eta, norm_weight, norm_bias, w1, b1, w2, b2, mini_batch_size, eps, reconstruction_key, return_output):
    query_is_bf16 = q.dtype == torch.bfloat16
    key_is_bf16 = k.dtype == torch.bfloat16
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v, eta = (q.float(), k.float(), v.float(), eta.float())
        reconstruction_key = reconstruction_key.float()
        nw = norm_weight.float()[None, :, None, :]
        nb = norm_bias.float()[None, :, None, :]
        outputs = []
        for start in range(0, q.shape[2], mini_batch_size):
            stop = min(start + mini_batch_size, q.shape[2])
            xq, xk, xv = (q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop])
            step = eta[:, :, start:stop] / (stop - start)
            residual = xv - reconstruction_key[:, :, start:stop]
            target = (residual - residual.mean(-1, keepdim=True)) / (residual.std(-1, keepdim=True, correction=1) + eps)
            target = target * nw + nb
            z1, x2 = fused_bmm(xk, w1, b1, 2, a_bf16_exact=key_is_bf16)
            z2 = fp32_bmm(x2, w2) + b2
            dz2 = layer_norm_l2_grad_fp32(z2, target, nw, nb, eps)
            dz1 = fused_bmm(dz2, w2.transpose(-1, -2), z1, 3)
            next_w1 = w1 - fp32_bmm((step * xk).transpose(-1, -2), dz1)
            next_b1 = b1 - (step * dz1).sum(-2, keepdim=True)
            next_w2 = w2 - fp32_bmm((step * x2).transpose(-1, -2), dz2)
            next_b2 = b2 - (step * dz2).sum(-2, keepdim=True)
            w1, b1, w2, b2 = (next_w1, next_b1, next_w2, next_b2)
            if return_output:
                read_hidden = fused_bmm(xq, w1, b1, 1, a_bf16_exact=query_is_bf16)
                adapted = fused_bmm(read_hidden, w2, b2, 4, nw=nw, nb=nb, eps=eps)
                outputs.append(xq + adapted)
        out = torch.cat(outputs, dim=2) if return_output else q[:, :, :0]
        return (out, w1, b1, w2, b2)

def _read_group(*args):
    return _run_group(*args, True)

def _write_group(query, key, *args):
    return _run_group(key, key, *args, False)

def _checkpoint_read_group(*args):
    return checkpoint(_run_group, *args, True, use_reentrant=False)

def _checkpoint_write_group(query, key, *args):
    return checkpoint(_run_group, key, key, *args, False, use_reentrant=False)

@lru_cache(maxsize=8)
def _compiled_group(return_output, needs_grad, checkpoint_enabled=True):
    functions = {(True, False): _read_group, (False, False): _write_group, (True, True): _checkpoint_read_group, (False, True): _checkpoint_write_group}
    return torch.compile(functions[return_output, needs_grad and checkpoint_enabled], fullgraph=True, dynamic=False, options={'triton.cudagraphs': False})

def resolve_update_granularity(update_granularity, spatial_tokens, length, mini_batch_size, checkpoint_group_size):
    if update_granularity not in ('token', 'frame'):
        raise ValueError(f'Unknown TTT update granularity: {update_granularity}')
    if update_granularity == 'frame':
        if spatial_tokens is None or spatial_tokens <= 0 or length % spatial_tokens:
            raise ValueError('Frame TTT updates require explicit spatial_tokens and whole frames')
        return (int(spatial_tokens), 1)
    return (mini_batch_size, checkpoint_group_size)

def _reference_group(fn, shards, q, k, v, eta, nw, nb, w1, b1, w2, b2, size, eps, reconstruction):
    # Compiling fewer heads changes FP32 reductions. Heads are independent:
    # replicate the local group to the original width, retaining only one copy.
    def full(x, axis=1):
        return torch.cat([x] * shards, dim=axis)

    result = fn(full(q), full(k), full(v), full(eta), full(nw, 0), full(nb, 0),
                full(w1), full(b1), full(w2), full(b2), size, eps, full(reconstruction))
    return tuple(x[:, :q.size(1)].contiguous() for x in result)


def ttt_mlp_scan(query, key, value, eta_token, norm_weight, norm_bias, state, mini_batch_size=16, norm_eps=1e-08, checkpoint_group_size=4, return_output=True, *, backend=None, update_granularity='token', spatial_tokens=None, reconstruction_key=None, checkpoint_enabled=True, reference_shards=1):
    if query.shape != key.shape or key.shape != value.shape or query.ndim != 4:
        raise ValueError('TTT-MLP expects matching Q/K/V [B,H,L,D]')
    if reconstruction_key is None:
        reconstruction_key = key
    if reconstruction_key.shape != key.shape:
        raise ValueError('Reconstruction key must match the memory key shape')
    b, h, length, d = query.shape
    mini_batch_size, checkpoint_group_size = resolve_update_granularity(update_granularity, spatial_tokens, length, mini_batch_size, checkpoint_group_size)
    if d < 2 or mini_batch_size <= 0 or checkpoint_group_size <= 0:
        raise ValueError('Invalid TTT-MLP head dimension or scan group size')
    if eta_token.shape != (b, h, length, 1):
        raise ValueError('Invalid TTT-MLP eta shape')
    shapes = ((b, h, d, 4 * d), (b, h, 1, 4 * d), (b, h, 4 * d, d), (b, h, 1, d))
    if tuple((x.shape for x in state.tensors())) != shapes:
        raise ValueError('Invalid TTT-MLP state shapes; expected d -> 4d -> d')
    if not length:
        return (query if return_output else None, state)
    backend = backend or os.environ.get('TTT_MLP_BACKEND', 'auto')
    if backend not in ('auto', 'eager', 'compile'):
        raise ValueError(f'Unknown TTT_MLP_BACKEND: {backend}')
    use_compile = backend == 'compile' or (backend == 'auto' and query.is_cuda)
    if use_compile and (not query.is_cuda):
        raise ValueError('The compiled TTT-MLP backend requires CUDA; use eager on CPU')
    outputs = []
    values = tuple((x.float() for x in state.tensors()))
    group_tokens = mini_batch_size * checkpoint_group_size
    for start in range(0, length, group_tokens):
        stop = min(start + group_tokens, length)
        args = (query[:, :, start:stop].contiguous(), key[:, :, start:stop].contiguous(), value[:, :, start:stop].contiguous(), eta_token[:, :, start:stop].contiguous(), norm_weight.float(), norm_bias.float(), *values, mini_batch_size, norm_eps, reconstruction_key[:, :, start:stop].contiguous())
        needs_grad = torch.is_grad_enabled() and any((x.requires_grad for x in args if torch.is_tensor(x)))
        if use_compile:
            fn = _compiled_group(return_output, needs_grad, checkpoint_enabled)
            result = _reference_group(fn, reference_shards, *args) if reference_shards > 1 else fn(*args)
        elif needs_grad and checkpoint_enabled:
            result = checkpoint(_run_group, *args, return_output, use_reentrant=False)
        else:
            result = _run_group(*args, return_output)
        values = result[1:]
        if return_output:
            outputs.append(result[0])
    output = torch.cat(outputs, dim=2).to(query.dtype) if return_output else None
    return (output, TTTMLPState(*values))

def _read_delta_group(query, norm_weight, norm_bias, eps, *states):
    """Subtract initial-state reads from adapted-state reads in FP32."""
    query_is_bf16 = query.dtype == torch.bfloat16
    with torch.autocast(device_type=query.device.type, enabled=False):
        query = query.float()
        norm_weight = norm_weight.float()[None, :, None]
        norm_bias = norm_bias.float()[None, :, None]
        w1, b1, w2, b2, initial_w1, initial_b1, initial_w2, initial_b2 = (tensor.float() for tensor in states)
        adapted = fp32_bmm(F.gelu(fp32_bmm(query, w1, a_bf16_exact=query_is_bf16) + b1, approximate='tanh'), w2) + b2
        initial = fp32_bmm(F.gelu(fp32_bmm(query, initial_w1, a_bf16_exact=query_is_bf16) + initial_b1, approximate='tanh'), initial_w2) + initial_b2
        return layer_norm_fp32(adapted, norm_weight, norm_bias, eps) - layer_norm_fp32(initial, norm_weight, norm_bias, eps)

def ttt_mlp_backward_delta(query, key, value, eta_token, norm_weight, norm_bias, initial_state, spatial_tokens, mini_batch_size=16, norm_eps=1e-08, checkpoint_group_size=4, *, backend=None, update_granularity='token', reconstruction_key=None, checkpoint_enabled=True, reference_shards=1):
    """Reverse frames with read-before-write and return adapted-minus-initial reads."""
    if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape:
        raise ValueError('Backward TTT expects matching [B,H,L,D] Q/K/V')
    if spatial_tokens <= 0 or query.shape[2] % spatial_tokens or query.shape[2] == 0:
        raise ValueError('Backward TTT requires whole, nonempty frames')
    if mini_batch_size <= 0 or checkpoint_group_size <= 0:
        raise ValueError('Invalid backward scan group size')
    mini_batch_size, checkpoint_group_size = resolve_update_granularity(update_granularity, spatial_tokens, query.shape[2], mini_batch_size, checkpoint_group_size)
    if reconstruction_key is None:
        reconstruction_key = key
    if reconstruction_key.shape != key.shape:
        raise ValueError('Reconstruction key must match the backward memory key shape')
    frames = query.shape[2] // spatial_tokens
    outputs = [None] * frames
    state = initial_state
    group_tokens = mini_batch_size * checkpoint_group_size
    for frame in range(frames - 1, -1, -1):
        start, end = (frame * spatial_tokens, (frame + 1) * spatial_tokens)
        if frame == frames - 1:
            outputs[frame] = torch.zeros_like(query[:, :, start:end])
        else:
            pieces = []
            for offset in range(start, end, group_tokens):
                stop = min(offset + group_tokens, end)
                args = (query[:, :, offset:stop].contiguous(), norm_weight.float(), norm_bias.float(), norm_eps, *state.tensors(), *initial_state.tensors())
                needs_grad = torch.is_grad_enabled() and any((tensor.requires_grad for tensor in args if torch.is_tensor(tensor)))
                delta = checkpoint(_read_delta_group, *args, use_reentrant=False) if needs_grad and checkpoint_enabled else _read_delta_group(*args)
                pieces.append(delta.to(query.dtype))
            outputs[frame] = torch.cat(pieces, dim=2)
        if frame > 0:
            _, state = ttt_mlp_scan(key[:, :, start:end], key[:, :, start:end], value[:, :, start:end], eta_token[:, :, start:end], norm_weight, norm_bias, state, mini_batch_size, norm_eps, checkpoint_group_size, return_output=False, backend=backend, reconstruction_key=reconstruction_key[:, :, start:end], checkpoint_enabled=checkpoint_enabled, reference_shards=reference_shards)
    return torch.cat(outputs, dim=2)


def ttt_mlp_bidirectional(query, key, value, eta, norm_weight, norm_bias,
                          forward_state, initial_state, spatial_tokens, eps):
    """Three-frame inference: batch independent forward/reverse state updates.

    Recurrent dependencies within each direction remain sequential. The first
    two paired updates and their three independent reads share GEMM launches.
    Returned states are temporary and never committed to persistent history.
    """
    assert query.shape[0] == 1 and query.shape[2] == 3 * spatial_tokens
    assert not torch.is_grad_enabled()
    fstate = forward_state.tensors()
    rstate = initial_state.tensors()
    initial = initial_state.tensors()
    forward_outputs = []
    reverse_outputs = [None, None, torch.zeros_like(query[:, :, -spatial_tokens:])]
    nw = norm_weight.float()[None, :, None, :]
    nb = norm_bias.float()[None, :, None, :]
    with torch.autocast(device_type=query.device.type, enabled=False):
        for step_index in range(2):
            fstart = step_index * spatial_tokens
            rstart = (2 - step_index) * spatial_tokens
            k = torch.cat((key[:, :, fstart:fstart+spatial_tokens], key[:, :, rstart:rstart+spatial_tokens]), dim=0)
            v = torch.cat((value[:, :, fstart:fstart+spatial_tokens], value[:, :, rstart:rstart+spatial_tokens]), dim=0)
            e = torch.cat((eta[:, :, fstart:fstart+spatial_tokens], eta[:, :, rstart:rstart+spatial_tokens]), dim=0)
            states = tuple(torch.cat((f, r), dim=0) for f, r in zip(fstate, rstate))
            result = _run_group(k, k, v, e, norm_weight, norm_bias, *states,
                                spatial_tokens, eps, k, False)
            fstate = tuple(x[:1] for x in result[1:])
            rstate = tuple(x[1:] for x in result[1:])
            fq = query[:, :, fstart:fstart+spatial_tokens]
            rq = query[:, :, rstart-spatial_tokens:rstart]
            q = torch.cat((fq, rq, rq), dim=0).float()
            w1, b1, w2, b2 = (torch.cat((f, r, i), dim=0)
                               for f, r, i in zip(fstate, rstate, initial))
            read_hidden = fused_bmm(q, w1, b1, 1, a_bf16_exact=query.dtype == torch.bfloat16)
            y = fused_bmm(read_hidden, w2, b2, 4, nw=nw, nb=nb, eps=eps)
            forward_outputs.append((fq.float() + y[:1]).to(query.dtype))
            reverse_outputs[1-step_index] = (y[1:2] - y[2:3]).to(query.dtype)
        start = 2 * spatial_tokens
        q, k, v, e = (x[:, :, start:].contiguous() for x in (query, key, value, eta))
        result = _run_group(q, k, v, e, norm_weight, norm_bias, *fstate,
                            spatial_tokens, eps, k, True)
        forward_outputs.append(result[0].to(query.dtype))
    return torch.cat(forward_outputs, dim=2), torch.cat(reverse_outputs, dim=2)
