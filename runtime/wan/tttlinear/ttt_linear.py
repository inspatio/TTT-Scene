"""Persistent causal TTT-Linear with a PyTorch oracle and Triton backend.

The mathematical update follows TTT-Video's TTT-Linear layer.  Video chunks
are causal, while tokens inside each fixed-size TTT mini-batch are updated in
parallel.  Fast weights are explicit inputs/outputs so callers can retain them
across autoregressive chunk calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class TTTLinearState:
    weight: torch.Tensor  # [B, H, D, D], always fp32
    bias: torch.Tensor  # [B, H, 1, D], always fp32


def layer_norm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """LayerNorm with the same biased variance definition on both targets and predictions."""
    x = x.float()
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    normalized = (x - mean) * torch.rsqrt(variance + eps)
    return weight.float() * normalized + bias.float()


def layer_norm_l2_grad_fp32(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Gradient d(0.5 * ||LN(prediction) - target||^2) / d prediction."""
    prediction = prediction.float()
    target = target.float()
    width = prediction.shape[-1]
    mean = prediction.mean(dim=-1, keepdim=True)
    variance = prediction.var(dim=-1, keepdim=True, unbiased=False)
    std = torch.sqrt(variance + eps)
    normalized = (prediction - mean) / std
    grad_normalized = (weight.float() * normalized + bias.float() - target) * weight.float()
    return (
        width * grad_normalized
        - grad_normalized.sum(dim=-1, keepdim=True)
        - normalized * (grad_normalized * normalized).sum(dim=-1, keepdim=True)
    ) / (width * std)


def _pad_tokens(x: torch.Tensor, padded_length: int) -> torch.Tensor:
    pad_length = padded_length - x.shape[2]
    if pad_length <= 0:
        return x
    return F.pad(x, (0, 0, 0, pad_length))


def ttt_linear_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    eta_token: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    state: TTTLinearState,
    mini_batch_size: int,
    norm_eps: float,
    return_output: bool = True,
) -> tuple[Optional[torch.Tensor], TTTLinearState]:
    """Readable TTT-Linear scan used as the correctness oracle.

    Inputs use [B, H, L, D]. ``eta_token`` is [B, H, L, 1] and already
    includes the outer base-LR/head-dimension factor.  Each group divides eta
    by its real (unpadded) token count.
    """
    if mini_batch_size <= 0:
        raise ValueError(f"mini_batch_size must be positive, got {mini_batch_size}")
    if query.shape != key.shape or key.shape != value.shape:
        raise ValueError(
            f"TTT q/k/v shapes must match, got q={query.shape}, k={key.shape}, v={value.shape}"
        )
    if eta_token.shape != (*query.shape[:-1], 1):
        raise ValueError(f"invalid eta shape {eta_token.shape} for q shape {query.shape}")

    length = query.shape[2]
    weight_state = state.weight.float()
    bias_state = state.bias.float()
    head_weight = norm_weight.float().view(1, query.shape[1], 1, -1)
    head_bias = norm_bias.float().view(1, query.shape[1], 1, -1)
    outputs = [] if return_output else None

    for start in range(0, length, mini_batch_size):
        end = min(start + mini_batch_size, length)
        group_length = end - start
        q_group = query[:, :, start:end].float()
        k_group = key[:, :, start:end].float()
        v_group = value[:, :, start:end].float()
        eta_group = eta_token[:, :, start:end].float() / float(group_length)

        reconstruction_target = layer_norm_fp32(
            v_group - k_group, head_weight, head_bias, norm_eps
        )
        prediction = k_group @ weight_state + bias_state
        prediction_grad = layer_norm_l2_grad_fp32(
            prediction, reconstruction_target, head_weight, head_bias, norm_eps
        )

        weight_state = weight_state - (eta_group * k_group).transpose(-1, -2) @ prediction_grad
        bias_state = bias_state - (eta_group * prediction_grad).sum(dim=-2, keepdim=True)

        if outputs is not None:
            adapted_query = q_group @ weight_state + bias_state
            adapted_query = layer_norm_fp32(adapted_query, head_weight, head_bias, norm_eps)
            outputs.append(q_group + adapted_query)

    output = None
    if outputs is not None:
        output = torch.cat(outputs, dim=2).to(query.dtype)
    return output, TTTLinearState(weight_state, bias_state)


try:
    import triton  # noqa: F401

    from .ttt_kernels.linear_backward import ttt_linear_scan_backward
    from .ttt_kernels.linear_forward import ttt_linear_scan_forward

    _TRITON_AVAILABLE = True
except (ImportError, RuntimeError):
    _TRITON_AVAILABLE = False


class _PersistentTritonLinear(torch.autograd.Function):
    """TTT-Video Triton autograd function extended to return final fast weights."""

    @staticmethod
    def forward(
        ctx,
        norm_weight,
        norm_bias,
        weight_init,
        bias_init,
        query,
        normalized_value,
        key,
        eta_matrix,
        checkpoint_group_size,
    ):
        batch, heads, num_groups, group_size, width = query.shape
        checkpoint_count = math.ceil(num_groups / checkpoint_group_size)
        device = query.device
        output_dtype = query.dtype

        weight_last = torch.empty(batch, heads, width, width, device=device, dtype=torch.float32)
        bias_last = torch.empty(batch, heads, 1, width, device=device, dtype=torch.float32)
        output = torch.empty(
            batch, heads, num_groups, group_size, width, device=device, dtype=torch.float32
        )
        weight_checkpoints = torch.empty(
            batch, heads, checkpoint_count, width, width, device=device, dtype=torch.float32
        )
        bias_checkpoints = torch.empty(
            batch, heads, checkpoint_count, 1, width, device=device, dtype=torch.float32
        )

        grid = (batch, heads)
        ttt_linear_scan_forward[grid](
            norm_weight.contiguous(),
            norm_bias.contiguous(),
            weight_init.float().contiguous(),
            bias_init.float().contiguous(),
            query.contiguous(),
            normalized_value.contiguous(),
            key.contiguous(),
            eta_matrix.contiguous(),
            weight_last.contiguous(),
            bias_last.contiguous(),
            output.contiguous(),
            weight_checkpoints.contiguous(),
            bias_checkpoints.contiguous(),
            group_size * width,
            width * width,
            group_size * group_size,
            width,
            heads,
            num_groups,
            group_size,
            width,
            checkpoint_count,
            checkpoint_group_size,
        )

        ctx.save_for_backward(
            query,
            normalized_value,
            key,
            eta_matrix,
            norm_weight,
            norm_bias,
            weight_checkpoints,
            bias_checkpoints,
        )
        ctx.checkpoint_count = checkpoint_count
        ctx.checkpoint_group_size = checkpoint_group_size
        ctx.input_dtypes = (
            norm_weight.dtype,
            norm_bias.dtype,
            weight_init.dtype,
            bias_init.dtype,
            query.dtype,
            normalized_value.dtype,
            key.dtype,
            eta_matrix.dtype,
        )
        return output.to(output_dtype), weight_last, bias_last

    @staticmethod
    def backward(ctx, grad_output, grad_weight_last, grad_bias_last):
        (
            query,
            normalized_value,
            key,
            eta_matrix,
            norm_weight,
            norm_bias,
            weight_checkpoints,
            bias_checkpoints,
        ) = ctx.saved_tensors
        batch, heads, num_groups, group_size, width = query.shape
        device = query.device
        mp_dtype = query.dtype
        checkpoint_group_size = ctx.checkpoint_group_size
        checkpoint_count = ctx.checkpoint_count
        (
            norm_weight_dtype,
            norm_bias_dtype,
            weight_init_dtype,
            bias_init_dtype,
            query_dtype,
            normalized_value_dtype,
            key_dtype,
            eta_matrix_dtype,
        ) = ctx.input_dtypes

        if grad_output is None:
            grad_output = torch.zeros_like(query)
        if grad_weight_last is None:
            grad_weight_last = torch.zeros(batch, heads, width, width, device=device)
        if grad_bias_last is None:
            grad_bias_last = torch.zeros(batch, heads, 1, width, device=device)

        weight_init_group = torch.empty(
            batch, heads, checkpoint_group_size, width, width, device=device, dtype=torch.float32
        )
        x_hat_ln_group = torch.empty_like(query, dtype=torch.float32)[:, :, :checkpoint_group_size]
        std_ln_group = torch.empty(
            batch, heads, checkpoint_group_size, group_size, 1, device=device, dtype=torch.float32
        )
        prediction_grad_group = torch.empty_like(x_hat_ln_group)
        x_hat_fused_group = torch.empty_like(x_hat_ln_group)
        grad_x_hat_fused_group = torch.empty_like(x_hat_ln_group)
        grad_output_fused_group = torch.empty_like(x_hat_ln_group)
        std_fused_group = torch.empty_like(std_ln_group)

        grad_norm_weight = torch.empty(batch, heads, 1, width, device=device, dtype=torch.float32)
        grad_norm_bias = torch.empty(batch, heads, 1, width, device=device, dtype=torch.float32)
        grad_weight_init = torch.empty(batch, heads, width, width, device=device, dtype=torch.float32)
        grad_bias_init = torch.empty(batch, heads, 1, width, device=device, dtype=torch.float32)
        grad_query = torch.empty_like(query, dtype=torch.float32)
        grad_value = torch.empty_like(normalized_value, dtype=torch.float32)
        grad_key = torch.empty_like(key, dtype=torch.float32)
        grad_eta = torch.empty_like(eta_matrix, dtype=torch.float32)

        grid = (batch, heads)
        ttt_linear_scan_backward[grid](
            query.contiguous(),
            normalized_value.contiguous(),
            key.contiguous(),
            eta_matrix.contiguous(),
            norm_weight.contiguous(),
            norm_bias.contiguous(),
            weight_checkpoints.contiguous(),
            bias_checkpoints.contiguous(),
            grad_weight_last.float().contiguous(),
            grad_bias_last.float().contiguous(),
            grad_output.contiguous(),
            weight_init_group.contiguous(),
            x_hat_ln_group.contiguous(),
            std_ln_group.contiguous(),
            prediction_grad_group.contiguous(),
            x_hat_fused_group.contiguous(),
            grad_x_hat_fused_group.contiguous(),
            grad_output_fused_group.contiguous(),
            std_fused_group.contiguous(),
            grad_norm_weight.contiguous(),
            grad_norm_bias.contiguous(),
            grad_weight_init.contiguous(),
            grad_bias_init.contiguous(),
            grad_query.contiguous(),
            grad_value.contiguous(),
            grad_key.contiguous(),
            grad_eta.contiguous(),
            group_size * width,
            width * width,
            group_size * group_size,
            width,
            heads,
            num_groups,
            group_size,
            width,
            checkpoint_count,
            checkpoint_group_size,
        )

        return (
            grad_norm_weight.sum(dim=0).squeeze(1).to(norm_weight_dtype),
            grad_norm_bias.sum(dim=0).squeeze(1).to(norm_bias_dtype),
            grad_weight_init.to(weight_init_dtype),
            grad_bias_init.to(bias_init_dtype),
            grad_query.to(query_dtype),
            grad_value.to(normalized_value_dtype),
            grad_key.to(key_dtype),
            grad_eta.to(eta_matrix_dtype),
            None,
        )


def ttt_linear_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    eta_token: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    state: TTTLinearState,
    mini_batch_size: int,
    norm_eps: float,
    checkpoint_group_size: int,
    return_output: bool = True,
) -> tuple[Optional[torch.Tensor], TTTLinearState]:
    if not _TRITON_AVAILABLE or not query.is_cuda:
        raise RuntimeError("Triton TTT-Linear requires Triton and CUDA tensors")
    if abs(float(norm_eps) - 1.0e-8) > 1.0e-12:
        raise ValueError("The production Triton kernel currently requires ttt_norm_eps=1e-8")
    if query.shape != key.shape or key.shape != value.shape:
        raise ValueError("TTT q/k/v shapes must match")

    batch, heads, length, width = query.shape
    padded_length = math.ceil(length / mini_batch_size) * mini_batch_size
    q_padded = _pad_tokens(query, padded_length)
    k_padded = _pad_tokens(key, padded_length)
    v_padded = _pad_tokens(value, padded_length)
    eta_padded = _pad_tokens(eta_token, padded_length)
    num_groups = padded_length // mini_batch_size

    q_grouped = q_padded.reshape(batch, heads, num_groups, mini_batch_size, width)
    k_grouped = k_padded.reshape(batch, heads, num_groups, mini_batch_size, width)
    v_grouped = v_padded.reshape(batch, heads, num_groups, mini_batch_size, width)
    eta_grouped = eta_padded.reshape(batch, heads, num_groups, mini_batch_size, 1)

    valid_counts = torch.full(
        (num_groups,), mini_batch_size, device=query.device, dtype=torch.float32
    )
    valid_counts[-1] = length - (num_groups - 1) * mini_batch_size
    eta_grouped = eta_grouped / valid_counts.view(1, 1, num_groups, 1, 1)
    eta_matrix = eta_grouped.transpose(-1, -2).expand(
        batch, heads, num_groups, mini_batch_size, mini_batch_size
    ).contiguous()

    head_weight = norm_weight.view(1, heads, 1, 1, width)
    head_bias = norm_bias.view(1, heads, 1, 1, width)
    target = layer_norm_fp32(v_grouped - k_grouped, head_weight, head_bias, norm_eps)
    normalized_value = (target + k_grouped.float()).to(query.dtype)

    output, weight_last, bias_last = _PersistentTritonLinear.apply(
        norm_weight,
        norm_bias,
        state.weight,
        state.bias,
        q_grouped,
        normalized_value,
        k_grouped,
        eta_matrix,
        min(max(int(checkpoint_group_size), 1), num_groups),
    )
    flat_output = output.reshape(batch, heads, padded_length, width)[:, :, :length]
    return (
        flat_output if return_output else None,
        TTTLinearState(weight_last, bias_last),
    )


def ttt_linear_scan(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    eta_token: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    state: TTTLinearState,
    mini_batch_size: int,
    norm_eps: float,
    checkpoint_group_size: int,
    return_output: bool = True,
    force_reference: bool = False,
) -> tuple[Optional[torch.Tensor], TTTLinearState]:
    if query.shape[2] == 0:
        return (query if return_output else None), state
    if query.is_cuda and _TRITON_AVAILABLE and not force_reference:
        return ttt_linear_triton(
            query,
            key,
            value,
            eta_token,
            norm_weight,
            norm_bias,
            state,
            mini_batch_size,
            norm_eps,
            checkpoint_group_size,
            return_output,
        )
    return ttt_linear_reference(
        query,
        key,
        value,
        eta_token,
        norm_weight,
        norm_bias,
        state,
        mini_batch_size,
        norm_eps,
        return_output,
    )
