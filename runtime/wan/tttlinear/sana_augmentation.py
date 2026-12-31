"""Identity-initialized temporal additions used by the AR generator."""

import torch
from torch import nn
from torch.nn import functional as F


def _as_temporal(hidden, spatial_tokens):
    if hidden.ndim != 3 or spatial_tokens <= 0 or hidden.shape[1] % spatial_tokens:
        raise ValueError(
            "Expected [B, frames * spatial_tokens, C] with an explicit spatial grid"
        )
    batch, length, channels = hidden.shape
    frames = length // spatial_tokens
    return (
        hidden.reshape(batch, frames, spatial_tokens, channels)
        .permute(0, 2, 3, 1)
        .reshape(batch * spatial_tokens, channels, frames)
    )


def _from_temporal(hidden, batch, spatial_tokens):
    _, channels, frames = hidden.shape
    return (
        hidden.reshape(batch, spatial_tokens, channels, frames)
        .permute(0, 3, 1, 2)
        .reshape(batch, frames * spatial_tokens, channels)
    )


class TTTKShortConvolution(nn.Module):
    """Projected-K-only convolution: pastaug prefix plus chunk-local reverse."""

    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 4, groups=dim, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, -1] = 1.0

    def forward(self, current_key, prefix_key, spatial_tokens):
        if not torch.is_grad_enabled() and current_key.dtype == torch.bfloat16:
            from .shortconv import short_conv
            return short_conv(current_key, prefix_key, self.conv.weight, spatial_tokens)
        current = _as_temporal(current_key, spatial_tokens)
        if prefix_key is None:
            prefix = current.new_zeros(current.shape[0], current.shape[1], 3)
        else:
            if (
                prefix_key.shape[0] != current_key.shape[0]
                or prefix_key.shape[2] != current_key.shape[2]
            ):
                raise ValueError("prefix/current keys must have matching batch and channels")
            prefix = _as_temporal(prefix_key.to(current_key.dtype), spatial_tokens)[:, :, -1:]
            prefix = F.pad(prefix, (max(0, 3 - prefix.shape[-1]), 0))
        forward = self.conv(torch.cat([prefix, current], dim=-1))
        backward = self.conv(F.pad(current.flip(-1), (3, 0))).flip(-1)
        center = (
            current.float()
            * self.conv.weight[:, 0, -1].float()[None, :, None]
        )
        mixed = forward.float() + backward.float() - center
        return _from_temporal(
            mixed, current_key.shape[0], spatial_tokens
        ).to(current_key.dtype)


class ChunkTemporalFFN(nn.Module):
    """Dense width-3 mixing with the last committed frame on the left."""

    def __init__(self, dim):
        super().__init__()
        self.t_conv = nn.Conv1d(dim, dim, 3, padding=1, bias=False)
        nn.init.zeros_(self.t_conv.weight)

    def forward(self, ff_output, spatial_tokens, last_ff=None):
        current = _as_temporal(ff_output, spatial_tokens)
        temporal_input = current
        if last_ff is not None:
            if (
                last_ff.shape[0] != ff_output.shape[0]
                or last_ff.shape[2] != ff_output.shape[2]
            ):
                raise ValueError(
                    "last/current FFN features must have matching batch and channels"
                )
            last = _as_temporal(
                last_ff.to(ff_output.dtype), spatial_tokens
            )[:, :, -1:]
            temporal_input = torch.cat([last, current], dim=-1)
        temporal = self.t_conv(temporal_input)[:, :, -current.shape[-1]:]
        delta = _from_temporal(temporal, ff_output.shape[0], spatial_tokens)
        return ff_output + delta.to(ff_output.dtype)
