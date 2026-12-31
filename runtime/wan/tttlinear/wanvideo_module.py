import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from diffusers.models.attention import AttentionModuleMixin, FeedForward
except ImportError:
    from diffusers.models.attention import FeedForward

    class AttentionModuleMixin:
        """Compatibility shim for diffusers releases before the mixin was added."""

        pass
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
)
from diffusers.models.normalization import FP32LayerNorm
from .attention import flash_attention
from .scope_rt import RTCoordinatePE, inject_scope_rt
from .ttt_linear import TTTLinearState, layer_norm_fp32, ttt_linear_scan


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("softplus target must be positive")
    return value + math.log(-math.expm1(-value))

class WanRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    
def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x

def get_1d_rotary_pos_embed(
    dim: int,
    pos,
    theta: float = 10000.0,
    use_real=False,
    linear_factor=1.0,
    ntk_factor=1.0,
    repeat_interleave_real=True,
    freqs_dtype=torch.float32,  #  torch.float32, torch.float64 (flux)
):
    """
    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim' and the end
    index 'end'. The 'theta' parameter scales the frequencies. The returned tensor contains complex values in complex64
    data type.

    Args:
        dim (`int`): Dimension of the frequency tensor.
        pos (`np.ndarray` or `int`): Position indices for the frequency tensor. [S] or scalar
        theta (`float`, *optional*, defaults to 10000.0):
            Scaling factor for frequency computation. Defaults to 10000.0.
        use_real (`bool`, *optional*):
            If True, return real part and imaginary part separately. Otherwise, return complex numbers.
        linear_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor for the context extrapolation. Defaults to 1.0.
        ntk_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor for the NTK-Aware RoPE. Defaults to 1.0.
        repeat_interleave_real (`bool`, *optional*, defaults to `True`):
            If `True` and `use_real`, real part and imaginary part are each interleaved with themselves to reach `dim`.
            Otherwise, they are concateanted with themselves.
        freqs_dtype (`torch.float32` or `torch.float64`, *optional*, defaults to `torch.float32`):
            the dtype of the frequency tensor.
    Returns:
        `torch.Tensor`: Precomputed frequency tensor with complex exponentials. [S, D/2]
    """
    import numpy as np
    assert dim % 2 == 0

    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)  # type: ignore  # [S]

    theta = theta * ntk_factor
    freqs = (
        1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim)) / linear_factor
    )  # [D/2]
    freqs = torch.outer(pos, freqs)  # type: ignore   # [S, D/2]
    is_npu = freqs.device.type == "npu"
    if is_npu:
        freqs = freqs.float()
    if use_real and repeat_interleave_real:
        # flux, hunyuan-dit, cogvideox
        freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2) # [S, D]
        freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2) # [S, D]
        return freqs_cos, freqs_sin
    elif use_real:
        # stable audio, allegro
        freqs_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1) # [S, D]
        freqs_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)  # [S, D]
        return freqs_cos, freqs_sin
    else:
        # lumina
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64     # [S, D/2]
        return freqs_cis

def _get_qkv_projections(attn: "WanAttention", hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor):
    # encoder_hidden_states is only passed for cross-attention
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states

    if attn.fused_projections:
        if attn.cross_attention_dim_head is None:
            # In self-attention layers, we can fuse the entire QKV projection into a single linear
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            # In cross-attention layers, we can only fuse the KV projections into a single linear
            query = attn.to_q(hidden_states)
            key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
    else:
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
    return query, key, value


def apply_rotary_emb(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
):
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(hidden_states).to(torch.float64)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.float()

class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

    def init_freqs(self,device='cpu'):
        h_dim = w_dim = 2 * (self.attention_head_dim // 6)
        t_dim = self.attention_head_dim - h_dim - w_dim 
        freqs_cos = []
        freqs_sin = []
        for dim in [t_dim, h_dim, w_dim]:
            freq_cos, freq_sin = get_1d_rotary_pos_embed(
                dim,
                self.max_seq_len,
                self.theta,
                use_real=True,
                repeat_interleave_real=True,
                freqs_dtype=torch.float64,
            ) 
            freqs_cos.append(freq_cos)
            freqs_sin.append(freq_sin)
        self.freqs_cos = (torch.cat(freqs_cos, dim=1)).to(device)
        self.freqs_sin = (torch.cat(freqs_sin, dim=1)).to(device)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w

        split_sizes = [
            self.attention_head_dim - 2 * (self.attention_head_dim // 3),
            self.attention_head_dim // 3,
            self.attention_head_dim // 3,
        ]

        freqs_cos = self.freqs_cos.split(split_sizes, dim=1)
        freqs_sin = self.freqs_sin.split(split_sizes, dim=1)

        freqs_cos_f = freqs_cos[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_h = freqs_cos[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_w = freqs_cos[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_sin_f = freqs_sin[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_h = freqs_sin[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_w = freqs_sin[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_cos = torch.cat([freqs_cos_f, freqs_cos_h, freqs_cos_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)
        freqs_sin = torch.cat([freqs_sin_f, freqs_sin_h, freqs_sin_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)
        return freqs_cos, freqs_sin

class WanPatchEmbed(nn.Conv3d):
    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # 'strict' always be 'True` when calling each module's `_load_from_state_dict()` method
        # in the official implementation of PyTorch's `load_state_dict()` method.
        if prefix + "weight" not in state_dict:
            return super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
        if self.weight.shape != state_dict[prefix + "weight"].shape:
            assert len(self.weight.shape) == len(state_dict[prefix + "weight"].shape)
            in_channel = self.weight.shape[1]
            state_in_channel = state_dict[prefix + "weight"].shape[1]
            weight = state_dict[prefix + "weight"]
            state_dict[prefix + "weight"] = torch.zeros_like(
                self.weight, requires_grad=False
            )
            if in_channel > state_in_channel:
                state_dict[prefix + "weight"][:, :state_in_channel] = weight
            else:
                state_dict[prefix + "weight"][:, :in_channel] = weight[:, :in_channel]
        return super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

class WanSelfAttention(torch.nn.Module, AttentionModuleMixin): 
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        eps: float = 1e-5,
        dropout: float = 0.0,
        ttt_norm_eps: float = 1e-8,
        ttt_history_ratio: float = 1.0,
        ttt_output_gate_init: float = 0.1,
        ttt_output_gate_floor: float = 0.05,
        ttt_base_lr: float = 1.0,
        ttt_mini_batch_size: int = 16,
        ttt_scan_checkpoint_group_size: int = 4,
        attention_mode: str = "softmax",
    ):
        super().__init__()

        self.inner_dim = dim_head * heads
        self.heads = heads 
        self.kv_inner_dim = self.inner_dim
        # AttentionModuleMixin initializes this in newer diffusers releases.
        # This custom attention always starts with separate Q/K/V projections.
        self.fused_projections = False
        if attention_mode not in {"softmax", "ttt_linear"}:
            raise ValueError(f"Unsupported attention_mode={attention_mode!r}")
        self.attention_mode = attention_mode
        self.enable_ttt_history = attention_mode == "ttt_linear"
        self.ttt_norm_eps = float(ttt_norm_eps)
        self.ttt_history_ratio = float(ttt_history_ratio) if self.enable_ttt_history else 0.0
        self.ttt_output_gate_init = float(ttt_output_gate_init)
        self.ttt_output_gate_floor = float(ttt_output_gate_floor)
        self.ttt_base_lr = float(ttt_base_lr)
        self.ttt_mini_batch_size = int(ttt_mini_batch_size)
        self.ttt_scan_checkpoint_group_size = int(ttt_scan_checkpoint_group_size)
        if self.ttt_mini_batch_size <= 0:
            raise ValueError("ttt_mini_batch_size must be positive")
        if not 0.0 <= self.ttt_output_gate_floor < self.ttt_output_gate_init:
            raise ValueError("ttt_output_gate_init must be greater than the non-negative gate floor")
        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.inner_dim, dim, bias=True),
                torch.nn.Dropout(dropout),
            ]
        )
        if self.enable_ttt_history:
            self.ttt_history_output_gate = torch.nn.Linear(dim, heads, bias=True)
            with torch.no_grad():
                nn.init.zeros_(self.ttt_history_output_gate.weight)
                self.ttt_history_output_gate.bias.fill_(
                    _inverse_softplus(self.ttt_output_gate_init - self.ttt_output_gate_floor)
                )
            self._init_ttt_state()
            self._ttt_diagnostics_enabled = False
            self._ttt_diagnostics = {}
        self.norm_q = WanRMSNorm(dim_head * heads, eps=eps)
        self.norm_k = WanRMSNorm(dim_head * heads, eps=eps)

    def _init_ttt_state(self):
        d = self.inner_dim // self.heads
        self.ttt_weight = nn.Parameter(torch.empty(self.heads, d, d))
        self.ttt_bias = nn.Parameter(torch.zeros(self.heads, 1, d))
        self.ttt_norm_weight = nn.Parameter(torch.ones(self.heads, d))
        self.ttt_norm_bias = nn.Parameter(torch.zeros(self.heads, d))
        self.ttt_lr_weight = nn.Parameter(torch.empty(self.heads, 1, self.inner_dim))
        self.ttt_lr_bias = nn.Parameter(torch.zeros(self.heads, 1))
        self.init_ttt_state_()

    def init_ttt_state_(self):
        if not hasattr(self, "ttt_weight"):
            return
        with torch.no_grad():
            nn.init.normal_(self.ttt_weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ttt_bias)
            nn.init.ones_(self.ttt_norm_weight)
            nn.init.zeros_(self.ttt_norm_bias)
            nn.init.normal_(self.ttt_lr_weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.ttt_lr_bias)

    def reset_ttt_cache_(self, attention_cache, batch_size, device):
        attention_cache["ttt_weight"] = (
            self.ttt_weight.detach().float().unsqueeze(0)
            .expand(batch_size, -1, -1, -1).clone().to(device)
        )
        attention_cache["ttt_bias"] = (
            self.ttt_bias.detach().float().unsqueeze(0)
            .expand(batch_size, -1, -1, -1).clone().to(device)
        )

    def _ensure_ttt_cache(self, attention_cache, batch_size, device):
        if attention_cache is None:
            return
        if attention_cache.get("_ttt_initialized", False):
            return
        self.reset_ttt_cache_(attention_cache, batch_size, device)
        attention_cache["_ttt_initialized"] = True

    def _cache_with_init_grad(self, cached, init_param):
        if cached.requires_grad or cached.grad_fn is not None:
            return cached.float()
        init = init_param.float().unsqueeze(0)
        return cached.float() + (init - init.detach())

    @staticmethod
    def _has_ttt_history(attention_cache):
        return attention_cache is not None and attention_cache.get("_ttt_initialized", False)

    def _ttt_qk(self, query, key, value, rotary_emb):
        q_norm = F.normalize(query.float(), p=2, dim=-1, eps=self.ttt_norm_eps).type_as(value)
        k_norm = F.normalize(key.float(), p=2, dim=-1, eps=self.ttt_norm_eps).type_as(value)
        q_rope = rotary_emb.get("ttt_q", rotary_emb["softmax"]) if isinstance(rotary_emb, dict) else rotary_emb
        k_rope = rotary_emb.get("ttt_k", rotary_emb["softmax"]) if isinstance(rotary_emb, dict) else rotary_emb
        q_ttt = apply_rotary_emb(q_norm, *q_rope).type_as(value)
        k_ttt = apply_rotary_emb(k_norm, *k_rope).type_as(value)
        return q_ttt, k_ttt

    @staticmethod
    def _clone_ttt_cache(attention_cache):
        return {
            "ttt_weight": attention_cache["ttt_weight"],
            "ttt_bias": attention_cache["ttt_bias"],
            "_ttt_initialized": True,
        }

    def _ttt_eta(self, hidden_states):
        logits = torch.einsum(
            "bld,hcd->bhlc", hidden_states.float(), self.ttt_lr_weight.float()
        ) + self.ttt_lr_bias.float().view(1, self.heads, 1, 1)
        head_dim = self.inner_dim // self.heads
        return self.ttt_base_lr * torch.sigmoid(logits) / float(head_dim)

    def _ttt_scan_impl(
        self, attention_cache, query, key, value, gate_input, return_output, spatial_tokens=None
    ):
        batch = key.shape[0]
        self._ensure_ttt_cache(attention_cache, batch, key.device)
        state = TTTLinearState(
            self._cache_with_init_grad(attention_cache["ttt_weight"], self.ttt_weight),
            self._cache_with_init_grad(attention_cache["ttt_bias"], self.ttt_bias),
        )
        weight_before = state.weight
        output, state = ttt_linear_scan(
            query.permute(0, 2, 1, 3).contiguous(),
            key.permute(0, 2, 1, 3).contiguous(),
            value.permute(0, 2, 1, 3).contiguous(),
            self._ttt_eta(gate_input),
            self.ttt_norm_weight,
            self.ttt_norm_bias,
            state,
            self.ttt_mini_batch_size,
            self.ttt_norm_eps,
            self.ttt_scan_checkpoint_group_size,
            return_output=return_output,
        )
        attention_cache["ttt_weight"] = state.weight
        attention_cache["ttt_bias"] = state.bias
        if self._ttt_diagnostics_enabled:
            reduce_dims = (0, 2)
            eta = self._ttt_eta(gate_input).detach().float().squeeze(-1)
            delta = (state.weight.detach().float() - weight_before.detach().float())
            delta_norm = delta.square().sum(dim=(-1, -2)).sqrt().mean(dim=0)
            base_norm = weight_before.detach().float().square().sum(dim=(-1, -2)).sqrt().mean(dim=0)
            self._ttt_diagnostics.update(
                eta_mean=eta.mean(dim=reduce_dims).cpu(),
                eta_std=eta.std(dim=reduce_dims, unbiased=False).cpu(),
                weight_update_relative=(delta_norm / base_norm.clamp_min(1e-12)).cpu(),
                state_finite=torch.tensor(
                    bool(torch.isfinite(state.weight).all() and torch.isfinite(state.bias).all())
                ),
            )
        if output is None:
            return None
        return output.permute(0, 2, 1, 3).contiguous().to(value.dtype)

    def _ttt_scan(self, attention_cache, query, key, value, gate_input, return_output, track_grad=None, spatial_tokens=None, **scan_kwargs):
        if track_grad is None:
            track_grad = torch.is_grad_enabled()
        if track_grad:
            return self._ttt_scan_impl(
                attention_cache, query, key, value, gate_input, return_output, spatial_tokens=spatial_tokens, **scan_kwargs
            )
        with torch.no_grad():
            return self._ttt_scan_impl(
                attention_cache, query, key, value, gate_input, return_output, spatial_tokens=spatial_tokens, **scan_kwargs
            )

    def _ttt_update_cache(self, attention_cache, key, value, gate_input, track_grad=None, spatial_tokens=None, **scan_kwargs):
        return self._ttt_scan(
            attention_cache, key, key, value, gate_input,
            return_output=False, track_grad=track_grad, spatial_tokens=spatial_tokens, **scan_kwargs,
        )

    def _ttt_read_cache(self, attention_cache, query, dtype):
        b = query.shape[0]
        self._ensure_ttt_cache(attention_cache, b, query.device)
        query_bhld = query.permute(0, 2, 1, 3).float()
        weight_state = self._cache_with_init_grad(attention_cache["ttt_weight"], self.ttt_weight)
        bias_state = self._cache_with_init_grad(attention_cache["ttt_bias"], self.ttt_bias)
        ln_weight = self.ttt_norm_weight.float().view(1, self.heads, 1, -1)
        ln_bias = self.ttt_norm_bias.float().view(1, self.heads, 1, -1)
        adapted = layer_norm_fp32(
            query_bhld @ weight_state + bias_state,
            ln_weight, ln_bias, self.ttt_norm_eps,
        )
        out = query_bhld + adapted
        return out.permute(0, 2, 1, 3).contiguous().to(dtype)

    def _ttt_history_residual(self, attention_cache, query, dtype, gate_input):
        ttt_output = self._ttt_read_cache(attention_cache, query, dtype)
        return self._apply_ttt_history_output_gate(ttt_output, gate_input)

    def _ttt_update_then_read(self, attention_cache, query, key, value, dtype, gate_input, track_grad=None, spatial_tokens=None, **scan_kwargs):
        temp_cache = (
            self._clone_ttt_cache(attention_cache)
            if self._has_ttt_history(attention_cache)
            else {}
        )
        ttt_output = self._ttt_scan(
            temp_cache, query, key, value, gate_input,
            return_output=True, track_grad=track_grad, spatial_tokens=spatial_tokens, **scan_kwargs,
        )
        return self._apply_ttt_history_output_gate(ttt_output.to(dtype), gate_input)

    def _apply_ttt_history_output_gate(self, ttt_output, gate_input, reference_rows=None):
        """Apply the learnable history-only gate to [B, L, H, D] output."""
        if gate_input is None:
            return ttt_output
        if reference_rows is not None:
            rows = gate_input.size(1)
            padded = F.pad(gate_input, (0, 0, 0, reference_rows - rows))
            logits = self.ttt_history_output_gate(padded)[:, :rows].contiguous()
        else:
            logits = self.ttt_history_output_gate(gate_input)
        gate = self.ttt_output_gate_floor + F.softplus(logits.float())
        if self._ttt_diagnostics_enabled:
            head_gate = gate.detach().permute(0, 2, 1).float()
            self._ttt_diagnostics.update(
                gate_min=head_gate.amin(dim=(0, 2)).cpu(),
                gate_mean=head_gate.mean(dim=(0, 2)).cpu(),
                gate_max=head_gate.amax(dim=(0, 2)).cpu(),
            )
        return ttt_output * gate.unsqueeze(-1).to(ttt_output.dtype)

    def set_ttt_diagnostics(self, enabled):
        if not self.enable_ttt_history:
            return
        self._ttt_diagnostics_enabled = bool(enabled)
        if enabled:
            self._ttt_diagnostics = {}

    def get_ttt_diagnostics(self):
        return dict(getattr(self, "_ttt_diagnostics", {}))

    def _record_ttt_output_norms(self, exact_output, ttt_output):
        if not self._ttt_diagnostics_enabled:
            return
        exact_norm = exact_output.detach().float().square().sum(dim=-1).sqrt().mean(dim=(0, 1))
        ttt_norm = ttt_output.detach().float().square().sum(dim=-1).sqrt().mean(dim=(0, 1))
        self._ttt_diagnostics.update(
            softmax_output_norm=exact_norm.cpu(),
            ttt_output_norm=ttt_norm.cpu(),
            ttt_to_softmax_norm=(ttt_norm / exact_norm.clamp_min(1e-12)).cpu(),
        )

    @staticmethod
    def _chunk_ranges(num_tokens, chunk_tokens):
        return [
            (start, min(start + chunk_tokens, num_tokens))
            for start in range(0, num_tokens, chunk_tokens)
        ]

    def _reference_chunk_causal_softmax(
        self, query, key, value, target_tokens, chunk_tokens, split_chunk=0
    ):
        """Update reference tokens without exposing a reference chunk to its future."""
        ref_query = query[:, target_tokens:]
        ref_key = key[:, target_tokens:]
        ref_value = value[:, target_tokens:]
        outputs = []
        for start, end in self._chunk_ranges(ref_query.shape[1], chunk_tokens):
            outputs.append(
                flash_attention(
                    q=ref_query[:, start:end],
                    k=ref_key[:, :end],
                    v=ref_value[:, :end],
                    window_size=(-1, -1),
                )
            )
        return torch.cat(outputs, dim=1)

    def _target_chunk_causal_softmax(
        self,
        query,
        key,
        value,
        target_tokens,
        chunk_tokens,
        split_chunk=0,
        ref_split_chunk=None,
        exclude_clean_prefix=False,
    ):
        """Chunk-causal target attention, evaluated in slices to avoid a dense mask."""
        outputs = []
        suffix_start = int(split_chunk) * chunk_tokens
        for start, end in self._chunk_ranges(target_tokens, chunk_tokens):
            if exclude_clean_prefix and end <= suffix_start:
                continue
            target_k_start = suffix_start if exclude_clean_prefix else 0
            ref_end = target_tokens + min(end, key.shape[1] - target_tokens)
            visible_key = torch.cat(
                [key[:, target_k_start:end], key[:, target_tokens:ref_end]], dim=1
            )
            visible_value = torch.cat(
                [value[:, target_k_start:end], value[:, target_tokens:ref_end]], dim=1
            )
            outputs.append(
                flash_attention(
                    q=query[:, start:end],
                    k=visible_key,
                    v=visible_value,
                    window_size=(-1, -1),
                )
            )
        if not outputs:
            return query[:, :0]
        return torch.cat(outputs, dim=1)

    def _joint_chunk_causal_softmax(
        self, query, key, value, target_tokens, chunk_tokens, target_start=0
    ):
        """Ref-first K/V with causal visibility determined by the real block time."""
        ref_start = target_tokens
        target_outputs = []
        ref_outputs = []
        for start, end in self._chunk_ranges(target_tokens, chunk_tokens):
            visible_target = (
                key[:, target_start:end] if end > target_start else key[:, :0]
            )
            visible_target_value = (
                value[:, target_start:end] if end > target_start else value[:, :0]
            )
            visible_key = torch.cat(
                [key[:, ref_start:ref_start + end], visible_target], dim=1
            )
            visible_value = torch.cat(
                [value[:, ref_start:ref_start + end], visible_target_value], dim=1
            )
            target_q_start = max(start, target_start)
            target_query = query[:, target_q_start:end]
            ref_query = query[:, ref_start + start:ref_start + end]
            target_query_tokens = target_query.shape[1]
            joint_output = flash_attention(
                q=torch.cat([target_query, ref_query], dim=1),
                k=visible_key,
                v=visible_value,
                window_size=(-1, -1),
            )
            if target_query_tokens:
                target_outputs.append(joint_output[:, :target_query_tokens])
            ref_outputs.append(joint_output[:, target_query_tokens:])
        target_output = torch.cat(target_outputs, dim=1) if target_outputs else query[:, :0]
        return target_output, torch.cat(ref_outputs, dim=1)

    def _chunk_training_attention(
        self, query, key, value, layout, gate_input=None, q_ttt=None, k_ttt=None
    ):
        target_tokens = int(layout["target_tokens"])
        chunk_tokens = int(layout["chunk_tokens"])
        split_chunk = int(layout["split_chunk"])
        if target_tokens <= 0 or chunk_tokens <= 0 or target_tokens >= query.shape[1]:
            raise ValueError(f"invalid chunk attention layout: {layout}")

        target_output, ref_output = self._joint_chunk_causal_softmax(
            query, key, value, target_tokens, chunk_tokens, target_start=0
        )
        if self.attention_mode == "softmax":
            return torch.cat([target_output, ref_output], dim=1)

        prefix_tokens = min(split_chunk * chunk_tokens, target_tokens)
        suffix_exact, _ = self._joint_chunk_causal_softmax(
            query, key, value, target_tokens, chunk_tokens,
            target_start=prefix_tokens,
        )
        num_chunks = target_tokens // chunk_tokens
        clean_chunk_mask = layout.get("clean_chunk_mask")
        if clean_chunk_mask is None:
            clean_chunk_mask = torch.arange(num_chunks, device=query.device)[None, :] < split_chunk
            clean_chunk_mask = clean_chunk_mask.expand(query.shape[0], -1)
        if clean_chunk_mask.shape != (query.shape[0], num_chunks):
            raise ValueError(
                f"clean_chunk_mask must have shape {(query.shape[0], num_chunks)}, "
                f"got {tuple(clean_chunk_mask.shape)}"
            )

        # One state machine is shared with AR execution.  Older clean writes are
        # detached; the last clean write and all temporary noisy writes retain
        # gradients.  State is still advanced per sample when clean-prefix
        # lengths differ because of teacher_forcing_clean.
        temp_cache = {}
        history_chunks = []
        for chunk_index, (start, end) in enumerate(
            self._chunk_ranges(target_tokens, chunk_tokens)
        ):
            clean_mask = clean_chunk_mask[:, chunk_index]
            next_clean = (
                clean_chunk_mask[:, chunk_index + 1]
                if chunk_index + 1 < num_chunks
                else torch.zeros_like(clean_mask)
            )
            old_clean_mask = clean_mask & next_clean

            self._ensure_ttt_cache(temp_cache, query.shape[0], query.device)
            if bool(old_clean_mask.any()):
                state_mask = old_clean_mask[:, None, None, None]
                temp_cache["ttt_weight"] = torch.where(
                    state_mask,
                    temp_cache["ttt_weight"].detach(),
                    temp_cache["ttt_weight"],
                )
                temp_cache["ttt_bias"] = torch.where(
                    state_mask,
                    temp_cache["ttt_bias"].detach(),
                    temp_cache["ttt_bias"],
                )

            chunk_key = k_ttt[:, start:end]
            chunk_value = value[:, start:end]
            chunk_gate_input = gate_input[:, start:end]
            if bool(old_clean_mask.any()):
                input_mask = old_clean_mask[:, None, None, None]
                chunk_key = torch.where(input_mask, chunk_key.detach(), chunk_key)
                chunk_value = torch.where(input_mask, chunk_value.detach(), chunk_value)
                gate_mask = old_clean_mask[:, None, None]
                chunk_gate_input = torch.where(
                    gate_mask, chunk_gate_input.detach(), chunk_gate_input
                )

            raw_history = self._ttt_scan(
                temp_cache,
                q_ttt[:, start:end],
                chunk_key,
                chunk_value,
                chunk_gate_input,
                return_output=True,
                track_grad=torch.is_grad_enabled(),
            )
            if bool(old_clean_mask.any()):
                state_mask = old_clean_mask[:, None, None, None]
                temp_cache["ttt_weight"] = torch.where(
                    state_mask,
                    temp_cache["ttt_weight"].detach(),
                    temp_cache["ttt_weight"],
                )
                temp_cache["ttt_bias"] = torch.where(
                    state_mask,
                    temp_cache["ttt_bias"].detach(),
                    temp_cache["ttt_bias"],
                )
            history = self._apply_ttt_history_output_gate(
                raw_history, gate_input[:, start:end]
            )
            history_chunks.append(history)

        history = torch.cat(history_chunks, dim=1)
        noisy_token_mask = (~clean_chunk_mask).repeat_interleave(chunk_tokens, dim=1)
        suffix_history = history[:, prefix_tokens:target_tokens]
        suffix_history = suffix_history * noisy_token_mask[:, prefix_tokens:, None, None].to(
            suffix_history.dtype
        )
        target_output = torch.cat(
            [
                target_output[:, :prefix_tokens],
                suffix_exact + self.ttt_history_ratio * suffix_history,
            ],
            dim=1,
        )
        return torch.cat([target_output, ref_output], dim=1)

    def _chunk_cache_attention(
        self,
        query,
        key,
        value,
        kv_cache,
        kv_size,
        target_tokens,
        cache_write,
        cache_layout=None,
        gate_input=None,
        q_ttt=None,
        k_ttt=None,
    ):
        """AR context commit or prediction using exact K/V plus TTT history."""
        if cache_layout is None:
            raise ValueError("chunk cache attention requires an explicit cache_layout")
        phase = cache_layout.get("phase")
        ref_tokens = int(cache_layout.get("ref_tokens", 0))
        differentiable_write = bool(
            cache_layout.get("differentiable_ttt_write", False)
        )

        if phase in {"context", "context_ref", "context_related", "context_target"}:
            if not cache_write:
                raise ValueError(f"AR {phase} phase must write its context cache")
            if phase == "context":
                if target_tokens <= 0 or ref_tokens != target_tokens:
                    raise ValueError(f"invalid joint AR context layout: {cache_layout}")
                target_key = key[:, :target_tokens]
                target_value = value[:, :target_tokens]
                ref_key = key[:, target_tokens:target_tokens + ref_tokens]
                ref_value = value[:, target_tokens:target_tokens + ref_tokens]
                hidden_states = flash_attention(
                    q=query,
                    k=torch.cat([ref_key, target_key], dim=1),
                    v=torch.cat([ref_value, target_value], dim=1),
                    window_size=(-1, -1),
                )
                end = kv_size + target_tokens
                if end > kv_cache["ref_k"].shape[1]:
                    raise ValueError("chunk cache capacity is smaller than required")
                if self.attention_mode == "softmax":
                    kv_cache["target_k"][:, kv_size:end] = target_key
                    kv_cache["target_v"][:, kv_size:end] = target_value
                kv_cache["ref_k"][:, kv_size:end] = ref_key
                kv_cache["ref_v"][:, kv_size:end] = ref_value
                if self.enable_ttt_history:
                    self._ttt_update_cache(
                        kv_cache,
                        k_ttt[:, :target_tokens],
                        target_value,
                        gate_input[:, :target_tokens],
                        track_grad=differentiable_write,
                    )
                return hidden_states

            if phase == "context_target":
                # T2V: commit the previous generated block without a reference.
                if ref_tokens or target_tokens <= 0 or query.shape[1] != target_tokens:
                    raise ValueError(f"invalid target-only AR context: {cache_layout}")
                if self.attention_mode == "softmax":
                    kv_cache["target_k"][:, :target_tokens] = key
                    kv_cache["target_v"][:, :target_tokens] = value
                if self.enable_ttt_history:
                    self._ttt_update_cache(
                        kv_cache, k_ttt, value, gate_input,
                        track_grad=differentiable_write,
                    )
                return flash_attention(q=query, k=key, v=value, window_size=(-1, -1))

            if phase == "context_related":
                related_tokens = int(cache_layout.get("related_tokens", 0))
                if related_tokens <= 0 or query.shape[1] != related_tokens:
                    raise ValueError(
                        f"invalid related AR context layout: {cache_layout}"
                    )
                # Retrieved content supplies detached exact K/V in every layer.
                # This path does not read or update recurrent TTT state.
                kv_cache["related_k"] = key.detach().clone()
                kv_cache["related_v"] = value.detach().clone()
                return flash_attention(
                    q=query, k=key, v=value, window_size=(-1, -1)
                )

            if ref_tokens <= 0 or query.shape[1] != ref_tokens:
                raise ValueError(f"invalid ref-only AR context layout: {cache_layout}")
            hidden_states = flash_attention(
                q=query, k=key, v=value, window_size=(-1, -1)
            )
            kv_cache["ref_k"][:, :ref_tokens] = key
            kv_cache["ref_v"][:, :ref_tokens] = value
            return hidden_states

        if phase != "predict" or target_tokens <= 0 or query.shape[1] != target_tokens:
            raise ValueError(f"invalid AR prediction layout: {cache_layout}")
        history_start = max(0, kv_size - target_tokens)
        ref_start = history_start if kv_size > 0 else 0
        exact_keys, exact_values = [], []
        if cache_layout.get("has_reference", True):
            exact_keys.append(kv_cache["ref_k"][:, ref_start:ref_start + target_tokens])
            exact_values.append(kv_cache["ref_v"][:, ref_start:ref_start + target_tokens])
        if self.attention_mode == "softmax" and kv_size > 0:
            exact_keys.insert(0, kv_cache["target_k"][:, history_start:kv_size])
            exact_values.insert(0, kv_cache["target_v"][:, history_start:kv_size])
        if "related_k" in kv_cache:
            exact_keys.append(kv_cache["related_k"])
            exact_values.append(kv_cache["related_v"])
        exact_keys.append(key)
        exact_values.append(value)
        exact_output = flash_attention(
            q=query,
            k=torch.cat(exact_keys, dim=1),
            v=torch.cat(exact_values, dim=1),
            window_size=(-1, -1),
        )
        if self.attention_mode == "softmax":
            return exact_output
        history = self._ttt_update_then_read(
            kv_cache,
            q_ttt,
            k_ttt,
            value,
            value.dtype,
            gate_input,
            track_grad=torch.is_grad_enabled(),
        )
        self._record_ttt_output_norms(exact_output, history)
        return exact_output + self.ttt_history_ratio * history

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[torch.Tensor] = None,
        kv_size: int = 0,
        chunk_attention_layout: Optional[dict] = None,
        cache_write: bool = True,
        cache_target_tokens: Optional[int] = None,
        chunk_cache_mode: bool = False,
        chunk_cache_layout: Optional[dict] = None,
        **kwargs,
    ) -> torch.Tensor:
        input_hidden_states = hidden_states
        query, key, value = _get_qkv_projections(self, hidden_states, None)
        query = self.norm_q(query)
        key = self.norm_k(key)

        query = query.unflatten(2, (self.heads, -1))
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))

        q_ttt, k_ttt = (
            self._ttt_qk(query, key, value, rotary_emb)
            if self.enable_ttt_history
            else (None, None)
        )

        softmax_rope = rotary_emb["softmax"] if isinstance(rotary_emb, dict) else rotary_emb
        raw_key = key
        query = apply_rotary_emb(query, *softmax_rope)
        key = apply_rotary_emb(key, *softmax_rope)
        if kwargs.get("scope_rt_embedding") is not None and (
            not chunk_cache_mode or chunk_cache_layout["phase"] == "predict"
        ):
            query, key = inject_scope_rt(
                query, key, self.scope_rt_encoder, kwargs["scope_rt_embedding"],
                kwargs["scope_target_tokens"], kwargs.get("scope_start_token", 0),
            )

        # Full-sequence chunk teacher training uses functional state and no mutable cache.
        if chunk_cache_mode:
            if kv_cache is None or cache_target_tokens is None:
                raise ValueError("chunk_cache_mode requires kv_cache and cache_target_tokens")
            hidden_states = self._chunk_cache_attention(
                query, key, value,
                kv_cache, kv_size, cache_target_tokens, cache_write,
                cache_layout=chunk_cache_layout,
                gate_input=input_hidden_states,
                q_ttt=q_ttt,
                k_ttt=k_ttt,
            )
        elif chunk_attention_layout is not None:
            hidden_states = self._chunk_training_attention(
                query, key, value, chunk_attention_layout,
                gate_input=input_hidden_states,
                q_ttt=q_ttt,
                k_ttt=k_ttt,
            )
        else:
            if kv_size <= 0:
                hidden_states = flash_attention(q=query, k=key, v=value, window_size=(-1, -1))
            else:
                assert kv_cache is not None and "k" in kv_cache and "v" in kv_cache
                hidden_states = flash_attention(
                    q=query,
                    k=torch.cat([kv_cache["k"][:, :kv_size], key], dim=1),
                    v=torch.cat([kv_cache["v"][:, :kv_size], value], dim=1),
                    window_size=(-1, -1),
                )
            if kv_cache is not None and cache_write:
                end = kv_size + key.shape[1]
                if end > kv_cache["k"].shape[1]:
                    raise ValueError(f"KV cache capacity {kv_cache['k'].shape[1]} is smaller than required {end}")
                kv_cache["k"][:, kv_size:end] = key
                kv_cache["v"][:, kv_size:end] = value
            if self.attention_mode == "ttt_linear":
                ttt_output = self._ttt_update_then_read(
                    kv_cache, q_ttt, k_ttt, value, hidden_states.dtype,
                    input_hidden_states, track_grad=torch.is_grad_enabled(),
                )
                hidden_states = hidden_states + self.ttt_history_ratio * ttt_output
                if kv_cache is not None and cache_write:
                    self._ttt_update_cache(
                        kv_cache, k_ttt, value, input_hidden_states, track_grad=False
                    )
        
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states

class WanCrossAttention(WanSelfAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        if hasattr(self, '_inference_text_kv'):
            query = self.norm_q(self.to_q(hidden_states))
            key, value = self._inference_text_kv
        else:
            query, key, value = _get_qkv_projections(self, hidden_states, encoder_hidden_states)
            query = self.norm_q(query)
            key = self.norm_k(key)

        query = query.unflatten(2, (self.heads, -1))
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))

        hidden_states = flash_attention(
            q=query,
            k=key,
            v=value, 
            window_size=(-1, -1)) 
        
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states


class WanCrossAttentionCondition(WanSelfAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        camera_hidden_states: torch.Tensor,
        rotary_emb: Tuple[torch.Tensor, torch.Tensor],
        camera_rotary_emb: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        query = self.to_q(hidden_states)
        key = self.to_k(camera_hidden_states)
        value = self.to_v(camera_hidden_states)

        query = self.norm_q(query).unflatten(2, (self.heads, -1))
        key = self.norm_k(key).unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))

        query = apply_rotary_emb(query, *rotary_emb)
        key = apply_rotary_emb(key, *camera_rotary_emb)

        hidden_states = flash_attention(
            q=query,
            k=key,
            v=value,
            window_size=(-1, -1),
        )

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states
 
class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(-1, 2 * seq_len, embed_dim)
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states

class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: Optional[int] = None,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__()
        self.freq_dim = time_freq_dim
        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        timestep_seq_len: Optional[int] = None,
    ):
        with torch.amp.autocast('cuda', dtype=torch.float32):
            timestep1 = sinusoidal_embedding_1d(self.freq_dim,timestep).float() 
            temb = self.time_embedder(timestep1)
            timestep_proj = self.time_proj(self.act_fn(temb))
        assert temb.dtype == torch.float32 and timestep_proj.dtype == torch.float32

        # context
        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image

class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
        ttt_norm_eps: float = 1e-8,
        ttt_history_ratio: float = 1.0,
        ttt_output_gate_init: float = 0.1,
        ttt_output_gate_floor: float = 0.05,
        ttt_base_lr: float = 1.0,
        ttt_mini_batch_size: int = 16,
        ttt_scan_checkpoint_group_size: int = 4,
        attention_mode: str = "softmax",
        ttt_update_granularity: str = "token",
        ttt_backward_enabled: bool = False,
        ttt_k_conv_enabled: bool = False,
        ttt_backward_gate_init: float = 0.0,
        temporal_ffn_enabled: bool = False,
        ttt_query_conditioning: bool = False,
        ttt_query_gate_init: float = 0.1,
        ttt_camera_mode: str = "q",
        ttt_reconstruction_key: str = "pre_camera",
        softmax_history_camera: bool = False,
        ttt_fusion_mode: str = "query",
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        if attention_mode == "ttt_mlp":
            from .ttt_mlp_attention import WanMLPSelfAttention
            attention_class = WanMLPSelfAttention
            augmentation_kwargs = {
                "ttt_update_granularity": ttt_update_granularity,
                "ttt_backward_enabled": ttt_backward_enabled,
                "ttt_k_conv_enabled": ttt_k_conv_enabled,
                "ttt_backward_gate_init": ttt_backward_gate_init,
                "ttt_query_conditioning": ttt_query_conditioning,
                "ttt_query_gate_init": ttt_query_gate_init,
                "ttt_camera_mode": ttt_camera_mode,
                "ttt_reconstruction_key": ttt_reconstruction_key,
                "softmax_history_camera": softmax_history_camera,
                "ttt_fusion_mode": ttt_fusion_mode,
            }
        else:
            attention_class = WanSelfAttention
            augmentation_kwargs = {}
        self.attn1 = attention_class(
            **augmentation_kwargs,
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            ttt_norm_eps=ttt_norm_eps,
            ttt_history_ratio=ttt_history_ratio,
            ttt_output_gate_init=ttt_output_gate_init,
            ttt_output_gate_floor=ttt_output_gate_floor,
            ttt_base_lr=ttt_base_lr,
            ttt_mini_batch_size=ttt_mini_batch_size,
            ttt_scan_checkpoint_group_size=ttt_scan_checkpoint_group_size,
            attention_mode=attention_mode,
        )

        # 2. Cross-attention
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.attn2 = WanCrossAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps
        )
        # Only Softmax Q/K use ScopeRT. Independent TTT projections stay intact.
        with torch.random.fork_rng(devices=[]):
            self.attn1.scope_rt_encoder = RTCoordinatePE(dim, hidden_dim=64, scale=1.0)

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.temporal_ffn_enabled = bool(temporal_ffn_enabled)
        if self.temporal_ffn_enabled:
            from .sana_augmentation import ChunkTemporalFFN

            with torch.random.fork_rng(devices=[]):
                self.temporal_ffn = ChunkTemporalFFN(dim)
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb,
                kv_cache=None, *args, functional_context=False, **kwargs):
        if functional_context:
            from .context_checkpoint import checkpoint_context_block
            # Recompute inside this FSDP unit. Replaying the FSDP wrapper itself
            # would run its forward state machine during backward a second time.
            return checkpoint_context_block(
                self._forward_impl, hidden_states, encoder_hidden_states, temb,
                rotary_emb, kv_cache, *args, **kwargs)
        return self._forward_impl(hidden_states, encoder_hidden_states, temb,
                                  rotary_emb, kv_cache, *args, **kwargs)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        kv_cache: Optional[torch.Tensor] = None,
        kv_size: int = 0,
        cam_emb: Optional[torch.Tensor] = None,
        freqs_cam: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_token_length: Optional[int] = None,
        camera_target_start_token: int = 0,
        chunk_attention_layout: Optional[dict] = None,
        cache_write: bool = True,
        cache_target_tokens: Optional[int] = None,
        chunk_cache_mode: bool = False,
        chunk_cache_layout: Optional[dict] = None,
    ) -> torch.Tensor:
        assert temb.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            if temb.ndim == 4:
                # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table.unsqueeze(0) + temb.float()
                ).chunk(6, dim=2)
                # batch_size, seq_len, 1, inner_dim
                shift_msa = shift_msa.squeeze(2)
                scale_msa = scale_msa.squeeze(2)
                gate_msa = gate_msa.squeeze(2)
                c_shift_msa = c_shift_msa.squeeze(2)
                c_scale_msa = c_scale_msa.squeeze(2)
                c_gate_msa = c_gate_msa.squeeze(2)
            else:
                # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table + temb
                ).chunk(6, dim=1)
        assert shift_msa.dtype == torch.float32

        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states).float() * (1 + scale_msa) + shift_msa)
        attn_output = self.attn1(
            norm_hidden_states,
            None,
            None,
            rotary_emb,
            kv_cache,
            kv_size,
            chunk_attention_layout=chunk_attention_layout,
            cache_write=cache_write,
            cache_target_tokens=cache_target_tokens,
            chunk_cache_mode=chunk_cache_mode,
            chunk_cache_layout=chunk_cache_layout,
            scope_rt_embedding=cam_emb,
            scope_target_tokens=(target_token_length - camera_target_start_token
                                 if target_token_length is not None else 0),
            scope_start_token=camera_target_start_token,
        )
        if cache_write and getattr(self, '_context_cache_only_last', False) and not torch.is_grad_enabled():
            assert not self.temporal_ffn_enabled
            return hidden_states
        with torch.amp.autocast('cuda', dtype=torch.float32):
            hidden_states = (hidden_states.float() + attn_output * gate_msa) 

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
        if target_token_length is not None:
            target_states = norm_hidden_states[:, :target_token_length]
            text_attn = self.attn2(target_states, encoder_hidden_states, None, None)
            updated_target = hidden_states[:, :target_token_length] + text_attn
            hidden_states = torch.cat(
                [updated_target, hidden_states[:, target_token_length:]], dim=1
            )
        else:
            attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)
            hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            hidden_states
        )
        ff_output = self.ffn(norm_hidden_states)
        if self.temporal_ffn_enabled and chunk_cache_layout is not None:
            phase = chunk_cache_layout["phase"]
            if phase in {"context", "context_target"}:
                target_tokens = int(chunk_cache_layout["target_tokens"])
                spatial = int(chunk_cache_layout["spatial_tokens"])
                if (
                    not cache_write
                    or kv_cache is None
                    or target_tokens < spatial
                ):
                    raise ValueError(
                        "Temporal FFN history requires a committed target frame"
                    )
                kv_cache["temporal_ffn_last"] = (
                    ff_output[
                        :, target_tokens - spatial : target_tokens
                    ]
                    .detach()
                    .clone()
                )
                kv_cache["temporal_ffn_last_spatial_tokens"] = spatial
            elif phase == "context_ref":
                kv_cache.pop("temporal_ffn_last", None)
                kv_cache.pop("temporal_ffn_last_spatial_tokens", None)
        if (
            self.temporal_ffn_enabled
            and chunk_cache_layout is not None
            and chunk_cache_layout["phase"] == "predict"
        ):
            if ff_output.shape[1] != int(chunk_cache_layout["target_tokens"]):
                raise ValueError(
                    "Temporal FFN expects exactly one prediction chunk"
                )
            spatial = int(chunk_cache_layout["spatial_tokens"])
            last_ff = kv_cache.get("temporal_ffn_last")
            if (
                last_ff is not None
                and kv_cache["temporal_ffn_last_spatial_tokens"] != spatial
            ):
                raise ValueError(
                    "last/current spatial grids must match for temporal FFN"
                )
            ff_output = self.temporal_ffn(
                ff_output, spatial, last_ff=last_ff
            )

        with torch.amp.autocast('cuda', dtype=torch.float32):
            hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)
 
        return hidden_states
