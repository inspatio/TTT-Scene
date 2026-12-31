# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import attention
from .gated_delta_rule_ops import chunk_gated_delta_rule
from .model import WanRMSNorm, rope_apply_given_freqs


def _apply_rope_bldh(x, freqs):
    # x: [B, L, H, D]
    return rope_apply_given_freqs(x, freqs)


def _init_sigmoid_logit(value, eps=1e-3):
    value = float(value)
    value = min(max(value, eps), 1.0 - eps)
    return torch.logit(torch.tensor(value, dtype=torch.float32))


def _inverse_silu(value):
    value = float(value)
    if value <= 0.0:
        raise ValueError("linear_history_output_gate_init must be positive")
    lower, upper = -20.0, max(20.0, value + 20.0)
    for _ in range(64):
        middle = (lower + upper) * 0.5
        if middle / (1.0 + math.exp(-middle)) < value:
            lower = middle
        else:
            upper = middle
    return (lower + upper) * 0.5


def _gelu_bwd(x):
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    return 0.5 * x * (
        (1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)
    ) + 0.5 * (1 + tanh_out)


def _ttt_ln_fwd(x, weight, bias, eps=1e-8):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return weight * (x - mean) / torch.sqrt(var + eps) + bias


def _ttt_ln_l2_grad(x, target, weight, bias, eps=1e-8):
    dim = x.shape[-1]
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    x_hat = (x - mean) / std
    grad_output = weight * x_hat + bias - target
    grad_x_hat = grad_output * weight
    return (
        dim * grad_x_hat
        - grad_x_hat.sum(dim=-1, keepdim=True)
        - x_hat * (grad_x_hat * x_hat).sum(dim=-1, keepdim=True)
    ) / (dim * std)


def linear_attention_with_rope(q, k, v, freqs, eps=1e-8):
    """
    q, k, v: [B, L, H, D]
    freqs:   [L, 1, D/2] compatible with rope_apply_given_freqs
    """
    dtype = v.dtype

    q = torch.relu(q)
    k = torch.relu(k)

    q_rot = _apply_rope_bldh(q, freqs).type_as(v)
    k_rot = _apply_rope_bldh(k, freqs).type_as(v)

    # 强制转化为 FP32 保证数值稳定，防止 NaN 梯度爆炸
    q_fp32 = q.permute(0, 2, 3, 1).float()
    k_fp32 = k.permute(0, 2, 3, 1).float()
    v_fp32 = v.permute(0, 2, 3, 1).float()
    q_rot_fp32 = q_rot.permute(0, 2, 3, 1).float()
    k_rot_fp32 = k_rot.permute(0, 2, 3, 1).float()

    z = 1.0 / (k_fp32.sum(dim=-1, keepdim=True).transpose(-2, -1) @ q_fp32 + eps)  # [B, H, 1, L]
    kv = torch.matmul(v_fp32, k_rot_fp32.transpose(-1, -2))  # [B, H, D, D]
    out = torch.matmul(kv, q_rot_fp32)  # [B, H, D, L]
    
    # 算完后再转回原有精度
    out = (out * z).permute(0, 3, 1, 2).contiguous().to(dtype)

    return out


class WanLinearSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        linear_eps=1e-8,
        linear_history_ratio=0.0,
        linear_history_decay_init=0.999,
        linear_history_gate_init=0.999,
    ):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps
        self.linear_eps = linear_eps
        self.linear_history_ratio = float(linear_history_ratio)
        self.linear_history_decay_init = float(linear_history_decay_init)
        self.linear_history_gate_init = float(linear_history_gate_init)

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, freqs):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)

        x = linear_attention_with_rope(q, k, v, freqs, eps=self.linear_eps)
        x = x.flatten(2)
        x = self.o(x)
        return x


class CausalWanLinearSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        qk_norm=True,
        eps=1e-6,
        linear_eps=1e-8,
        linear_history_ratio=0.0,
        linear_history_decay_init=0.999,
        linear_history_gate_init=0.999,
        linear_history_lag_chunks=0,
        project_linear_history=True,
        linear_history_output_gate_init=0.1,
        linear_memory_impl="deltanet",
    ):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qk_norm = qk_norm
        self.eps = eps
        self.linear_eps = linear_eps
        self.linear_history_ratio = float(linear_history_ratio)
        self.linear_history_gate_init = float(linear_history_gate_init)
        self.linear_history_lag_chunks = int(linear_history_lag_chunks)
        if self.linear_history_lag_chunks not in (0, 1):
            raise ValueError("linear_history_lag_chunks currently supports only 0 or 1")
        self.project_linear_history = bool(project_linear_history)
        self.linear_history_output_gate_init = float(linear_history_output_gate_init)
        if self.linear_history_output_gate_init <= 0.0:
            raise ValueError("linear_history_output_gate_init must be positive")
        if linear_memory_impl not in {"deltanet", "ttt"}:
            raise ValueError(f"Unsupported linear_memory_impl={linear_memory_impl!r}")
        self.linear_memory_impl = linear_memory_impl
        self.exact_history_policy = "reference_only"

        # The hybrid checkpoint stores these scalars as one-element tensors.
        # Keep the legacy scalar layout for the old projector variant so old
        # DMD checkpoints remain loadable without a shape conversion.
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        if self.linear_memory_impl == "ttt":
            hidden_dim = 4 * self.head_dim
            self.ttt_W1 = nn.Parameter(torch.empty(num_heads, self.head_dim, hidden_dim))
            self.ttt_b1 = nn.Parameter(torch.zeros(num_heads, 1, hidden_dim))
            self.ttt_W2 = nn.Parameter(torch.empty(num_heads, hidden_dim, self.head_dim))
            self.ttt_b2 = nn.Parameter(torch.zeros(num_heads, 1, self.head_dim))
            self.ttt_norm_weight = nn.Parameter(torch.ones(num_heads, self.head_dim))
            self.ttt_norm_bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))
            self.ttt_lr_logit = nn.Parameter(torch.zeros(num_heads, 1, 1))
            self.ttt_base_lr = 0.1
            self.init_ttt_state_()
        else:
            parameter_shape = (1,) if not self.project_linear_history else ()
            self.linear_history_decay_logit = nn.Parameter(
                _init_sigmoid_logit(linear_history_decay_init).reshape(parameter_shape)
            )
            self.linear_history_gate_logit = nn.Parameter(
                _init_sigmoid_logit(linear_history_gate_init).reshape(parameter_shape),
                requires_grad=False,
            )
            self.b = nn.Linear(dim, num_heads)
            self.init_beta_projection_()

        if self.project_linear_history and self.linear_memory_impl != "ttt":
            self.projector = nn.Linear(dim, dim)
            self.init_linear_projector_()

        # The hybrid ViGen checkpoint uses a per-head gate on the recurrent
        # history contribution.  Zero weights make the configured bias the
        # exact initial gate value while keeping the gate trainable.
        self.linear_history_output_gate = nn.Linear(dim, num_heads)
        with torch.no_grad():
            nn.init.zeros_(self.linear_history_output_gate.weight)
            self.linear_history_output_gate.bias.fill_(
                self._linear_history_output_gate_bias_init()
            )

        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def init_linear_projector_(self):
        if not hasattr(self, "projector"):
            return
        with torch.no_grad():
            nn.init.zeros_(self.projector.weight)
            nn.init.zeros_(self.projector.bias)

    def init_beta_projection_(self):
        if not hasattr(self, "b"):
            return
        with torch.no_grad():
            nn.init.zeros_(self.b.weight)
            self.b.bias.fill_(_init_sigmoid_logit(self.linear_history_gate_init))

    def init_linear_history_gates_(self, decay_init=None, gate_init=None):
        with torch.no_grad():
            if decay_init is not None:
                self.linear_history_decay_logit.copy_(_init_sigmoid_logit(decay_init))
            if gate_init is not None:
                self.linear_history_gate_logit.copy_(_init_sigmoid_logit(gate_init))
                self.b.bias.fill_(_init_sigmoid_logit(gate_init))

    def init_linear_history_output_gate_(self):
        with torch.no_grad():
            nn.init.zeros_(self.linear_history_output_gate.weight)
            self.linear_history_output_gate.bias.fill_(
                self._linear_history_output_gate_bias_init()
            )

    def _linear_history_output_gate_bias_init(self):
        if self.linear_memory_impl == "ttt":
            return _inverse_silu(self.linear_history_output_gate_init)
        return _init_sigmoid_logit(self.linear_history_output_gate_init)

    def init_ttt_state_(self):
        with torch.no_grad():
            nn.init.normal_(self.ttt_W1, mean=0.0, std=0.02)
            nn.init.zeros_(self.ttt_b1)
            nn.init.normal_(self.ttt_W2, mean=0.0, std=0.02)
            nn.init.zeros_(self.ttt_b2)
            nn.init.ones_(self.ttt_norm_weight)
            nn.init.zeros_(self.ttt_norm_bias)
            nn.init.zeros_(self.ttt_lr_logit)

    def reset_ttt_cache_(self, linear_kv_cache, batch_size, device):
        for name in ("W1", "b1", "W2", "b2"):
            parameter = getattr(self, f"ttt_{name}")
            linear_kv_cache[f"ttt_{name}"] = (
                parameter.detach().float().unsqueeze(0)
                .expand(batch_size, -1, -1, -1).clone().to(device)
            )
        linear_kv_cache["_ttt_initialized"] = True

    def _ensure_ttt_cache(self, linear_kv_cache, batch_size, device):
        if linear_kv_cache is None:
            return
        if not linear_kv_cache.get("_ttt_initialized", False):
            self.reset_ttt_cache_(linear_kv_cache, batch_size, device)

    @staticmethod
    def _has_ttt_history(linear_kv_cache):
        return linear_kv_cache is not None and linear_kv_cache.get("_ttt_initialized", False)

    def _cache_with_init_grad(self, cached, parameter):
        if cached.requires_grad or cached.grad_fn is not None:
            return cached.float()
        initial = parameter.float().unsqueeze(0)
        return cached.float() + (initial - initial.detach())

    def _ttt_qk(self, query, key, value, freqs):
        query = F.normalize(query.float(), p=2, dim=-1, eps=self.linear_eps).type_as(value)
        key = F.normalize(key.float(), p=2, dim=-1, eps=self.linear_eps).type_as(value)
        return _apply_rope_bldh(query, freqs).type_as(value), _apply_rope_bldh(key, freqs).type_as(value)

    def _ttt_update_cache_impl(self, linear_kv_cache, key, value):
        batch, length = key.shape[:2]
        self._ensure_ttt_cache(linear_kv_cache, batch, key.device)
        key = key.permute(0, 2, 1, 3).float()
        value = value.permute(0, 2, 1, 3).float()
        target = value - key
        W1 = self._cache_with_init_grad(linear_kv_cache["ttt_W1"], self.ttt_W1)
        b1 = self._cache_with_init_grad(linear_kv_cache["ttt_b1"], self.ttt_b1)
        W2 = self._cache_with_init_grad(linear_kv_cache["ttt_W2"], self.ttt_W2)
        b2 = self._cache_with_init_grad(linear_kv_cache["ttt_b2"], self.ttt_b2)
        norm_weight = self.ttt_norm_weight.float().view(1, self.num_heads, 1, -1)
        norm_bias = self.ttt_norm_bias.float().view(1, self.num_heads, 1, -1)
        z1 = key @ W1 + b1
        hidden = F.gelu(z1, approximate="tanh")
        z2 = hidden @ W2 + b2
        grad_z2 = _ttt_ln_l2_grad(z2, target, norm_weight, norm_bias)
        grad_z1 = (grad_z2 @ W2.transpose(-2, -1)) * _gelu_bwd(z1)
        scale = torch.sigmoid(self.ttt_lr_logit.float()).view(1, self.num_heads, 1, 1)
        eta = self.ttt_base_lr * scale / (self.head_dim * max(length, 1))
        W1_next = W1 - eta * (key.transpose(-1, -2) @ grad_z1)
        b1_next = b1 - eta * grad_z1.sum(dim=-2, keepdim=True)
        W2_next = W2 - eta * (hidden.transpose(-1, -2) @ grad_z2)
        b2_next = b2 - eta * grad_z2.sum(dim=-2, keepdim=True)
        detach = not torch.is_grad_enabled()
        linear_kv_cache["ttt_W1"] = W1_next.detach() if detach else W1_next
        linear_kv_cache["ttt_b1"] = b1_next.detach() if detach else b1_next
        linear_kv_cache["ttt_W2"] = W2_next.detach() if detach else W2_next
        linear_kv_cache["ttt_b2"] = b2_next.detach() if detach else b2_next

    def _ttt_update_cache(self, linear_kv_cache, key, value):
        if torch.is_grad_enabled():
            self._ttt_update_cache_impl(linear_kv_cache, key, value)
        else:
            with torch.no_grad():
                self._ttt_update_cache_impl(linear_kv_cache, key, value)

    def _ttt_read_cache(self, linear_kv_cache, query, dtype):
        self._ensure_ttt_cache(linear_kv_cache, query.shape[0], query.device)
        query = query.permute(0, 2, 1, 3).float()
        W1 = self._cache_with_init_grad(linear_kv_cache["ttt_W1"], self.ttt_W1)
        b1 = self._cache_with_init_grad(linear_kv_cache["ttt_b1"], self.ttt_b1)
        W2 = self._cache_with_init_grad(linear_kv_cache["ttt_W2"], self.ttt_W2)
        b2 = self._cache_with_init_grad(linear_kv_cache["ttt_b2"], self.ttt_b2)
        norm_weight = self.ttt_norm_weight.float().view(1, self.num_heads, 1, -1)
        norm_bias = self.ttt_norm_bias.float().view(1, self.num_heads, 1, -1)
        z1 = query @ W1 + b1
        z2 = F.gelu(z1, approximate="tanh") @ W2 + b2
        return (query + _ttt_ln_fwd(z2, norm_weight, norm_bias)).permute(0, 2, 1, 3).contiguous().to(dtype)

    def _ttt_update_then_read(self, linear_kv_cache, query, key, value, dtype):
        temp_cache = {
            "ttt_W1": linear_kv_cache["ttt_W1"],
            "ttt_b1": linear_kv_cache["ttt_b1"],
            "ttt_W2": linear_kv_cache["ttt_W2"],
            "ttt_b2": linear_kv_cache["ttt_b2"],
            "_ttt_initialized": True,
        } if self._has_ttt_history(linear_kv_cache) else {}
        self._ttt_update_cache(temp_cache, key, value)
        return self._ttt_read_cache(temp_cache, query, dtype)

    def _apply_linear_history_output_gate(self, linear_output, gate_input):
        if gate_input is None:
            return linear_output
        raw_gate = self.linear_history_output_gate(gate_input).float()
        gate = F.silu(raw_gate) if self.linear_memory_impl == "ttt" else torch.sigmoid(raw_gate)
        return linear_output * gate.unsqueeze(-1).to(linear_output.dtype)

    def _update_delta_history_state(self, state, k, v, beta):
        # state: [B, H, D_k, D_v], k/v: [B, L, H, D], beta: [B, L, H]
        if k.dtype == torch.float32 or v.dtype == torch.float32:
            raise RuntimeError(
                "DeltaNet chunk_gated_delta_rule does not support float32 inputs. "
                "Enable mixed_precision or disable linear self attention/history."
            )
        q = k.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        beta = beta.transpose(1, 2).contiguous()
        # Keep the decay computation in FP32.  In BF16, sigmoid(6.9) rounds
        # to 1.0, so log(decay) becomes zero and history never decays.
        decay = torch.log(torch.sigmoid(self.linear_history_decay_logit.float())).to(k.dtype)
        g = decay.expand(k.shape[0], k.shape[1], k.shape[2]).contiguous()
        _, final_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=state,
            output_final_state=True,
        )
        return final_state

    def _update_delta_history_z_state(self, state, key_mass, beta):
        _, final_state = self._run_positive_mass(
            key_mass.transpose(1, 2).contiguous(),
            beta.transpose(1, 2).contiguous(),
            initial_state=state,
            output_final_state=True,
        )
        return final_state

    def _run_positive_mass(
        self,
        query_mass,
        beta,
        initial_state=None,
        key_mass=None,
        output_final_state=False,
    ):
        """Positive EMA used as the denominator of normalized history reads."""
        if key_mass is None:
            key_mass = query_mass
        if query_mass.ndim != 4 or key_mass.shape != query_mass.shape:
            raise ValueError("positive mass inputs must both have shape [B,H,T,K]")

        decay = torch.sigmoid(self.linear_history_decay_logit.float()).clamp(
            0.95, 1.0 - 1e-6
        )
        batch, heads, length, features = key_mass.shape
        previous = (
            torch.zeros(
                batch,
                heads,
                features,
                device=key_mass.device,
                dtype=torch.float32,
            )
            if initial_state is None
            else initial_state.float().squeeze(-1)
        )
        outputs = []
        block_size = 256
        for start in range(0, length, block_size):
            end = min(start + block_size, length)
            local_length = end - start
            powers = decay ** torch.arange(
                local_length, device=key_mass.device, dtype=torch.float32
            )
            weighted_keys = (
                key_mass[:, :, start:end].float()
                * beta[:, :, start:end].float().unsqueeze(-1)
            )
            local = torch.cumsum(
                weighted_keys / powers.view(1, 1, local_length, 1), dim=2
            )
            local = local * powers.view(1, 1, local_length, 1)
            local = local + previous.unsqueeze(2) * (
                decay
                ** torch.arange(
                    1,
                    local_length + 1,
                    device=key_mass.device,
                    dtype=torch.float32,
                )
            ).view(1, 1, local_length, 1)
            outputs.append(
                torch.einsum(
                    "bhtk,bhtk->bht",
                    query_mass[:, :, start:end].float(),
                    local,
                ).unsqueeze(-1)
            )
            previous = local[:, :, -1]

        output = (
            torch.cat(outputs, dim=2).to(query_mass.dtype)
            if outputs
            else query_mass[:, :, :0, :1]
        )
        state_dtype = initial_state.dtype if initial_state is not None else torch.float32
        final_state = (
            previous.to(state_dtype).unsqueeze(-1) if output_final_state else None
        )
        return output, final_state

    def _normalized_history_read(self, query, query_mass, state, z_state):
        numerator = torch.einsum(
            "blhk,bhkv->blhv", query.float(), state.float()
        )
        denominator = torch.einsum(
            "blhk,bhkz->blhz", query_mass.float(), z_state.float()
        ).clamp_min(self.linear_eps)
        return (numerator / denominator).to(query.dtype)

    def _write_delta_history_cache(self, linear_kv_cache, k, k_mass, v, beta):
        """Commit one generated chunk while honoring the configured history lag.

        For lag=1 the readable state deliberately excludes the newest chunk.
        ``pending_state`` is the state *including* that newest chunk; it is
        promoted on the next commit.  Storing one state instead of raw K/V
        avoids hundreds of MiB of pending-token cache at 480x832 resolution.
        """
        state = linear_kv_cache["hist_state"]
        z_state = linear_kv_cache.get("hist_z_state")
        if self.linear_history_lag_chunks == 0:
            linear_kv_cache["hist_state"] = self._update_delta_history_state(
                state, k, v, beta
            )
            if z_state is not None:
                linear_kv_cache["hist_z_state"] = self._update_delta_history_z_state(
                    z_state, k_mass, beta
                )
            return

        pending_state = linear_kv_cache.get("pending_state")
        if pending_state is not None:
            state = pending_state
            linear_kv_cache["hist_state"] = state
        pending_z_state = linear_kv_cache.get("pending_z_state")
        if z_state is not None and pending_z_state is not None:
            z_state = pending_z_state
            linear_kv_cache["hist_z_state"] = z_state
        next_pending_state = self._update_delta_history_state(state, k, v, beta)
        next_pending_z_state = (
            self._update_delta_history_z_state(z_state, k_mass, beta)
            if z_state is not None
            else None
        )
        # Cached rollout history must not retain graphs across AR blocks.  This
        # matches the source hybrid implementation, which detaches pending K/V.
        linear_kv_cache["pending_state"] = next_pending_state.detach()
        if next_pending_z_state is not None:
            linear_kv_cache["pending_z_state"] = next_pending_z_state.detach()

    def forward(
        self,
        x,
        seq_lens,
        freqs,
        exact_kv_cache=None,
        linear_kv_cache=None,
        kv_size=(0, 0),
        linear_freqs=None,
        ar_cache_mode=False,
        ar_cache_tokens=0,
        ar_cache_phase=None,
        ar_cache_write=True,
    ):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        if linear_freqs is None:
            linear_freqs = freqs

        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        # TTT has no DeltaNet beta projection. Its state is updated by the
        # learned inner-loop objective instead.
        beta = (
            torch.sigmoid(self.b(x).float())
            if self.linear_memory_impl != "ttt"
            else None
        )

        q_rot = _apply_rope_bldh(q, freqs).type_as(v)
        k_rot = _apply_rope_bldh(k, freqs).type_as(v)

        q_relu = torch.relu(q)
        k_relu = torch.relu(k)
        # The normalization mass must stay positive, so it intentionally does
        # not use RoPE. This matches the ViGen checkpoint's S_z recurrence.
        q_mass = torch.nn.functional.normalize(
            q_relu.float(), p=2, dim=-1, eps=self.linear_eps
        ).type_as(v)
        k_mass = torch.nn.functional.normalize(
            k_relu.float(), p=2, dim=-1, eps=self.linear_eps
        ).type_as(v)
        q_rot_linear = _apply_rope_bldh(q_relu, linear_freqs).type_as(v)
        k_rot_linear = _apply_rope_bldh(k_relu, linear_freqs).type_as(v)
        q_rot_delta = torch.nn.functional.normalize(q_rot_linear.float(), p=2, dim=-1, eps=self.linear_eps).type_as(v)
        k_rot_delta = torch.nn.functional.normalize(k_rot_linear.float(), p=2, dim=-1, eps=self.linear_eps).type_as(v)
        q_ttt, k_ttt = self._ttt_qk(q, k, v, linear_freqs)

        if ar_cache_mode:
            if exact_kv_cache is None:
                raise ValueError("ar_cache_mode requires an exact_kv_cache")
            phase = str(ar_cache_phase)
            tokens = s if phase != "context" else s // 2
            if phase == "context_ref":
                if not ar_cache_write or tokens != s:
                    raise ValueError("context_ref must be a writable ref-only pass")
                out = attention(q_rot, k_rot, v)
                exact_kv_cache["ref_k"][:, :tokens].copy_(k_rot)
                exact_kv_cache["ref_v"][:, :tokens].copy_(v)
            elif phase == "context":
                if not ar_cache_write or s % 2:
                    raise ValueError("context must be a writable [target, ref] pass")
                target_k, ref_k = k_rot[:, :tokens], k_rot[:, tokens:]
                target_v, ref_v = v[:, :tokens], v[:, tokens:]
                out = attention(q_rot, torch.cat([ref_k, target_k], 1), torch.cat([ref_v, target_v], 1))
                end = int(ar_cache_tokens) + tokens
                exact_kv_cache["target_k"][:, ar_cache_tokens:end].copy_(target_k)
                exact_kv_cache["target_v"][:, ar_cache_tokens:end].copy_(target_v)
                exact_kv_cache["ref_k"][:, ar_cache_tokens:end].copy_(ref_k)
                exact_kv_cache["ref_v"][:, ar_cache_tokens:end].copy_(ref_v)
                if linear_kv_cache is not None:
                    if self.linear_memory_impl == "ttt":
                        # Persist only clean/last prediction tokens. The
                        # reference half is not part of recurrent history.
                        self._ttt_update_cache(
                            linear_kv_cache,
                            k_ttt[:, :tokens],
                            target_v,
                        )
                    else:
                        self._write_delta_history_cache(
                            linear_kv_cache,
                            k_rot_delta[:, :tokens],
                            k_mass[:, :tokens],
                            target_v,
                            beta[:, :tokens],
                        )
            elif phase == "predict":
                if ar_cache_write:
                    raise ValueError("predict must not mutate the AR cache")
                history_start = max(0, int(ar_cache_tokens) - tokens)
                ref_start = history_start if ar_cache_tokens > 0 else 0
                keys = [exact_kv_cache["ref_k"][:, ref_start:ref_start + tokens]]
                values = [exact_kv_cache["ref_v"][:, ref_start:ref_start + tokens]]
                # Hybrid linear/DeltaNet prediction must not bypass the
                # recurrent history by rereading clean target KV. Historical
                # clean targets are supplied only by the persistent GDN/TTT
                # state below; exact Softmax sees the causal reference prefix
                # and the current noisy suffix.
                keys.append(k_rot)
                values.append(v)
                out = attention(q_rot, torch.cat(keys, 1), torch.cat(values, 1))
                if self.linear_history_ratio != 0.0 and linear_kv_cache is not None:
                    if self.linear_memory_impl == "ttt":
                        # Noisy prediction may adapt a temporary state, but
                        # must not mutate the persistent clean-history cache.
                        linear_out = self._ttt_update_then_read(
                            linear_kv_cache, q_ttt, k_ttt, v, out.dtype
                        )
                    else:
                        hist_state = linear_kv_cache["hist_state"]
                        hist_z_state = linear_kv_cache.get("hist_z_state")
                        if hist_z_state is not None:
                            linear_out = self._normalized_history_read(
                                q_rot_delta, q_mass, hist_state, hist_z_state
                            ).to(v.dtype)
                        else:
                            linear_out = torch.einsum(
                                "blhk,bhkv->blhv", q_rot_delta.float(), hist_state.float()
                            ).to(v.dtype)
                    linear_out = self._apply_linear_history_output_gate(linear_out, x)
                    out = out + self.linear_history_ratio * linear_out
            else:
                raise ValueError(f"unsupported ar_cache_phase={ar_cache_phase!r}")
            return self.o(out.flatten(2))

        if kv_size[1] < 0:
            if exact_kv_cache is not None:
                len_x = k_rot.shape[1]
                exact_kv_cache["k"][:, kv_size[0]:kv_size[0] + len_x] = k_rot
                exact_kv_cache["v"][:, kv_size[0]:kv_size[0] + len_x] = v

            if self.linear_memory_impl == "ttt" and linear_kv_cache is not None:
                self._ttt_update_cache(linear_kv_cache, k_ttt, v)
            elif linear_kv_cache is not None:
                self._write_delta_history_cache(
                    linear_kv_cache, k_rot_delta, k_mass, v, beta
                )

            out = attention(q_rot, k_rot, v)
            
        elif kv_size[1] == 0:
            out = attention(q_rot, k_rot, v)
            if (
                self.linear_memory_impl == "ttt"
                and self.linear_history_ratio != 0.0
                and linear_kv_cache is not None
            ):
                linear_out = self._ttt_update_then_read(
                    linear_kv_cache, q_ttt, k_ttt, v, out.dtype
                )
                out = out + self.linear_history_ratio * self._apply_linear_history_output_gate(
                    linear_out, x
                )
            
        else:
            assert exact_kv_cache is not None, "exact_kv_cache must be provided when kv_size[1] > 0"
            prefix_k = exact_kv_cache["k"][:, kv_size[0]:kv_size[0] + kv_size[1]]
            prefix_v = exact_kv_cache["v"][:, kv_size[0]:kv_size[0] + kv_size[1]]
            if self.exact_history_policy == "reference_only":
                # The legacy movie/DMD path caches [ref_i, pred_(i-1)] in one
                # contiguous prefix. Match the AR-cache policy: exact attention
                # in linear blocks reads only ref_i; pred_(i-1) is available
                # exclusively through the persistent TTT history state.
                reference_tokens = min(k_rot.shape[1], prefix_k.shape[1])
                prefix_k = prefix_k[:, :reference_tokens]
                prefix_v = prefix_v[:, :reference_tokens]
            out = attention(
                q_rot,
                torch.cat([prefix_k, k_rot], dim=1),
                torch.cat([prefix_v, v], dim=1),
            )

            if self.linear_history_ratio != 0.0:
                assert linear_kv_cache is not None, "linear_kv_cache must be provided when linear_history_ratio != 0"
                if self.linear_memory_impl == "ttt":
                    linear_out = self._ttt_update_then_read(
                        linear_kv_cache, q_ttt, k_ttt, v, out.dtype
                    )
                    out = out + self.linear_history_ratio * self._apply_linear_history_output_gate(
                        linear_out, x
                    )
                    out = out.flatten(2)
                    return self.o(out)
                q_delta = q_rot_delta.float()
                hist_state = linear_kv_cache["hist_state"].float()
                hist_z_state = linear_kv_cache.get("hist_z_state")
                if hist_z_state is not None:
                    linear_out = self._normalized_history_read(
                        q_delta, q_mass, hist_state, hist_z_state
                    ).to(v.dtype)
                else:
                    linear_out = torch.einsum(
                        "blhk,bhkv->blhv", q_delta, hist_state
                    ).to(v.dtype)
                if self.project_linear_history:
                    out = out.flatten(2)
                    out = self.o(out)
                    return out + self.linear_history_ratio * self.projector(
                        linear_out.flatten(2)
                    )
                # The hybrid checkpoint was trained with a direct head-space
                # sum followed by the shared attention output projection.
                linear_out = self._apply_linear_history_output_gate(linear_out, x)
                out = out + self.linear_history_ratio * linear_out

        out = out.flatten(2)
        out = self.o(out)
        return out
