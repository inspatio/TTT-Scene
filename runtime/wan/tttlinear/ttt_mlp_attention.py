"""Independent softmax and persistent TTT-MLP paths for AR video blocks."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .attention import flash_attention
from .sana_augmentation import TTTKShortConvolution
from .scope_rt import inject_scope_rt
from .ttt_query import TTTQueryCameraAdapter, serial_query_attention
from .ttt_mlp import TTTMLPState, ttt_mlp_backward_delta, ttt_mlp_scan
from .wanvideo_module import WanSelfAttention, apply_rotary_emb


class WanMLPSelfAttention(WanSelfAttention):
    state_names = ('ttt_w1', 'ttt_b1', 'ttt_w2', 'ttt_b2')

    def __init__(
        self,
        *args,
        ttt_update_granularity="token",
        ttt_backward_enabled=False,
        ttt_k_conv_enabled=False,
        ttt_backward_gate_init=0.0,
        ttt_query_conditioning=False,
        ttt_query_gate_init=0.1,
        ttt_camera_mode="q",
        ttt_reconstruction_key="pre_camera",
        softmax_history_camera=False,
        ttt_fusion_mode="query",
        **kwargs,
    ):
        if ttt_update_granularity not in ("token", "frame"):
            raise ValueError("ttt_update_granularity must be token or frame")
        self.ttt_update_granularity = ttt_update_granularity
        kwargs['attention_mode'] = 'ttt_linear'
        super().__init__(*args, **kwargs)
        self.attention_mode = 'ttt_mlp'
        if ttt_camera_mode not in ("none", "q", "qk"):
            raise ValueError("ttt_camera_mode must be none, q, or qk")
        self.ttt_camera_mode = ttt_camera_mode
        if ttt_reconstruction_key not in ("pre_camera", "post_camera"):
            raise ValueError("ttt_reconstruction_key must be pre_camera or post_camera")
        if ttt_fusion_mode not in ("query", "additive"):
            raise ValueError("ttt_fusion_mode must be query or additive")
        if (ttt_reconstruction_key != "pre_camera" or softmax_history_camera
                or ttt_fusion_mode != "query") and not ttt_query_conditioning:
            raise ValueError("Ablation switches require ttt_query_conditioning=True")
        self.ttt_reconstruction_key = ttt_reconstruction_key
        self.softmax_history_camera = bool(softmax_history_camera)
        self.ttt_fusion_mode = ttt_fusion_mode
        self.ttt_query_conditioning = bool(ttt_query_conditioning)
        self.ttt_query_gate_init = float(ttt_query_gate_init)
        if self.ttt_query_conditioning:
            with torch.random.fork_rng(devices=[]):
                if self.ttt_camera_mode == "q":
                    # Legacy query-only mode; QK ablation shares ScopeRT instead.
                    self.ttt_query_camera = TTTQueryCameraAdapter(self.inner_dim)
                self.ttt_query_gate = nn.Parameter(torch.full(
                    (self.to_q.in_features,), self.ttt_query_gate_init))
        # Independent storage, including norms and output projection. These
        # copies are refreshed AFTER the pure-attention checkpoint is loaded.
        for name in ('to_q', 'to_k', 'to_v', 'norm_q', 'norm_k', 'to_out'):
            setattr(self, 'ttt_' + name, copy.deepcopy(getattr(self, name)))
        self.ttt_backward_enabled = bool(ttt_backward_enabled)
        self.ttt_k_conv_enabled = bool(ttt_k_conv_enabled)
        if self.ttt_backward_enabled:
            self.ttt_backward_gate = nn.Parameter(
                torch.full(
                    (self.to_out[0].out_features,), float(ttt_backward_gate_init)
                )
            )
        if self.ttt_k_conv_enabled:
            # Do not perturb the base model RNG stream in architecture ablations.
            with torch.random.fork_rng(devices=[]):
                self.ttt_k_conv = TTTKShortConvolution(
                    self.ttt_to_k.out_features
                )

    @torch.no_grad()
    def initialize_projections_from_softmax(self):
        for name in ('to_q', 'to_k', 'to_v', 'norm_q', 'norm_k', 'to_out'):
            getattr(self, 'ttt_' + name).load_state_dict(getattr(self, name).state_dict())

    def _init_ttt_state(self):
        d, h = self.inner_dim // self.heads, self.heads
        self.ttt_w1 = nn.Parameter(torch.empty(h, d, 4*d))
        self.ttt_b1 = nn.Parameter(torch.zeros(h, 1, 4*d))
        self.ttt_w2 = nn.Parameter(torch.empty(h, 4*d, d))
        self.ttt_b2 = nn.Parameter(torch.zeros(h, 1, d))
        self.ttt_norm_weight = nn.Parameter(torch.ones(h, d))
        self.ttt_norm_bias = nn.Parameter(torch.zeros(h, d))
        self.ttt_lr_weight = nn.Parameter(torch.empty(h, 1, self.inner_dim))
        self.ttt_lr_bias = nn.Parameter(torch.zeros(h, 1))
        self.init_ttt_state_()

    @torch.no_grad()
    def init_ttt_state_(self):
        nn.init.normal_(self.ttt_w1, std=0.02)
        nn.init.normal_(self.ttt_w2, std=0.02)
        nn.init.zeros_(self.ttt_b1)
        nn.init.zeros_(self.ttt_b2)
        nn.init.ones_(self.ttt_norm_weight)
        nn.init.zeros_(self.ttt_norm_bias)
        nn.init.normal_(self.ttt_lr_weight, std=0.02)
        nn.init.zeros_(self.ttt_lr_bias)

    def reset_ttt_cache_(self, cache, batch_size, device):
        for name in self.state_names:
            cache[name] = getattr(self, name).detach().float()[None].expand(
                batch_size, -1, -1, -1).clone().to(device)

    def _clone_ttt_cache(self, cache):
        return {**{name: cache[name] for name in self.state_names}, '_ttt_initialized': True}

    def _ttt_scan_impl(self, cache, query, key, value, gate_input, return_output, spatial_tokens=None, reconstruction_key=None):
        self._ensure_ttt_cache(cache, key.shape[0], key.device)
        state = TTTMLPState(*(self._cache_with_init_grad(cache[name], getattr(self, name))
                              for name in self.state_names))
        output, state = ttt_mlp_scan(
            query.permute(0,2,1,3).contiguous(), key.permute(0,2,1,3).contiguous(),
            value.permute(0,2,1,3).contiguous(), self._ttt_eta(gate_input),
            self.ttt_norm_weight, self.ttt_norm_bias, state,
            self.ttt_mini_batch_size, self.ttt_norm_eps,
            self.ttt_scan_checkpoint_group_size, return_output=return_output,
            update_granularity=self.ttt_update_granularity, spatial_tokens=spatial_tokens,
            checkpoint_enabled=getattr(self, "ttt_gradient_checkpointing", True),
            reconstruction_key=(None if reconstruction_key is None else reconstruction_key.permute(0,2,1,3).contiguous()))
        for name, tensor in zip(self.state_names, state.tensors()):
            cache[name] = tensor
        if self._ttt_diagnostics_enabled:
            self._ttt_diagnostics['state_finite'] = torch.tensor(
                all(bool(torch.isfinite(x).all()) for x in state.tensors()))
        return None if output is None else output.permute(0,2,1,3).contiguous().to(value.dtype)

    def _project_ttt(
        self, hidden, rotary_emb, *, key_prefix=None, spatial_tokens=None
    ):
        q = self.ttt_norm_q(self.ttt_to_q(hidden)).unflatten(2, (self.heads, -1))
        key_raw = self.ttt_to_k(hidden)
        if self.ttt_k_conv_enabled and spatial_tokens is not None:
            key_mixed = self.ttt_k_conv(key_raw, key_prefix, spatial_tokens)
            if self._ttt_diagnostics_enabled:
                self._ttt_diagnostics.update(
                    k_conv_rms=(key_mixed - key_raw)
                    .detach()
                    .float()
                    .square()
                    .mean()
                    .sqrt()
                    .cpu(),
                    k_conv_has_prefix=torch.tensor(key_prefix is not None),
                )
            key_raw = key_mixed
        k = self.ttt_norm_k(key_raw).unflatten(2, (self.heads, -1))
        v = self.ttt_to_v(hidden).unflatten(2, (self.heads, -1))
        q, k = self._ttt_qk(q, k, v, rotary_emb)
        return q, k, v

    def _backward_output(self, query, key, value, hidden, spatial_tokens, reconstruction_key=None):
        initial = TTTMLPState(
            *(
                getattr(self, name)
                .float()[None]
                .expand(hidden.shape[0], -1, -1, -1)
                .clone()
                for name in self.state_names
            )
        )
        delta = ttt_mlp_backward_delta(
            query.permute(0, 2, 1, 3),
            key.permute(0, 2, 1, 3),
            value.permute(0, 2, 1, 3),
            self._ttt_eta(hidden),
            self.ttt_norm_weight,
            self.ttt_norm_bias,
            initial,
            spatial_tokens,
            self.ttt_mini_batch_size,
            self.ttt_norm_eps,
            self.ttt_scan_checkpoint_group_size,
            update_granularity=self.ttt_update_granularity,
            checkpoint_enabled=getattr(self, "ttt_gradient_checkpointing", True),            reconstruction_key=(None if reconstruction_key is None else reconstruction_key.permute(0,2,1,3).contiguous()),
        )
        delta = delta.permute(0, 2, 1, 3).flatten(2)
        # Bias must be excluded so a zero delta remains exactly zero.
        projected = F.linear(delta, self.ttt_to_out[0].weight, bias=None)
        output = projected * torch.tanh(self.ttt_backward_gate).to(
            projected.dtype
        )
        if self._ttt_diagnostics_enabled:
            self._ttt_diagnostics.update(
                backward_delta_rms=delta
                .detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .cpu(),
                backward_output_rms=output
                .detach()
                .float()
                .square()
                .mean()
                .sqrt()
                .cpu(),
                backward_gate_abs_mean=self.ttt_backward_gate
                .detach()
                .tanh()
                .abs()
                .mean()
                .cpu(),
            )
        return output

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
                rotary_emb=None, kv_cache=None, kv_size=0, chunk_attention_layout=None,
                cache_write=True, cache_target_tokens=None, chunk_cache_mode=False,
                chunk_cache_layout=None, **kwargs):
        if not chunk_cache_mode or chunk_attention_layout is not None:
            raise ValueError('TTT-MLP lastpredall supports AR cache-mode training/inference only')
        if kv_cache is None or chunk_cache_layout is None:
            raise ValueError('TTT-MLP requires an explicit AR cache and layout')
        layout, cache = chunk_cache_layout, kv_cache
        phase = layout['phase']
        if self.ttt_query_conditioning:
            return serial_query_attention(self, hidden_states, rotary_emb, cache, kv_size,
                                          cache_write, layout, kwargs, flash_attention)
        q = self.norm_q(self.to_q(hidden_states)).unflatten(2, (self.heads, -1))
        k = self.norm_k(self.to_k(hidden_states)).unflatten(2, (self.heads, -1))
        v = self.to_v(hidden_states).unflatten(2, (self.heads, -1))
        soft_rope = rotary_emb['softmax']
        q, k = apply_rotary_emb(q, *soft_rope), apply_rotary_emb(k, *soft_rope)
        if phase == 'predict' and kwargs.get("scope_rt_embedding") is not None:
            q, k = inject_scope_rt(
                q, k, self.scope_rt_encoder, kwargs["scope_rt_embedding"],
                kwargs["scope_target_tokens"], kwargs.get("scope_start_token", 0),
            )
        history = None
        backward_output = None

        if phase == 'context_related':
            if not cache_write:
                raise ValueError('Related context must be encoded in write mode')
            # Retrieved pastaug is consumed by pure-Softmax layers only.
            # It must never replace the most recently committed last prefix.
            exact = flash_attention(q=q, k=k, v=v, window_size=(-1,-1))
        elif phase == 'context_ref':
            if not cache_write:
                raise ValueError('Reference context must write its cache')
            cache.pop('ttt_last_k_raw', None)
            cache.pop('ttt_last_spatial_tokens', None)
            exact = flash_attention(q=q, k=k, v=v, window_size=(-1,-1))
            cache['ref_k'][:, :k.shape[1]] = k
            cache['ref_v'][:, :v.shape[1]] = v
        elif phase == 'context':
            n = int(layout['target_tokens'])
            if not cache_write or n <= 0 or int(layout['ref_tokens']) != n:
                raise ValueError('Invalid joint ref/last context')
            end = kv_size + n
            if end > cache['ref_k'].shape[1]:
                raise ValueError('AR context exceeds cache capacity')
            exact = flash_attention(q=q, k=torch.cat([k[:,n:],k[:,:n]],dim=1),
                                    v=torch.cat([v[:,n:],v[:,:n]],dim=1), window_size=(-1,-1))
            cache['ref_k'][:,kv_size:end] = k[:,n:]
            cache['ref_v'][:,kv_size:end] = v[:,n:]
            if self.ttt_k_conv_enabled:
                cache['ttt_last_k_raw'] = (
                    self.ttt_to_k(hidden_states[:, :n]).detach().clone()
                )
                cache['ttt_last_spatial_tokens'] = int(
                    layout['spatial_tokens']
                )
            _, kt, vt = self._project_ttt(hidden_states, rotary_emb)
            self._ttt_update_cache(cache, kt[:,:n], vt[:,:n], hidden_states[:,:n],
                                  track_grad=bool(layout.get('differentiable_ttt_write',False)),
                                  spatial_tokens=layout.get('spatial_tokens'))
        elif phase == 'context_target':
            # Dormant DMD T2V compatibility: commit the target to recurrent
            # TTT and the local last-K prefix, but not to exact mixed Softmax.
            n = int(layout['target_tokens'])
            if not cache_write or n <= 0 or int(layout.get('ref_tokens', 0)):
                raise ValueError('Invalid target-only last context')
            end = kv_size + n
            if end > cache['ref_k'].shape[1]:
                raise ValueError('AR target context exceeds cache capacity')
            exact = flash_attention(q=q, k=k, v=v, window_size=(-1,-1))
            if self.ttt_k_conv_enabled:
                cache['ttt_last_k_raw'] = (
                    self.ttt_to_k(hidden_states).detach().clone()
                )
                cache['ttt_last_spatial_tokens'] = int(
                    layout['spatial_tokens']
                )
            _, kt, vt = self._project_ttt(hidden_states, rotary_emb)
            self._ttt_update_cache(cache, kt, vt, hidden_states,
                                  track_grad=bool(layout.get('differentiable_ttt_write',False)),
                                  spatial_tokens=layout.get('spatial_tokens'))
        elif phase == 'predict':
            if cache_write:
                raise ValueError('Noisy predictions must not write persistent history')
            n = int(layout['target_tokens'])
            start = max(0, kv_size - n)
            keys, values = [], []
            if layout.get('has_reference', True):
                keys.append(cache['ref_k'][:,start:start+n])
                values.append(cache['ref_v'][:,start:start+n])
            # Mixed-layer exact Softmax is ref + current noisy only. Pastaug
            # and last keep their reserved RoPE slots but add no fake tokens.
            keys.append(k); values.append(v)
            exact = flash_attention(q=q, k=torch.cat(keys,dim=1), v=torch.cat(values,dim=1),
                                    window_size=(-1,-1))
            spatial = (
                int(layout['spatial_tokens'])
                if (self.ttt_k_conv_enabled or self.ttt_backward_enabled)
                else None
            )
            prefix = (
                cache.get('ttt_last_k_raw')
                if self.ttt_k_conv_enabled
                else None
            )
            if (
                prefix is not None
                and cache['ttt_last_spatial_tokens'] != spatial
            ):
                raise ValueError(
                    'prefix/current spatial grids must match for K convolution'
                )
            qt, kt, vt = self._project_ttt(
                hidden_states,
                rotary_emb,
                key_prefix=prefix,
                spatial_tokens=spatial,
            )
            if self.ttt_backward_enabled:
                backward_output = self._backward_output(
                    qt, kt, vt, hidden_states, spatial
                )
            history = self._ttt_update_then_read(cache, qt, kt, vt, vt.dtype, hidden_states,
                                               track_grad=torch.is_grad_enabled(), spatial_tokens=layout.get('spatial_tokens'))
            self._record_ttt_output_norms(exact, history)
        else:
            raise ValueError(f'Unknown AR cache phase: {phase}')

        output = self.to_out[1](self.to_out[0](exact.flatten(2).to(q.dtype)))
        if history is not None:
            ttt_output = self.ttt_to_out[1](self.ttt_to_out[0](history.flatten(2).to(q.dtype)))
            output = output + self.ttt_history_ratio * ttt_output
        if backward_output is not None:
            output = output + backward_output.to(output.dtype)
        return output
