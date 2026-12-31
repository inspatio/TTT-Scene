"""Target-only RT conditioning for bidirectional and causal Wan models."""

import torch
import torch.nn as nn


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(norm + self.eps)).to(x.dtype) * self.weight


class RTCoordinatePE(nn.Module):
    """Encode four 3x4 relative poses into per-frame Q/K residuals.

    The input is the existing flattened RT representation ``[B, F, 48]``.
    Each pose is represented as ``vec(R-I), t/||t||, log(||t||)`` (13 values),
    giving 52 values per four-pose frame.  The final projections are zero
    initialized so a checkpoint without scope parameters keeps its original
    behavior until this branch is trained.
    """

    def __init__(self, dim, rt_dim=48, hidden_dim=64, scale=1.0, eps=1e-6):
        super().__init__()
        if rt_dim != 48:
            raise ValueError(
                f"scope RT expects four 3x4 poses (48 values), got {rt_dim}"
            )
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.scale = float(scale)
        self.eps = eps
        self.feature_dim = 52

        self.q_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        self.k_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        self.q_norm = _RMSNorm(dim, eps)
        self.k_norm = _RMSNorm(dim, eps)
        self.q_gate = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        self.k_gate = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )
        # FSDP2 does not shard scalar parameters; keep these as one-element
        # vectors, which broadcast identically in the Q/K residual products.
        self.alpha_q = nn.Parameter(torch.ones(1))
        self.alpha_k = nn.Parameter(torch.ones(1))
        self.reset_parameters()

    def reset_parameters(self):
        for module in (self.q_mlp, self.k_mlp, self.q_gate, self.k_gate):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        # Preserve the pre-scope model exactly at initialization.
        nn.init.zeros_(self.q_mlp[-1].weight)
        nn.init.zeros_(self.q_mlp[-1].bias)
        nn.init.zeros_(self.k_mlp[-1].weight)
        nn.init.zeros_(self.k_mlp[-1].bias)
        nn.init.zeros_(self.q_gate[-1].weight)
        nn.init.zeros_(self.q_gate[-1].bias)
        nn.init.zeros_(self.k_gate[-1].weight)
        nn.init.zeros_(self.k_gate[-1].bias)
        nn.init.ones_(self.q_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.ones_(self.alpha_q)
        nn.init.ones_(self.alpha_k)

    def encode_features(self, rt_embedding):
        if rt_embedding.ndim != 3 or rt_embedding.shape[-1] != 48:
            raise ValueError(
                "scope_rt_embedding must have shape [B, F, 48], got "
                f"{tuple(rt_embedding.shape)}"
            )
        rt = rt_embedding.float().reshape(*rt_embedding.shape[:2], 4, 3, 4)
        rotation_delta = rt[..., :3] - torch.eye(3, device=rt.device, dtype=rt.dtype)
        translation = rt[..., 3]
        translation_norm = translation.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        translation_direction = translation / translation_norm
        log_scale = translation_norm.log()
        features = torch.cat(
            (
                rotation_delta.reshape(*rt.shape[:2], 4, 9),
                translation_direction,
                log_scale,
            ),
            dim=-1,
        )
        return features.reshape(*rt_embedding.shape[:2], self.feature_dim)

    def forward(self, rt_embedding):
        features = self.encode_features(rt_embedding)
        log_scale = features.reshape(*features.shape[:2], 4, 13)[..., -1]
        q = self.q_norm(self.q_mlp(features))
        k = self.k_norm(self.k_mlp(features))
        q = q * torch.sigmoid(self.q_gate(log_scale)) * self.alpha_q * self.scale
        k = k * torch.sigmoid(self.k_gate(log_scale)) * self.alpha_k * self.scale
        return q.to(dtype=rt_embedding.dtype), k.to(dtype=rt_embedding.dtype)


def build_scope_rt_from_batch(batch, target_latent_frames, device, dtype):
    """Pack existing source-first-relative target w2c poses for ScopeRT AR.

    MixedDataset (or the raw evaluation loader adapter) owns normalization.
    Like the original pose12 path, prefer target_extrinsics_recam and do not
    read source poses or rebase target poses here. Prepend three copies of
    frame zero, then group four video poses per latent frame.
    """
    key = "target_extrinsics_recam" if "target_extrinsics_recam" in batch else "target_extrinsics"
    target = batch[key].to(device=device, dtype=torch.float32)
    if target.ndim != 4 or target.shape[-2:] != (4, 4):
        raise ValueError("ScopeRT requires [B,T,4,4] relative target w2c poses")
    frames = int(target_latent_frames)
    needed = 4 * frames - 3
    if frames <= 0 or target.shape[1] < needed:
        raise ValueError(f"ScopeRT needs {needed} target video poses for {frames} latent frames")
    poses = target[:, :needed]
    if not torch.isfinite(poses).all():
        raise ValueError("ScopeRT camera poses must be finite")
    poses = torch.cat([poses[:, :1].repeat(1, 3, 1, 1), poses], dim=1)
    return poses[:, :, :3].reshape(poses.shape[0], frames, 48).to(dtype=dtype)


def inject_scope_rt(q, k, encoder, rt_embedding, target_tokens, start_token=0):
    """Add frame-uniform residuals after RoPE, only in the target token slice.

    Accept both [B,L,H,D] and flattened [B,L,C] attention layouts.
    """
    if rt_embedding is None:
        return q, k
    count, start = int(target_tokens), int(start_token)
    if rt_embedding.ndim != 3 or rt_embedding.shape[0] != q.shape[0] or rt_embedding.shape[-1] != 48:
        raise ValueError("ScopeRT embedding must be [B,F,48], matching attention batch")
    frames = rt_embedding.shape[1]
    if frames <= 0 or count <= 0 or count % frames or start < 0 or start + count > q.shape[1]:
        raise ValueError("ScopeRT target tokens must align with the pose frames and token slice")
    # Released ScopeRT computes features in FP32 and relies on autocast for
    # its MLPs. Standalone bf16 inference needs that context too.
    import contextlib
    param_dtype = encoder.q_mlp[0].weight.dtype
    low_precision = param_dtype in (torch.bfloat16, torch.float16)
    context = (torch.autocast(device_type=q.device.type, dtype=param_dtype)
               if low_precision else contextlib.nullcontext())
    with context:
        sq, sk = encoder(rt_embedding.to(device=q.device, dtype=q.dtype))
    shape = (q.shape[0], count, *q.shape[2:])
    sq = sq.repeat_interleave(count // frames, dim=1).reshape(shape)
    sk = sk.repeat_interleave(count // frames, dim=1).reshape(shape)
    q, k = q.clone(), k.clone()
    q[:, start:start + count] = q[:, start:start + count] + sq
    k[:, start:start + count] = k[:, start:start + count] + sk
    return q, k
