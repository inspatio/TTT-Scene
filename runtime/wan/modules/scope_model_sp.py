"""ReCamMaster ScopeRT DiT, preserved for native checkpoint/forward compatibility."""
import os
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from wan.tttlinear.scope_rt import RTCoordinatePE, inject_scope_rt
from wan.tttlinear.sp_attention import inject_head_scope
from utils.sequence_parallel import get_sp, enter_sp, leave_sp, rows_to_heads, heads_to_rows
try:
    import flash_attn_interface

    def is_hopper_gpu():
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 9

    FLASH_ATTN_3_AVAILABLE = is_hopper_gpu() and os.environ.get("WAN_DISABLE_FA3", "0") != "1"
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False

_ATTN_BACKEND_PRINTED = set()


def _print_attn_backend(name):
    if name not in _ATTN_BACKEND_PRINTED:
        print(f"[ATTN_BACKEND] {name}")
        _ATTN_BACKEND_PRINTED.add(name)
    
    
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    # Q/K/V arrive as [B, sequence, heads * head_dim]. Kernel limits apply
    # to each head, not the flattened model width (1536 for Wan 1.3B).
    head_dim = q.shape[-1] // num_heads
    use_compat = compatibility_mode or q.device.type != "cuda" or head_dim > 256
    if use_compat:
        _print_attn_backend("torch_sdpa")
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        _print_attn_backend("fa3_dense")
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        out_dtype = q.dtype
        half_dtype = torch.bfloat16 if q.dtype == torch.bfloat16 else torch.float16
        x = flash_attn_interface.flash_attn_func(
            q if q.dtype in (torch.float16, torch.bfloat16) else q.to(half_dtype),
            k if k.dtype in (torch.float16, torch.bfloat16) else k.to(half_dtype),
            v if v.dtype in (torch.float16, torch.bfloat16) else v.to(half_dtype),
        ).to(out_dtype)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        _print_attn_backend("fa2_dense")
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        _print_attn_backend("sage")
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        _print_attn_backend("torch_sdpa")
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, scope_config=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)
        config = dict(hidden_dim=64, scale=1.0)
        config.update(scope_config or {})
        self.scope_rt_encoder = RTCoordinatePE(dim=dim, **config)

    def forward(self, x, freqs, camera_condition=None):
        sp = get_sp()
        total = freqs.shape[0]
        q, k, v = [rows_to_heads(value.unflatten(2, (self.num_heads, -1)), total, sp)
                   for value in (self.norm_q(self.q(x)), self.norm_k(self.k(x)), self.v(x))]
        heads = self.num_heads // sp.size
        q = rope_apply(q.flatten(2), freqs, heads).unflatten(2, (heads, -1))
        k = rope_apply(k.flatten(2), freqs, heads).unflatten(2, (heads, -1))
        if camera_condition is not None:
            spatial = camera_condition["patches_y"] * camera_condition["patches_x"]
            q, k = inject_head_scope(
                q, k, self.scope_rt_encoder, camera_condition["scope_rt_embedding"],
                camera_condition["target_frames"] * spatial,
                camera_condition["source_frames"] * spatial, context=sp)
            q, k = q.to(v.dtype), k.to(v.dtype)
        out = flash_attention(q.flatten(2), k.flatten(2), v.flatten(2), heads)
        return self.o(heads_to_rows(out.unflatten(2, (heads, -1)), sp).flatten(2))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)

        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)
    
class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6, scope_config=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps, scope_config)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, context, t_mod, freqs, camera_condition, source_tokens):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa * self.self_attn(input_x, freqs, camera_condition)
        # Keep the original target-only text conditioning, now in the suffix.
        source_tokens = get_sp().counts(source_tokens)[get_sp().rank]
        target = x[:, source_tokens:]
        target = target + self.cross_attn(self.norm3(target), context)
        x = torch.cat([x[:, :source_tokens], target], dim=1) if source_tokens else target
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp * self.ffn(input_x)


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x):
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        scope_config=None,
    ):
        super().__init__()
        self.camera_mode = "scope_rt"
        self.dim = dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)

        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps, scope_config)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim)  # clip_feature_dim = 1280
    
    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                camera_condition=None,
                source_frames: int = 0,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                if_input_source: bool = True,
                **kwargs,
                ):
        if "cam_emb" in kwargs:
            raise TypeError("Legacy cam_emb is not supported; pass camera_condition with ScopeRT poses")
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x) 

        if self.patch_size[0] != 1:
            raise ValueError("Source-first slicing requires temporal patch size 1")
        if if_input_source:
            if not 0 < source_frames < f:
                raise ValueError("Pass source_frames explicitly for [source,target] input")
        elif source_frames != 0:
            raise ValueError("source_frames must be zero without source input")
        target_frames = f - source_frames

        def frequencies(start, frames):
            return torch.cat([
                self.freqs[0][start:start + frames].view(frames, 1, 1, -1).expand(frames, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(frames, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(frames, h, w, -1),
            ], dim=-1).reshape(frames * h * w, 1, -1).to(x.device)

        # Preserve pretrained role-specific positions: target starts at 0,
        # source starts after target, even though source is physically first.
        target_freqs = frequencies(0, target_frames)
        freqs = torch.cat([frequencies(target_frames, source_frames), target_freqs], dim=0) if source_frames else target_freqs
        source_tokens = source_frames * h * w
        if camera_condition is not None:
            expected = (x.shape[0], target_frames, 48)
            if tuple(camera_condition["scope_rt_embedding"].shape) != expected:
                raise ValueError(f"ScopeRT poses must align with target frames: expected {expected}")
            for key, value in (("source_frames", source_frames), ("target_frames", target_frames),
                               ("patches_y", h), ("patches_x", w)):
                if camera_condition[key] != value:
                    raise ValueError(f"Camera {key}={camera_condition[key]} does not match {value}")

        sp_total_rows = x.shape[1]
        x = enter_sp(x)
        for index, block in enumerate(self.blocks):
            inputs = (x, context, t_mod, freqs, camera_condition, source_tokens)
            if (self.training and use_gradient_checkpointing and torch.is_grad_enabled()
                    and index % getattr(self, "gradient_checkpointing_every_n", 1) == 0):
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(block, *inputs, use_reentrant=False)
                else:
                    x = torch.utils.checkpoint.checkpoint(block, *inputs, use_reentrant=False)
            else:
                x = block(*inputs)

        x_output = leave_sp(x, sp_total_rows)
        x_output = self.head(x_output, t)
        x_output = self.unpatchify(x_output, (f, h, w))
        return x_output

