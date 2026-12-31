from utils.sequence_parallel import get_sp, enter_sp, leave_sp, rows_to_heads, heads_to_rows
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from einops import repeat

from .attention import flash_attention, sageattn_func, SAGEATTN_AVAILABLE, FLASH_ATTN_2_AVAILABLE, FLASH_ATTN_3_AVAILABLE
from einops import rearrange

__all__ = ['WanModel']

def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half, device=torch.cuda.current_device(), dtype=torch.float64).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


# @amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


# @amp.autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)

@torch.amp.autocast('cuda', enabled=False)
def rope_apply_given_freqs(x, freqs):
    n, c = x.size(2), x.size(3) // 2
    seq_len = freqs.size(0)
    # loop over samples
    output = []
    for i in range(x.shape[0]):
        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        x_i = torch.view_as_real(x_i * freqs).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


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


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        input_dtype = x.dtype
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        ).to(input_dtype)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens,freqs):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)
        sp = get_sp()
        total = freqs.shape[0]
        q, k, v = [rows_to_heads(value, total, sp) for value in (q, k, v)]

        x = flash_attention(
            q=rope_apply_given_freqs(q, freqs),
            k=rope_apply_given_freqs(k, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size)

        # output
        x = heads_to_rows(x, sp).flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        # compute attention
        if SAGEATTN_AVAILABLE:
            # print("Using sageattention in crossattn")
            dtype = torch.bfloat16
            og_dtype = q.dtype
            q = q.transpose(1, 2).to(dtype)
            k = k.transpose(1, 2).to(dtype)
            v = v.transpose(1, 2).to(dtype)
            x = sageattn_func(
                q=q,
                k=k,
                v=v,
            )
            x = x.transpose(1, 2).contiguous().to(og_dtype)
        elif FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
            x = flash_attention(q, k, v, k_lens=context_lens)
        else:
            dtype = torch.bfloat16
            q = q.transpose(1, 2).to(dtype)
            k = k.transpose(1, 2).to(dtype)
            v = v.transpose(1, 2).to(dtype)

            x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            x = x.transpose(1, 2).contiguous()

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanCrossAttentionCondition(WanSelfAttention):

    def forward(self, x, cam_emb, freqs_x, freqs_cam):
        b, n, d = x.size(0), self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(cam_emb)).view(b, -1, n, d)
        v = self.v(cam_emb).view(b, -1, n, d)

        q = rope_apply_given_freqs(q, freqs_x)
        k = rope_apply_given_freqs(k, freqs_cam)

        if SAGEATTN_AVAILABLE:
            dtype = torch.bfloat16
            og_dtype = q.dtype
            q = q.transpose(1, 2).to(dtype)
            k = k.transpose(1, 2).to(dtype)
            v = v.transpose(1, 2).to(dtype)
            x = sageattn_func(q=q, k=k, v=v)
            x = x.transpose(1, 2).contiguous().to(og_dtype)
        elif FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
            x = flash_attention(q, k, v)
        else:
            q = q.transpose(1, 2).to(torch.bfloat16)
            k = k.transpose(1, 2).to(torch.bfloat16)
            v = v.transpose(1, 2).to(torch.bfloat16)
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            x = x.transpose(1, 2).contiguous()

        x = x.flatten(2)
        return self.o(x)


class WanGanCrossAttention(WanSelfAttention):

    def forward(self, x, context, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        qq = self.norm_q(self.q(context)).view(b, 1, -1, d)

        kk = self.norm_k(self.k(x)).view(b, -1, n, d)
        vv = self.v(x).view(b, -1, n, d)

        # compute attention
        x = flash_attention(qq, kk, vv)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        # self.k_img = nn.Linear(dim, dim)
        # self.v_img = nn.Linear(dim, dim)
        # # self.alpha = nn.Parameter(torch.zeros((1, )))
        # self.norm_k_img = WanRMSNorm(
        #     dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        # compute attention
        if SAGEATTN_AVAILABLE:
            # print("Using sageattention in crossattn")
            dtype = torch.bfloat16
            og_dtype = q.dtype
            q = q.transpose(1, 2).to(dtype)
            k = k.transpose(1, 2).to(dtype)
            v = v.transpose(1, 2).to(dtype)
            x = sageattn_func(
                q=q,
                k=k,
                v=v,
            )
            x = x.transpose(1, 2).contiguous().to(og_dtype)
        elif FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE:
            x = flash_attention(q, k, v, k_lens=context_lens)
        else:
            dtype = torch.bfloat16
            q = q.transpose(1, 2).to(dtype)
            k = k.transpose(1, 2).to(dtype)
            v = v.transpose(1, 2).to(dtype)

            x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            x = x.transpose(1, 2).contiguous()

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
}


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 self_attn_impl='softmax',
                 linear_attn_eps=1e-8,
                 linear_history_ratio=0.0,
                 linear_history_decay_init=0.999,
                 linear_history_gate_init=0.999,
                 use_camera_conditioning=True):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.self_attn_impl = self_attn_impl
        self.linear_history_ratio = linear_history_ratio
        self.linear_history_decay_init = linear_history_decay_init
        self.linear_history_gate_init = linear_history_gate_init
        self.use_camera_conditioning = bool(use_camera_conditioning)

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        if self_attn_impl == 'linear':
            from .linear_attention import WanLinearSelfAttention
            self.self_attn = WanLinearSelfAttention(
                dim,
                num_heads,
                window_size,
                qk_norm,
                eps,
                linear_eps=linear_attn_eps,
                linear_history_ratio=linear_history_ratio,
                linear_history_decay_init=linear_history_decay_init,
                linear_history_gate_init=linear_history_gate_init,
            )
        else:
            self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        if self.use_camera_conditioning:
            self.cross_attn_cam = WanCrossAttentionCondition(dim, num_heads, (-1, -1), qk_norm, eps)
            self.projector = nn.Linear(dim, dim)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        freqs,
        context,
        context_lens,
        cam_emb=None,
        freqs_cam=None,
        target_seq_len=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation + e).chunk(6, dim=1)
        # assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0], seq_lens,
            freqs)
        # with amp.autocast(dtype=torch.float32):
        x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, cam_emb, freqs_cam, freqs):
            normed_x = self.norm3(x)
            residual = 0
            if cam_emb is not None and freqs_cam is not None:
                residual = residual + self.projector(self.cross_attn_cam(normed_x, cam_emb, freqs, freqs_cam))
            residual = residual + self.cross_attn(normed_x, context, context_lens)
            x = x + residual
            y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
            # with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
            return x

        if target_seq_len is not None:
            normed_target = self.norm3(x[:, :target_seq_len])
            residual = 0
            if cam_emb is not None and freqs_cam is not None:
                residual = residual + self.projector(
                    self.cross_attn_cam(normed_target, cam_emb, freqs[:target_seq_len], freqs_cam)
                )
            residual = residual + self.cross_attn(normed_target, context, context_lens)
            x = torch.cat([x[:, :target_seq_len] + residual, x[:, target_seq_len:]], dim=1)
            y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
            x = x + y * e[5]
        else:
            x = cross_attn_ffn(x, context, context_lens, e, cam_emb, freqs_cam, freqs)
        return x


class GanAttentionBlock(nn.Module):

    def __init__(self,
                 dim=1536,
                 ffn_dim=8192,
                 num_heads=12,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        # self.norm1 = WanLayerNorm(dim, eps)
        # self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
        #   eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        self.cross_attn = WanGanCrossAttention(dim, num_heads,
                                               (-1, -1),
                                               qk_norm,
                                               eps)

        # modulation
        # self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        context,
        # seq_lens,
        # grid_sizes,
        # freqs,
        # context,
        # context_lens,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        # e = (self.modulation + e).chunk(6, dim=1)
        # assert e[0].dtype == torch.float32

        # # self-attention
        # y = self.self_attn(
        #     self.norm1(x) * (1 + e[1]) + e[0], seq_lens, grid_sizes,
        #     freqs)
        # # with amp.autocast(dtype=torch.float32):
        # x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context):
            token = context + self.cross_attn(self.norm3(x), context)
            y = self.ffn(self.norm2(token)) + token  # * (1 + e[4]) + e[3])
            # with amp.autocast(dtype=torch.float32):
            # x = x + y * e[5]
            return y

        x = cross_attn_ffn(x, context)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens

class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 self_attn_impl='softmax',
                 causal_memory_impl='kv',
                 linear_attn_eps=1e-8,
                 linear_history_ratio=0.0,
                 linear_history_decay_init=0.999,
                 linear_history_gate_init=0.999,
                 use_camera_conditioning=True):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.self_attn_impl = self_attn_impl
        self.causal_memory_impl = causal_memory_impl
        self.linear_attn_eps = linear_attn_eps
        self.linear_history_ratio = linear_history_ratio
        self.linear_history_decay_init = linear_history_decay_init
        self.linear_history_gate_init = linear_history_gate_init
        self.use_camera_conditioning = bool(use_camera_conditioning)

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        if self.use_camera_conditioning:
            self.cam_encoder = nn.Sequential(
                nn.Linear(12, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.GELU(),
                nn.Linear(256, dim),
                nn.LayerNorm(dim, eps=eps, elementwise_affine=True),
            )

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            WanAttentionBlock(
                cross_attn_type,
                dim,
                ffn_dim,
                num_heads,
                window_size,
                qk_norm,
                cross_attn_norm,
                eps,
                self_attn_impl=self_attn_impl,
                linear_attn_eps=linear_attn_eps,
                linear_history_ratio=linear_history_ratio,
                linear_history_decay_init=linear_history_decay_init,
                linear_history_gate_init=linear_history_gate_init,
                use_camera_conditioning=self.use_camera_conditioning,
            )
            for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        # d = dim // num_heads
        # self.freqs = torch.cat([
        #     rope_params(1024, d - 4 * (d // 6)),
        #     rope_params(1024, 2 * (d // 6)),
        #     rope_params(1024, 2 * (d // 6))
        # ],
        #     dim=1)

        # if model_type == 'i2v':
        #     self.img_emb = MLPProj(1280, dim)

        # initialize weights
        # self.init_weights()

        self.gradient_checkpointing = False

    def _set_gradient_checkpointing(self, value=False):
        self.gradient_checkpointing = value

    def forward(
        self,
        *args,
        **kwargs
    ):
        return self._forward(*args, **kwargs)

    def init_freqs(self,device):
        d = self.dim // self.num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ], dim=1)
        self.freqs = self.freqs.to(device)
        self.freqs_1d = rope_params(1024, d)
        self.freqs_1d = self.freqs_1d.to(device)

    def get_transformer_module(self):
        return {type(self.blocks[0])}
        
    def _forward(
        self,
        x,
        t,
        context,
        seq_len,
        clip_fea=None,
        y=None,
        image_latent_input=None,
        render_latent_input=None,
        cam_emb=None,
        freqs_offset: int = 0,
        linear_freqs_offset: int = None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if cam_emb is not None and not self.use_camera_conditioning:
            raise ValueError("cam_emb was provided to a model with camera conditioning disabled")
        
        device = self.patch_embedding.weight.device
        if hasattr(self, 'freqs'):
            if self.freqs.device != device:
                self.freqs = self.freqs.to(device)
            if self.freqs_1d.device != device:
                self.freqs_1d = self.freqs_1d.to(device)
        else:
            self.init_freqs(device)


        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        if render_latent_input is not None:
            x = torch.cat([x, render_latent_input], dim=1)

        token_length = x.shape[2]

        has_image_latent_input = image_latent_input is not None
        if image_latent_input is not None:
            x = torch.cat([x, image_latent_input], dim=2)

        expected_channels = self.patch_embedding.in_channels
        if x.shape[1] < expected_channels:
            pad_shape = list(x.shape)
            pad_shape[1] = expected_channels - x.shape[1]
            x = torch.cat([x, x.new_zeros(pad_shape)], dim=1)
        elif x.shape[1] != expected_channels:
            raise ValueError(
                f"input latent channels {x.shape[1]} do not match patch_embedding.in_channels "
                f"{expected_channels}"
            )

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)
        target_seq_len = None
        if has_image_latent_input:
            target_seq_len = token_length * grid_sizes[0, 1].item() * grid_sizes[0, 2].item()

        # if image_latent_input is not None:
        #     image_latent_input = [self.patch_embedding(u.unsqueeze(0)) for u in image_latent_input]
        #     image_latent_grid_sizes = torch.stack(
        #         [torch.tensor(u.shape[2:], dtype=torch.long) for u in image_latent_input])
        #     image_latent_input = [u.flatten(2).transpose(1, 2) for u in image_latent_input]
        #     image_latent_seq_lens = torch.tensor([u.size(1) for u in image_latent_input], dtype=torch.long)
        #     image_latent = torch.cat(image_latent_input)
        
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        if cam_emb is not None:
            if cam_emb.ndim == 4:
                cam_emb = rearrange(cam_emb[:, :, :3], 'b t h w -> b t (h w)')
            elif cam_emb.ndim != 3:
                raise ValueError(f"cam_emb must be [B,T,12] or [B,T,4,4], got {tuple(cam_emb.shape)}")
            if cam_emb.shape[-1] != 12:
                raise ValueError(f"pose12 cam_emb must have dim 12, got {tuple(cam_emb.shape)}")
            cam_frames = cam_emb.shape[1]
            cam_freqs_stop = freqs_offset + cam_frames
            if cam_freqs_stop > self.freqs_1d.shape[0]:
                raise ValueError(
                    f"camera RoPE range [{freqs_offset}, {cam_freqs_stop}) exceeds "
                    f"precomputed freqs_1d length {self.freqs_1d.shape[0]}"
                )
            freqs_cam = self.freqs_1d[freqs_offset:cam_freqs_stop].view(cam_frames, 1, -1).to(device)
            cam_emb = self.cam_encoder(cam_emb.to(device=device, dtype=x.dtype))
        else:
            freqs_cam = None
        

        f, h, w = grid_sizes.tolist()[0]
        c = self.dim // self.num_heads // 2 
        freqs = self.freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        
        freqs_x = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
                            dim=-1).reshape(f*h*w, 1, -1)
        # if image_latent_input is not None:
        #     f_image_latent_input, h_image_latent_input, w_image_latent_input = image_latent_grid_sizes.tolist()[0]
        #     freqs_image = torch.cat([
        #         freqs[0][100: 100+f_image_latent_input].view(f_image_latent_input, 1, 1, -1).expand(f_image_latent_input, h_image_latent_input, w_image_latent_input, -1),
        #         freqs[1][:h_image_latent_input].view(1, h_image_latent_input, 1, -1).expand(f_image_latent_input, h_image_latent_input, w_image_latent_input, -1),
        #         freqs[2][:w_image_latent_input].view(1, 1, w_image_latent_input, -1).expand(f_image_latent_input, h_image_latent_input, w_image_latent_input, -1)
        #     ],
        #                         dim=-1).reshape(f_image_latent_input*h_image_latent_input*w_image_latent_input, 1, -1)

        # token_length = x.shape[1]
        # x = torch.cat([x,image_latent], dim=1)
        # freqs = torch.cat([freqs_x, freqs_image], dim=0)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            freqs=freqs_x,
            context=context,
            context_lens=context_lens,
            cam_emb=cam_emb,
            freqs_cam=freqs_cam,
            target_seq_len=target_seq_len)

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        # TODO: Tune the number of blocks for feature extraction
        final_x = None 

        if cam_emb is not None or target_seq_len is not None:
            raise ValueError("T2V SP score path requires the baseline unconditioned T2V input")
        sp_total_rows = x.shape[1]
        x = enter_sp(x)
        gan_idx = 0
        for ii, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                # with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, **kwargs,
                        use_reentrant=False,
                    )
            else:
                x = block(x, **kwargs)
  
        # head
        # x = x[:, :token_length]
        x = leave_sp(x, sp_total_rows)
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        return torch.stack(x)[:,:,:token_length]
 
    def unpatchify(self, x, grid_sizes, c=None):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim if c is None else c
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
