import functools
from wan.modules.attention import attention
import math
from wan.modules.model import (
    WanRMSNorm,
    rope_apply,
    rope_apply_given_freqs,
    WanLayerNorm,
    WAN_CROSSATTENTION_CLASSES,
    WanCrossAttentionCondition,
    rope_params,
    MLPProj,
    sinusoidal_embedding_1d
)
from wan.modules.linear_attention import CausalWanLinearSelfAttention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
import torch.nn as nn
import torch
import torch.nn.functional as F
import math
import torch.distributed as dist
import copy
from einops import rearrange

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
except ModuleNotFoundError:
    BlockMask = None
    create_block_mask = None
    flex_attention = None
else:
    flex_attention = torch.compile(
        flex_attention, dynamic=False, mode="max-autotune-no-cudagraphs")
 
class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads, 
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads 
        self.qk_norm = qk_norm
        self.eps = eps
        self.exact_history_policy = "reference_and_target"
        self.fused_projections = False

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        freqs, 
        exact_kv_cache=None,
        kv_size=(0,0),
        ar_cache_mode=False,
        ar_cache_tokens=0,
        ar_cache_phase=None,
        ar_cache_write=True,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2] 
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        def qkv_fn(x): 
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        roped_query = rope_apply_given_freqs(q, freqs).type_as(v)
        roped_key = rope_apply_given_freqs(k, freqs).type_as(v)

        if ar_cache_mode:
            if exact_kv_cache is None:
                raise ValueError("ar_cache_mode requires an exact_kv_cache")
            phase = str(ar_cache_phase)
            tokens = s if phase != "context" else s // 2
            if phase == "context_ref":
                if not ar_cache_write or tokens != s:
                    raise ValueError("context_ref must be a writable ref-only pass")
                out = attention(roped_query, roped_key, v)
                exact_kv_cache["ref_k"][:, :tokens].copy_(roped_key)
                exact_kv_cache["ref_v"][:, :tokens].copy_(v)
            elif phase == "context":
                if not ar_cache_write or s % 2:
                    raise ValueError("context must be a writable [target, ref] pass")
                target_k, ref_k = roped_key[:, :tokens], roped_key[:, tokens:]
                target_v, ref_v = v[:, :tokens], v[:, tokens:]
                out = attention(
                    roped_query,
                    torch.cat([ref_k, target_k], dim=1),
                    torch.cat([ref_v, target_v], dim=1),
                )
                end = int(ar_cache_tokens) + tokens
                exact_kv_cache["target_k"][:, ar_cache_tokens:end].copy_(target_k)
                exact_kv_cache["target_v"][:, ar_cache_tokens:end].copy_(target_v)
                exact_kv_cache["ref_k"][:, ar_cache_tokens:end].copy_(ref_k)
                exact_kv_cache["ref_v"][:, ar_cache_tokens:end].copy_(ref_v)
            elif phase == "predict":
                if ar_cache_write:
                    raise ValueError("predict must not mutate the AR cache")
                history_start = max(0, int(ar_cache_tokens) - tokens)
                ref_start = history_start if ar_cache_tokens > 0 else 0
                keys = [exact_kv_cache["ref_k"][:, ref_start:ref_start + tokens]]
                values = [exact_kv_cache["ref_v"][:, ref_start:ref_start + tokens]]
                if ar_cache_tokens > 0:
                    keys.append(exact_kv_cache["target_k"][:, history_start:ar_cache_tokens])
                    values.append(exact_kv_cache["target_v"][:, history_start:ar_cache_tokens])
                keys.append(roped_key)
                values.append(v)
                out = attention(roped_query, torch.cat(keys, dim=1), torch.cat(values, dim=1))
            else:
                raise ValueError(f"unsupported ar_cache_phase={ar_cache_phase!r}")
            return self.o(out.flatten(2))

        # print("kv_size",kv_size,"len_x",roped_query.shape[1],"roped_key.shape",roped_key.shape)

        if kv_size[1] < 0:
            # Hybrid linear-history prefill runs the whole transformer so that
            # later linear layers see the correct hidden states, but it passes
            # no exact cache on purpose.  Softmax-only layers should therefore
            # attend within the current context without mutating exact history.
            if exact_kv_cache is not None:
                len_x = roped_query.shape[1]
                exact_kv_cache["k"][:, kv_size[0]:kv_size[0]+len_x] = roped_key
                exact_kv_cache["v"][:, kv_size[0]:kv_size[0]+len_x] = v
            x = attention(
                roped_query,
                roped_key,
                v
            )
        else:
            if kv_size[1]==0:
                x = attention(roped_query,roped_key,v)
            else:
                assert exact_kv_cache is not None, "exact_kv_cache must be provided when reading exact prefix"
                x = attention(
                    roped_query,
                    torch.cat([exact_kv_cache["k"][:, kv_size[0]:kv_size[0]+kv_size[1]], roped_key], dim=1),
                    torch.cat([exact_kv_cache["v"][:, kv_size[0]:kv_size[0]+kv_size[1]], v], dim=1)
                )
 
        x = x.flatten(2)
        x = self.o(x)
        return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads, 
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 self_attn_impl='softmax',
                 linear_attn_eps=1e-8,
                 linear_history_ratio=0.0,
                 linear_history_decay_init=0.999,
                 linear_history_gate_init=0.999,
                 linear_history_lag_chunks=0,
                 project_linear_history=True,
                 linear_history_output_gate_init=0.1,
                 linear_memory_impl="deltanet"):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads 
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.self_attn_impl = self_attn_impl
        self.linear_attn_eps = linear_attn_eps
        self.linear_history_ratio = linear_history_ratio
        self.linear_history_decay_init = linear_history_decay_init
        self.linear_history_gate_init = linear_history_gate_init
        self.linear_history_lag_chunks = int(linear_history_lag_chunks)
        self.project_linear_history = bool(project_linear_history)
        self.linear_memory_impl = linear_memory_impl

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        if self_attn_impl == 'linear':
            self.self_attn = CausalWanLinearSelfAttention(
                dim,
                num_heads,
                qk_norm,
                eps,
                linear_eps=linear_attn_eps,
                linear_history_ratio=linear_history_ratio,
                linear_history_decay_init=linear_history_decay_init,
                linear_history_gate_init=linear_history_gate_init,
                linear_history_lag_chunks=linear_history_lag_chunks,
                project_linear_history=project_linear_history,
                linear_history_output_gate_init=linear_history_output_gate_init,
                linear_memory_impl=linear_memory_impl,
            )
        else:
            self.self_attn = CausalWanSelfAttention(dim, num_heads, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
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
        freqs_x,
        linear_freqs_x,
        context,
        context_lens,  
        cam_emb=None,
        freqs_cam=None,
        crossattn_cache=None,
        exact_kv_cache=None,
        linear_kv_cache=None,
        kv_size=(0,0),
        ar_cache_mode=False,
        ar_cache_tokens=0,
        ar_cache_phase=None,
        ar_cache_write=True,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """  

        e = (self.modulation.float() + e.float()).chunk(6, dim=1)

        compute_dtype = self.self_attn.q.weight.dtype
        amp_enabled = x.device.type == "cuda" and compute_dtype in (
            torch.float16,
            torch.bfloat16,
        )

        def projection_autocast():
            return torch.autocast(
                device_type=x.device.type,
                dtype=compute_dtype,
                enabled=amp_enabled,
            )

        attn_input = self.norm1(x.float()) * (1 + e[1]) + e[0]
        with projection_autocast():
            if self.self_attn_impl == 'linear':
                y = self.self_attn(
                    attn_input,
                    seq_lens,
                    freqs_x,
                    exact_kv_cache=exact_kv_cache,
                    linear_kv_cache=linear_kv_cache,
                    kv_size=kv_size,
                    linear_freqs=linear_freqs_x,
                    ar_cache_mode=ar_cache_mode,
                    ar_cache_tokens=ar_cache_tokens,
                    ar_cache_phase=ar_cache_phase,
                    ar_cache_write=ar_cache_write,
                )
            else:
                y = self.self_attn(
                    attn_input,
                    seq_lens,
                    freqs_x,
                    exact_kv_cache=exact_kv_cache,
                    kv_size=kv_size,
                    ar_cache_mode=ar_cache_mode,
                    ar_cache_tokens=ar_cache_tokens,
                    ar_cache_phase=ar_cache_phase,
                    ar_cache_write=ar_cache_write,
                )

        x = x.float() + y.float() * e[2]

        normed_x = self.norm3(x)
        if ar_cache_mode and ar_cache_phase == "context":
            target_tokens = x.shape[1] // 2
            target_normed = normed_x[:, :target_tokens]
            with projection_autocast():
                residual = self.cross_attn(
                    target_normed, context, context_lens, crossattn_cache=crossattn_cache
                )
                if cam_emb is not None and freqs_cam is not None:
                    residual = residual + self.projector(
                        self.cross_attn_cam(
                            target_normed, cam_emb, freqs_x[:target_tokens], freqs_cam
                        )
                    )
            x = torch.cat(
                [x[:, :target_tokens] + residual.float(), x[:, target_tokens:]], dim=1
            )
        else:
            with projection_autocast():
                residual = self.cross_attn(
                    normed_x, context, context_lens, crossattn_cache=crossattn_cache
                )
                if cam_emb is not None and freqs_cam is not None:
                    residual = residual + self.projector(
                        self.cross_attn_cam(normed_x, cam_emb, freqs_x, freqs_cam)
                    )
            x = x + residual.float()
        
        with projection_autocast():
            y = self.ffn(self.norm2(x.float()) * (1 + e[4]) + e[3])
        x = x + y.float() * e[5]

        return x


class CausalHead(nn.Module):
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
            e(Tensor): Shape [B, F, 1, C]
        """
        shift, scale = (self.modulation.float() + e.float().unsqueeze(1)).chunk(2, dim=1)
        compute_dtype = self.head.weight.dtype
        amp_enabled = x.device.type == "cuda" and compute_dtype in (
            torch.float16,
            torch.bfloat16,
        )
        with torch.autocast(
            device_type=x.device.type,
            dtype=compute_dtype,
            enabled=amp_enabled,
        ):
            x = self.head(self.norm(x.float()) * (1 + scale) + shift)
        
        return x


class CausalWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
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
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 self_attn_impl='softmax',
                 causal_memory_impl='kv',
                 linear_attn_eps=1e-8,
                 linear_history_ratio=0.0,
                 linear_history_decay_init=0.999,
                 linear_history_gate_init=0.999,
                 linear_history_lag_chunks=0,
                 softmax_every_n=4,
                 attention_variant='softmax_proj_linear',
                 linear_history_output_gate_init=0.1,
                 linear_memory_impl="deltanet"):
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
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        if attention_variant not in {'softmax_proj_linear', 'hybrid'}:
            raise ValueError(f"unsupported attention_variant={attention_variant!r}")
        if int(softmax_every_n) <= 0:
            raise ValueError(f"softmax_every_n must be positive, got {softmax_every_n}")
        if int(linear_history_lag_chunks) not in (0, 1):
            raise ValueError(
                "linear_history_lag_chunks currently supports only 0 or 1"
            )
        if attention_variant == 'hybrid' and self_attn_impl != 'linear':
            raise ValueError(
                "attention_variant='hybrid' requires self_attn_impl='linear'"
            )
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
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.self_attn_impl = self_attn_impl
        self.causal_memory_impl = causal_memory_impl
        self.linear_attn_eps = linear_attn_eps
        self.linear_history_ratio = linear_history_ratio
        self.linear_history_decay_init = linear_history_decay_init
        self.linear_history_gate_init = linear_history_gate_init
        self.linear_history_lag_chunks = int(linear_history_lag_chunks)
        self.linear_history_output_gate_init = float(linear_history_output_gate_init)
        if linear_memory_impl not in {"deltanet", "ttt"}:
            raise ValueError(f"unsupported linear_memory_impl={linear_memory_impl!r}")
        self.linear_memory_impl = linear_memory_impl
        self.softmax_every_n = int(softmax_every_n)
        self.attention_variant = attention_variant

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
        blocks = []
        for layer_index in range(num_layers):
            if attention_variant == 'hybrid':
                block_attn_impl = (
                    'softmax'
                    if (layer_index + 1) % self.softmax_every_n == 0
                    else 'linear'
                )
                project_linear_history = False
            else:
                block_attn_impl = self_attn_impl
                project_linear_history = True
            blocks.append(
                CausalWanAttentionBlock(
                    cross_attn_type,
                    dim,
                    ffn_dim,
                    num_heads,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                    self_attn_impl=block_attn_impl,
                    linear_attn_eps=linear_attn_eps,
                    linear_history_ratio=linear_history_ratio,
                    linear_history_decay_init=linear_history_decay_init,
                    linear_history_gate_init=linear_history_gate_init,
                    linear_history_lag_chunks=linear_history_lag_chunks,
                    project_linear_history=project_linear_history,
                    linear_history_output_gate_init=linear_history_output_gate_init,
                    linear_memory_impl=linear_memory_impl,
                )
            )
        self.blocks = nn.ModuleList(blocks)

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        
        self.gradient_checkpointing = False
 
    

    def get_transformer_module(self):
        return {type(self.blocks[0])}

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

    def _set_gradient_checkpointing(self, value=False):
        self.gradient_checkpointing = value

    @staticmethod
    def _linear_fp32(layer, x):
        return F.linear(
            x.float(),
            layer.weight.float(),
            layer.bias.float() if layer.bias is not None else None,
        )

    def _time_condition_fp32(self, t):
        position = sinusoidal_embedding_1d(self.freq_dim, t[:, 0]).float()
        hidden = self._linear_fp32(self.time_embedding[0], position)
        hidden = F.silu(hidden)
        hidden = self._linear_fp32(self.time_embedding[2], hidden)
        projected = F.silu(hidden)
        projected = self._linear_fp32(self.time_projection[1], projected)
        return hidden, projected.unflatten(1, (6, self.dim))
 
    def forward(
        self,
        x,
        t,
        context,
        seq_len, 
        y=None,
        exact_kv_cache: dict = None,
        linear_kv_cache: dict = None,
        crossattn_cache: dict = None, 
        kv_size=(0,0),
        image_latent_input: torch.Tensor = None,
        render_latent_input: torch.Tensor = None,
        cam_emb: torch.Tensor = None,
        freqs_offset: int = 0,
        linear_freqs_offset: int = None,
        reference_latent_input: torch.Tensor = None,
        ar_cache_mode: bool = False,
        ar_cache_tokens: int = 0,
        ar_cache_phase: str = None,
        ar_cache_write: bool = True,
        camera_freqs_offset: int = None,
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding 
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        # params
        device = self.patch_embedding.weight.device
        if hasattr(self, 'freqs'):
            if self.freqs.device != device:
                self.freqs = self.freqs.to(device)
            if self.freqs_1d.device != device:
                self.freqs_1d = self.freqs_1d.to(device)
        else:
            self.init_freqs(device)

        f, h, w = x.shape[2:]
        h = h//2
        w = w//2  

        c = self.dim // self.num_heads // 2
        freqs = self.freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

        if linear_freqs_offset is None:
            linear_freqs_offset = freqs_offset

        if ar_cache_mode:
            if ar_cache_phase == "context_ref":
                soft_positions = torch.arange(f, device=device)
                linear_positions = soft_positions
            elif ar_cache_phase == "context":
                if reference_latent_input is None:
                    raise ValueError("AR context requires reference_latent_input")
                soft_positions = torch.cat([
                    torch.arange(f, device=device) + f,
                    torch.arange(f, device=device),
                ])
                linear_positions = torch.cat([
                    torch.arange(f, device=device) + max(0, int(freqs_offset) - f),
                    torch.arange(f, device=device),
                ])
            elif ar_cache_phase == "predict":
                soft_positions = torch.arange(f, device=device) + 2 * f
                linear_positions = torch.arange(f, device=device) + int(freqs_offset)
            else:
                raise ValueError(f"unsupported ar_cache_phase={ar_cache_phase!r}")
        else:
            soft_positions = torch.arange(f, device=device) + int(freqs_offset)
            linear_positions = torch.arange(f, device=device) + int(linear_freqs_offset)

        rope_frames = int(soft_positions.numel())
        # freqs_x is used by the exact softmax path. linear_freqs_x is used by
        # the compressed history path, whose temporal positions can grow globally.
        freqs_x = torch.cat([
            freqs[0].index_select(0, soft_positions).view(rope_frames, 1, 1, -1).expand(rope_frames, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(rope_frames, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(rope_frames, h, w, -1)
        ], dim=-1).reshape(rope_frames*h*w, 1, -1)
        linear_freqs_x = torch.cat([
            freqs[0].index_select(0, linear_positions).view(rope_frames, 1, 1, -1).expand(rope_frames, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(rope_frames, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(rope_frames, h, w, -1)
        ], dim=-1).reshape(rope_frames*h*w, 1, -1)

        expected_channels = self.patch_embedding.in_channels
        if render_latent_input is not None and x.shape[1] < expected_channels:
            x = torch.cat([x, render_latent_input], dim=1)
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
        target_token_count = x[0].shape[1]
        if reference_latent_input is not None:
            if reference_latent_input.shape[2:] != (f, h * 2, w * 2):
                raise ValueError("reference and target latent T/H/W must match")
            expected_channels = self.patch_embedding.in_channels
            if reference_latent_input.shape[1] < expected_channels:
                pad_shape = list(reference_latent_input.shape)
                pad_shape[1] = expected_channels - reference_latent_input.shape[1]
                reference_latent_input = torch.cat(
                    [reference_latent_input, reference_latent_input.new_zeros(pad_shape)], dim=1
                )
            reference_x = [self.patch_embedding(u.unsqueeze(0)) for u in reference_latent_input]
            reference_x = [u.flatten(2).transpose(1, 2) for u in reference_x]
            x = [torch.cat([target_u, ref_u], dim=1) for target_u, ref_u in zip(x, reference_x)]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat(x)

        # e [1,1536] e0[1,6,1536]
        e, e0 = self._time_condition_fp32(t)
        
        context = self.text_embedding(torch.stack([torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]))

        if cam_emb is not None:
            if cam_emb.ndim == 4:
                cam_emb = rearrange(cam_emb[:, :, :3], 'b t h w -> b t (h w)')
            elif cam_emb.ndim != 3:
                raise ValueError(f"cam_emb must be [B,T,12] or [B,T,4,4], got {tuple(cam_emb.shape)}")
            if cam_emb.shape[-1] != 12:
                raise ValueError(f"pose12 cam_emb must have dim 12, got {tuple(cam_emb.shape)}")
            cam_frames = cam_emb.shape[1]
            camera_freqs_offset = int(freqs_offset if camera_freqs_offset is None else camera_freqs_offset)
            cam_freqs_stop = camera_freqs_offset + cam_frames
            if cam_freqs_stop > self.freqs_1d.shape[0]:
                raise ValueError(
                    f"camera RoPE range [{freqs_offset}, {cam_freqs_stop}) exceeds "
                    f"precomputed freqs_1d length {self.freqs_1d.shape[0]}"
                )
            freqs_cam = self.freqs_1d[camera_freqs_offset:cam_freqs_stop].view(cam_frames, 1, -1).to(device)
            cam_emb = self.cam_encoder(cam_emb.to(device=device, dtype=x.dtype))
        else:
            freqs_cam = None

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            freqs_x = freqs_x,
            linear_freqs_x=linear_freqs_x,
            context=context,
            context_lens=None, 
            cam_emb=cam_emb,
            freqs_cam=freqs_cam,
            kv_size=kv_size,
            ar_cache_mode=ar_cache_mode,
            ar_cache_tokens=int(ar_cache_tokens),
            ar_cache_phase=ar_cache_phase,
            ar_cache_write=bool(ar_cache_write),
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        # The history-write pass mutates linear_kv_cache. Do not checkpoint it:
        # checkpoint recomputation would see already-updated cache tensors and
        # can produce different saved-tensor metadata during backward.
        checkpoint_blocks = torch.is_grad_enabled() and self.gradient_checkpointing
        checkpoint_blocks = checkpoint_blocks and not (linear_kv_cache is not None and kv_size[1] < 0)

        for block_index, block in enumerate(self.blocks):
            kwargs['exact_kv_cache'] = exact_kv_cache[block_index] if exact_kv_cache is not None else None
            kwargs['linear_kv_cache'] = linear_kv_cache[block_index] if linear_kv_cache is not None else None
            if checkpoint_blocks:
                x= torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x= block(x, **kwargs)

        if reference_latent_input is not None:
            x = x[:, :target_token_count]
        x = self.head(x, e)
        x = self.unpatchify(x, grid_sizes)

        return torch.stack(x)

    def unpatchify(self, x, grid_sizes):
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

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out
