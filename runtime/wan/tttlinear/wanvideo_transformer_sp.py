# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple, Union, List

import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from diffusers.utils import (
    USE_PEFT_BACKEND,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)
from .wanvideo_module import (
    get_1d_rotary_pos_embed,
    WanPatchEmbed,
    WanRotaryPosEmbed,
    WanTimeTextImageEmbedding,
)

from .wanvideo_module_sp import WanTransformerBlock
from utils.sequence_parallel import get_sp, enter_sp, leave_sp

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

class WanTransformer3DModel(
    ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin
):
    r"""
    A Transformer model for video-like data used in the Wan model.

    Args:
        patch_size (`Tuple[int]`, defaults to `(1, 2, 2)`):
            3D patch dimensions for video embedding (t_patch, h_patch, w_patch).
        num_attention_heads (`int`, defaults to `40`):
            Fixed length for text embeddings.
        attention_head_dim (`int`, defaults to `128`):
            The number of channels in each head.
        in_channels (`int`, defaults to `16`):
            The number of channels in the input.
        out_channels (`int`, defaults to `16`):
            The number of channels in the output.
        text_dim (`int`, defaults to `512`):
            Input dimension for text embeddings.
        freq_dim (`int`, defaults to `256`):
            Dimension for sinusoidal time embeddings.
        ffn_dim (`int`, defaults to `13824`):
            Intermediate dimension in feed-forward network.
        num_layers (`int`, defaults to `40`):
            The number of layers of transformer blocks to use.
        window_size (`Tuple[int]`, defaults to `(-1, -1)`):
            Window size for local attention (-1 indicates global attention).
        cross_attn_norm (`bool`, defaults to `True`):
            Enable cross-attention normalization.
        qk_norm (`bool`, defaults to `True`):
            Enable query/key normalization.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        add_img_emb (`bool`, defaults to `False`):
            Whether to use img_emb.
        added_kv_proj_dim (`int`, *optional*, defaults to `None`):
            The number of channels to use for the added key and value projections. If `None`, no projection is used.
    """

    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", "scale_shift_table", "norm1", "norm2", "norm3"]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
        self_attn_impl: str = "hybrid_ttt_linear",
        ttt_norm_eps: float = 1e-8,
        ttt_history_ratio: float = 1.0,
        ttt_output_gate_init: float = 0.1,
        ttt_output_gate_floor: float = 0.05,
        ttt_base_lr: float = 1.0,
        ttt_mini_batch_size: int = 16,
        ttt_scan_checkpoint_group_size: int = 4,
        ttt_q_rope_mode: int = 1,
        use_ref_target_type_embedding: bool = False,
        softmax_every_n: int = 4,
        attention_variant: str = "hybrid",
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
        softmax_history_frames: int = 6,
        ttt_memory_enabled: bool = True,
        retrieval_enabled: bool = True,
    ) -> None:
        super().__init__()
        if self_attn_impl not in {"hybrid_ttt_linear", "hybrid_ttt_mlp"}:
            raise ValueError(
                "This workspace expects self_attn_impl='hybrid_ttt_linear' or "
                "'hybrid_ttt_mlp', "
                f"got {self_attn_impl!r}"
            )
        if ttt_update_granularity not in ("token", "frame"):
            raise ValueError("ttt_update_granularity must be token or frame")
        if ttt_update_granularity == "frame" and self_attn_impl != "hybrid_ttt_mlp":
            raise ValueError("Frame TTT updates require hybrid_ttt_mlp")
        if (
            ttt_backward_enabled or ttt_k_conv_enabled
        ) and self_attn_impl != "hybrid_ttt_mlp":
            raise ValueError("Sana augmentation requires hybrid_ttt_mlp")
        if softmax_every_n <= 0:
            raise ValueError(f"softmax_every_n must be positive, got {softmax_every_n}")
        if attention_variant != "hybrid":
            raise ValueError(f"unsupported attention_variant={attention_variant!r}")
        if int(ttt_q_rope_mode) not in (1, 2):
            raise ValueError(
                f"ttt_q_rope_mode must be 1 (global target) or 2 (Softmax-aligned), "
                f"got {ttt_q_rope_mode!r}"
            )
        self.ttt_q_rope_mode = int(ttt_q_rope_mode)
        if softmax_history_frames not in (3, 6):
            raise ValueError("softmax_history_frames must be 3 or 6 (including last)")
        self.softmax_history_frames = int(softmax_history_frames)
        if (ttt_reconstruction_key != "pre_camera" or softmax_history_camera
                or ttt_fusion_mode != "query" or softmax_history_frames != 6) and not ttt_query_conditioning:
            raise ValueError("These ablations require the all-layer TTT/exact-history architecture")
        if ttt_query_conditioning and (self_attn_impl != "hybrid_ttt_mlp" or self.ttt_q_rope_mode != 1):
            raise ValueError("TTT query conditioning requires TTT-MLP and global TTT RoPE (mode 1)")

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)
        self.ref_target_type_embedding = (
            nn.Embedding(2, inner_dim) if use_ref_target_type_embedding else None
        )
        if self.ref_target_type_embedding is not None:
            nn.init.zeros_(self.ref_target_type_embedding.weight)

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim,
                    ffn_dim,
                    num_attention_heads,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                    added_kv_proj_dim,
                    ttt_norm_eps=ttt_norm_eps,
                    ttt_history_ratio=ttt_history_ratio,
                    ttt_output_gate_init=ttt_output_gate_init,
                    ttt_output_gate_floor=ttt_output_gate_floor,
                    ttt_base_lr=ttt_base_lr,
                    ttt_mini_batch_size=ttt_mini_batch_size,
                    ttt_update_granularity=ttt_update_granularity,
                    ttt_scan_checkpoint_group_size=ttt_scan_checkpoint_group_size,
                    ttt_backward_enabled=ttt_backward_enabled,
                    ttt_k_conv_enabled=ttt_k_conv_enabled,
                    ttt_backward_gate_init=ttt_backward_gate_init,
                    temporal_ffn_enabled=temporal_ffn_enabled,
                    ttt_query_conditioning=ttt_query_conditioning,
                    ttt_camera_mode=ttt_camera_mode,
                    ttt_reconstruction_key=ttt_reconstruction_key,
                    softmax_history_camera=softmax_history_camera,
                    ttt_fusion_mode=ttt_fusion_mode,
                    ttt_query_gate_init=ttt_query_gate_init,
                    attention_mode=(
                        "softmax" if not ttt_query_conditioning and (layer_idx + 1) % softmax_every_n == 0
                        else ("ttt_mlp" if self_attn_impl == "hybrid_ttt_mlp" else "ttt_linear")
                    ),
                )
                for layer_idx in range(num_layers)
            ]
        )

        # Keep parameter initialization/export identical; disabled TTT parameters
        # are dormant and receive no gradients. No TTT computation is executed.
        if not ttt_memory_enabled and not ttt_query_conditioning:
            raise ValueError("Memory ablation requires the all-layer exact-cache path")
        for block in self.blocks:
            block.attn1.ttt_memory_enabled = bool(ttt_memory_enabled)
            block.attn1.retrieval_enabled = bool(retrieval_enabled)

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)

        self.gradient_checkpointing = False
 
 

    def _full_attention_position_ids(self, frames, split_frame, device):
        frame_ids = torch.arange(frames, device=device)
        ttt_q = frame_ids.clone()
        if self.ttt_q_rope_mode == 2:
            ttt_q[split_frame:] += frames
        return {
            "ref_soft": frame_ids,
            "target_soft": frame_ids + frames,
            "target_ttt_q": ttt_q,
            "target_ttt_k": frame_ids,
        }

    def _ar_attention_position_ids(self, frames, phase, freqs_offset, device):
        """Softmax slots: ref | related | previous | current; TTT stays global."""
        frame_ids = torch.arange(frames, device=device)
        if phase == "context":
            return {
                "ref_soft": frame_ids,
                "target_soft": frame_ids + 2 * frames - (6 - self.softmax_history_frames),
                "target_ttt": frame_ids + max(0, int(freqs_offset) - frames),
            }
        if phase == "context_target":
            return {"soft": frame_ids + 2 * frames - (6 - self.softmax_history_frames),
                    "ttt": frame_ids + max(0, int(freqs_offset) - frames)}
        if phase == "context_related":
            # Fixed capacity, even with short history: related follows reference.
            if not 1 <= frames <= self.softmax_history_frames - 1:
                raise ValueError("Retrieved frame count exceeds the configured history budget")
            return {"soft": frame_ids + 3, "ttt": frame_ids + 3}
        if phase == "context_ref":
            return {"soft": frame_ids, "ttt": frame_ids}
        if phase != "predict":
            raise ValueError(f"unsupported AR RoPE phase {phase!r}")
        # Always reserve the related-history slot, even when retrieval misses.
        soft = frame_ids + 3 * frames - (6 - self.softmax_history_frames)
        ttt = frame_ids + int(freqs_offset) if self.ttt_q_rope_mode == 1 else soft
        return {"soft": soft, "ttt": ttt}

    def shift_rope(
        self,hidden_states,f_shift=0
    ):  
        def generate_freq(freqs_cos,freqs_sin,f,h,w,start_f=0):
            freqs_cos_f = freqs_cos[0][start_f:start_f+f].view(f, 1, 1, -1).expand(f, h, w, -1)
            freqs_cos_h = freqs_cos[1][:h].view(1, h, 1, -1).expand(f, h, w, -1)
            freqs_cos_w = freqs_cos[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
            
            freqs_sin_f = freqs_sin[0][start_f:start_f+f].view(f, 1, 1, -1).expand(f, h, w, -1)
            freqs_sin_h = freqs_sin[1][:h].view(1, h, 1, -1).expand(f, h, w, -1)
            freqs_sin_w = freqs_sin[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)

            freqs_cos = torch.cat([freqs_cos_f, freqs_cos_h, freqs_cos_w], dim=-1).reshape(1, f * h * w, 1, -1)
            freqs_sin = torch.cat([freqs_sin_f, freqs_sin_h, freqs_sin_w], dim=-1).reshape(1, f * h * w, 1, -1)
            return freqs_cos,freqs_sin

        split_sizes = [
            self.rope.attention_head_dim - 2 * (self.rope.attention_head_dim // 3),
            self.rope.attention_head_dim // 3,
            self.rope.attention_head_dim // 3,
        ]

        freqs_cos = self.rope.freqs_cos.split(split_sizes, dim=1)
        freqs_sin = self.rope.freqs_sin.split(split_sizes, dim=1)

        b,c,f,h,w = hidden_states.shape
        p_t, p_h, p_w = self.rope.patch_size
        f, h, w = f // p_t, h // p_h, w // p_w
 
        return generate_freq(freqs_cos,freqs_sin,f,h,w,f_shift)

    def indexed_rope(self, hidden_states, temporal_positions):
        """Build 3D RoPE using arbitrary temporal indices and normal spatial indices."""
        _, _, frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.rope.patch_size
        frames, height, width = frames // p_t, height // p_h, width // p_w
        positions = torch.as_tensor(
            temporal_positions, device=hidden_states.device, dtype=torch.long
        )
        if positions.numel() != frames:
            raise ValueError(f"expected {frames} temporal positions, got {positions.numel()}")
        if positions.numel() and (positions.min() < 0 or positions.max() >= self.rope.max_seq_len):
            raise ValueError(
                f"temporal RoPE positions [{int(positions.min())}, {int(positions.max())}] "
                f"exceed [0, {self.rope.max_seq_len})"
            )

        split_sizes = [
            self.rope.attention_head_dim - 2 * (self.rope.attention_head_dim // 3),
            self.rope.attention_head_dim // 3,
            self.rope.attention_head_dim // 3,
        ]
        cos_parts = self.rope.freqs_cos.split(split_sizes, dim=1)
        sin_parts = self.rope.freqs_sin.split(split_sizes, dim=1)

        def build(parts):
            temporal = parts[0].index_select(0, positions).view(frames, 1, 1, -1)
            temporal = temporal.expand(frames, height, width, -1)
            vertical = parts[1][:height].view(1, height, 1, -1).expand(frames, height, width, -1)
            horizontal = parts[2][:width].view(1, 1, width, -1).expand(frames, height, width, -1)
            return torch.cat([temporal, vertical, horizontal], dim=-1).reshape(
                1, frames * height * width, 1, -1
            )

        return build(cos_parts), build(sin_parts)

    
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor, 
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        kv_cache: Optional[List[torch.Tensor]] = None,
        kv_size: int = 0,
        cam_emb: Optional[torch.Tensor] = None,
        freqs_offset: int = 0,
        target_token_length: Optional[int] = None,
        reference_hidden_states: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
        split_chunk: Optional[int] = None,
        camera_target_start_frame: int = 0,
        cache_mode: bool = False,
        cache_write: bool = True,
        cache_phase: Optional[str] = None,
        differentiable_ttt_write: bool = False,
        has_reference: bool = True,
        **kwargs,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:

        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w
        camera_target_start_frame = int(camera_target_start_frame)
        if not 0 <= camera_target_start_frame <= post_patch_num_frames:
            raise ValueError(
                f"camera_target_start_frame={camera_target_start_frame} is outside target "
                f"frame range [0, {post_patch_num_frames}]"
            )
        camera_target_start_token = (
            camera_target_start_frame * post_patch_height * post_patch_width
        )

        self.rope.init_freqs(device=hidden_states.device)
        camera_rope_positions = None
 
        if reference_hidden_states is not None:
            if reference_hidden_states.shape[0] != batch_size:
                raise ValueError("target and reference batch sizes must match")
            if reference_hidden_states.shape[2:] != hidden_states.shape[2:]:
                raise ValueError(
                    "chunk training requires target/reference to have equal T/H/W, got "
                    f"{tuple(hidden_states.shape)} and {tuple(reference_hidden_states.shape)}"
                )
            if chunk_size is None:
                raise ValueError("reference_hidden_states requires chunk_size")
            frames = post_patch_num_frames
            if cache_mode:
                if cache_phase not in (None, "context"):
                    raise ValueError(
                        "reference_hidden_states is only valid for an AR context commit"
                    )
                # AR context uses [ref_i, previous_target] on the fixed local axis.
                positions = self._ar_attention_position_ids(
                    frames, "context", freqs_offset, hidden_states.device
                )
                soft_target = self.indexed_rope(hidden_states, positions["target_soft"])
                soft_ref = self.indexed_rope(reference_hidden_states, positions["ref_soft"])
                ttt_key_target = self.indexed_rope(
                    hidden_states, positions["target_ttt"]
                )
                rotary_emb = {
                    "softmax": tuple(
                        torch.cat([target_part, ref_part], dim=1)
                        for target_part, ref_part in zip(soft_target, soft_ref)
                    ),
                    "ttt_q": tuple(torch.cat([target_part, ref_part], dim=1)
                                      for target_part, ref_part in zip(ttt_key_target, soft_ref)),
                    "ttt_k": tuple(
                        torch.cat([target_part, ref_part], dim=1)
                        for target_part, ref_part in zip(ttt_key_target, soft_ref)
                    ),
                    # RT follows the noise Softmax target axis, not linear RoPE.
                    "camera_target": soft_target,
                }
                camera_rope_positions = positions["target_soft"]
            else:
                if split_chunk is None:
                    raise ValueError("full chunk training requires split_chunk")
                split_frame = int(split_chunk) * int(chunk_size)
                if not 0 <= split_frame < frames:
                    raise ValueError(f"invalid split frame {split_frame} for {frames} frames")
                positions = self._full_attention_position_ids(
                    frames, split_frame, hidden_states.device
                )
                # Physical storage remains [target, ref], while the Softmax RoPE
                # axis is ref-first: [ref 0..N, target 0..N].
                ref_soft = self.indexed_rope(reference_hidden_states, positions["ref_soft"])
                target_soft = self.indexed_rope(hidden_states, positions["target_soft"])
                target_ttt_q = self.indexed_rope(
                    hidden_states, positions["target_ttt_q"]
                )
                target_ttt_k = self.indexed_rope(hidden_states, positions["target_ttt_k"])
                rotary_emb = {
                    "softmax": tuple(
                        torch.cat([target_part, ref_part], dim=1)
                        for target_part, ref_part in zip(target_soft, ref_soft)
                    ),
                    "ttt_q": tuple(
                        torch.cat([target_part, ref_part], dim=1)
                        for target_part, ref_part in zip(target_ttt_q, ref_soft)
                    ),
                    "ttt_k": tuple(
                        torch.cat([target_part, ref_part], dim=1)
                        for target_part, ref_part in zip(target_ttt_k, ref_soft)
                    ),
                    # RT follows the noise Softmax target axis, not linear RoPE.
                    "camera_target": target_soft,
                }
                camera_rope_positions = positions["target_soft"][split_frame:]
        elif cache_mode:
            if cache_phase not in {"context_ref", "context_related", "context_target", "predict"}:
                raise ValueError(
                    "cache_mode without reference_hidden_states requires "
                    "cache_phase=context_ref, context_related, context_target, or predict"
                )
            positions = self._ar_attention_position_ids(
                post_patch_num_frames, cache_phase, freqs_offset, hidden_states.device
            )
            soft_rope = self.indexed_rope(hidden_states, positions["soft"])
            ttt_rope = self.indexed_rope(hidden_states, positions["ttt"])
            rotary_emb = {
                "softmax": soft_rope,
                "ttt_q": ttt_rope,
                "ttt_k": ttt_rope,
                # RT follows the noise Softmax axis in AR as well.
                "camera_target": soft_rope,
            }
            camera_rope_positions = positions["soft"]
        elif kv_size <= 0:
            rotary_emb = self.rope(hidden_states)
            camera_rope_positions = torch.arange(
                post_patch_num_frames, device=hidden_states.device
            )
        else:
            rotary_emb = self.shift_rope(hidden_states, int(freqs_offset)) 
            camera_rope_positions = torch.arange(
                post_patch_num_frames, device=hidden_states.device
            ) + int(freqs_offset)

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        token_length = hidden_states.shape[1]
        chunk_attention_layout = None
        chunk_cache_layout = None
        if reference_hidden_states is not None:
            reference_hidden_states = self.patch_embedding(reference_hidden_states)
            reference_hidden_states = reference_hidden_states.flatten(2).transpose(1, 2)
            if self.ref_target_type_embedding is not None:
                target_type = self.ref_target_type_embedding.weight[0].to(hidden_states.dtype)
                ref_type = self.ref_target_type_embedding.weight[1].to(reference_hidden_states.dtype)
                hidden_states = hidden_states + target_type
                reference_hidden_states = reference_hidden_states + ref_type
            hidden_states = torch.cat([hidden_states, reference_hidden_states], dim=1)
            if not cache_mode:
                if chunk_size is None or split_chunk is None:
                    raise ValueError("reference_hidden_states requires chunk_size and split_chunk")
                spatial_tokens = post_patch_height * post_patch_width
                chunk_attention_layout = {
                    "target_tokens": token_length,
                    "chunk_tokens": int(chunk_size) * spatial_tokens,
                    "split_chunk": int(split_chunk),
                }
                if timestep.ndim == 2:
                    if timestep.shape[1] != post_patch_num_frames:
                        raise ValueError("full chunk training needs one timestep per latent frame")
                    num_chunks = post_patch_num_frames // int(chunk_size)
                    chunk_timesteps = timestep.reshape(
                        batch_size, num_chunks, int(chunk_size)
                    )
                    chunk_attention_layout["clean_chunk_mask"] = (
                        chunk_timesteps == 0
                    ).all(dim=-1)
        if cache_mode:
            if cache_phase is None:
                cache_phase = "context" if reference_hidden_states is not None else "predict"
            chunk_cache_layout = {
                "phase": cache_phase,
                "spatial_tokens": post_patch_height * post_patch_width,
                "has_reference": bool(has_reference),
                "target_tokens": (
                    token_length if cache_phase not in {"context_ref", "context_related"} else 0
                ),
                "related_tokens": token_length if cache_phase == "context_related" else 0,
                "differentiable_ttt_write": bool(differentiable_ttt_write),
                "ref_tokens": (
                    reference_hidden_states.shape[1]
                    if reference_hidden_states is not None
                    else (token_length if cache_phase == "context_ref" else 0)
                ),
            }
        if target_token_length is None:
            target_token_length = token_length

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.ndim == 2:
            if timestep.shape[1] != post_patch_num_frames:
                raise ValueError(
                    f"expected one timestep per latent frame ({post_patch_num_frames}), "
                    f"got {tuple(timestep.shape)}"
                )
            timestep = timestep.repeat_interleave(
                post_patch_height * post_patch_width, dim=1
            )
            if reference_hidden_states is not None:
                timestep = torch.cat([timestep, torch.zeros_like(timestep)], dim=1)
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states,_ = self.condition_embedder(
            timestep, encoder_hidden_states, None, timestep_seq_len=ts_seq_len
        )
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            temb = temb.reshape(batch_size, ts_seq_len, -1)
            timestep_proj = timestep_proj.reshape(batch_size, ts_seq_len, 6, -1)
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if ts_seq_len is not None and getattr(self, '_compact_time_active', False):
            # Full-shape FP32 results were checked equal across all tokens.
            # Broadcast the same values instead of carrying repeated rows.
            temb = temb[:, :1]
            timestep_proj = timestep_proj[:, 0]

        # Only QK memory writes retain historical camera; exact clean attention ignores it.
        memory_camera_write = (self.config.ttt_query_conditioning
            and self.config.ttt_camera_mode == "qk"
            and cache_phase in ("context", "context_target"))
        history_camera_write = (self.config.softmax_history_camera
            and cache_phase in ("context", "context_target", "context_related"))
        if cache_mode and cache_phase != "predict" and not (memory_camera_write or history_camera_write):
            cam_emb = None
        if cam_emb is not None:
            if cam_emb.ndim != 3 or cam_emb.shape[-1] != 48:
                raise ValueError(f"ScopeRT cam_emb must be [B,F,48], got {tuple(cam_emb.shape)}")
            cam_emb = cam_emb.to(device=hidden_states.device, dtype=hidden_states.dtype)
        freqs_cam = None  # ScopeRT is injected after the existing Q/K RoPE.

        # Keep full-sequence embedding/output semantics, shard only transformer rows.
        sp_context = get_sp()
        sp_total_rows = hidden_states.shape[1]
        hidden_states = enter_sp(hidden_states, sp_context)
        if timestep_proj.ndim == 4:
            timestep_proj = timestep_proj[:, sp_context.rank::sp_context.size]
        # 4. Transformer blocks
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            has_ttt_history_cache = kv_cache is not None and any(
                isinstance(cache, Mapping)
                and (
                    cache.get("_ttt_initialized", False)
                )
                for cache in kv_cache
            )
            if kv_cache is not None and not has_ttt_history_cache:
                has_ttt_history_cache = any(
                    getattr(getattr(block, "attn1", None), "enable_ttt_history", False)
                    for block in self.blocks
                )
            checkpoint_blocks = torch.is_grad_enabled() and self.gradient_checkpointing
            checkpoint_context = (checkpoint_blocks and has_ttt_history_cache and cache_write
                                  and bool(getattr(self, 'context_checkpointing', False)))
            # Ordinary context writes mutate live cache and cannot be replayed.
            # The functional path below recomputes against a private old cache,
            # then commits the returned state once outside the checkpoint.
            # Prediction reads the prepared cache with cache_write=False.
            checkpoint_blocks = checkpoint_blocks and not (has_ttt_history_cache and cache_write)
            if checkpoint_context:
                for index, block in enumerate(self.blocks):
                    hidden_states, updated_cache = block(
                        hidden_states, encoder_hidden_states, timestep_proj,
                        rotary_emb, kv_cache[index], kv_size, cam_emb, freqs_cam,
                        target_token_length, camera_target_start_token,
                        chunk_attention_layout, cache_write, token_length,
                        cache_mode, chunk_cache_layout, functional_context=True,
                    )
                    kv_cache[index].clear()
                    kv_cache[index].update(updated_cache)
            elif checkpoint_blocks:
                for index, block in enumerate(self.blocks):
                    # Retrieved history traverses every block to populate detached
                    # exact K/V without reading or updating recurrent TTT state.
                    kv_cache_block = kv_cache[index] if kv_cache is not None else None
                    # Checkpoint only selected prediction blocks; context writes
                    # retain the existing cache-mutation exclusion above.
                    every = getattr(self, "gradient_checkpointing_every_n", 1)
                    block_forward = (self._gradient_checkpointing_func
                                     if index % every == 0 else _direct_block_forward)
                    hidden_states = block_forward(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        timestep_proj,
                        rotary_emb,
                        kv_cache_block,
                        kv_size,
                        cam_emb,
                        freqs_cam,
                        target_token_length,
                        camera_target_start_token,
                        chunk_attention_layout,
                        cache_write,
                        token_length,
                        cache_mode,
                        chunk_cache_layout,
                    )
            elif getattr(self, '_inference_graph_runner', None) is not None and cache_mode:
                hidden_states = self._inference_graph_runner(
                    hidden_states, encoder_hidden_states, timestep_proj, rotary_emb,
                    kv_cache, kv_size, cam_emb, freqs_cam, target_token_length,
                    camera_target_start_token, chunk_attention_layout, cache_write,
                    token_length, cache_mode, chunk_cache_layout)
            else:
                for index, block in enumerate(self.blocks):
                    # Retrieved history traverses every block to populate detached
                    # exact K/V without reading or updating recurrent TTT state.
                    kv_cache_block = kv_cache[index] if kv_cache is not None else None
                    hidden_states = block(
                        hidden_states,
                        encoder_hidden_states,
                        timestep_proj,
                        rotary_emb,
                        kv_cache_block,
                        kv_size,
                        cam_emb,
                        freqs_cam,
                        target_token_length,
                        camera_target_start_token,
                        chunk_attention_layout,
                        cache_write,
                        token_length,
                        cache_mode,
                        chunk_cache_layout,
                    )
        
        if cache_mode and cache_write and not torch.is_grad_enabled() and getattr(self, '_context_cache_only', False):
            # The inference caller consumes only cache effects for clean context.
            assert not return_dict
            return (None,)
        hidden_states = leave_sp(hidden_states, sp_total_rows, sp_context)
        hidden_states = hidden_states[:, :token_length]


        # 5. Output norm, projection & unpatchify
        with torch.amp.autocast('cuda', dtype=torch.float32):
            if temb.ndim == 3:
                temb = temb[:, :token_length]
                shift, scale = (self.scale_shift_table.unsqueeze(0) + temb.unsqueeze(2)).chunk(2, dim=2)
                shift = shift.squeeze(2)
                scale = scale.squeeze(2)
            else:
                shift, scale = (self.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)

            shift = shift.to(hidden_states.device)
            scale = scale.to(hidden_states.device)

            hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift)
            hidden_states = self.proj_out(hidden_states)
        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)


        if USE_PEFT_BACKEND: 
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)

    def set_in_channels(self, in_channels: int, new_channel_init_mode: str = "zero"):
        # new_channel_init_mode selected from 'zero', 'copy', 'random'
        if self.config.in_channels == in_channels:
            return self
        self.config.in_channels = in_channels
        ori_in_channels = self.patch_embedding.weight.shape[1]
        inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        p_t, p_h, p_w = self.config.patch_size
        assert p_h == p_w
        conv3d_patch = (p_t, p_h, p_w)
        new_patchfy_proj = nn.Conv3d(
            in_channels, inner_dim, kernel_size=conv3d_patch, stride=conv3d_patch
        )
        new_patchfy_proj.bias.data[:] = self.patch_embedding.bias[:]
        if in_channels <= ori_in_channels:
            new_patchfy_proj.weight.data[:] = self.patch_embedding.weight[
                :, :in_channels
            ]
        if in_channels > ori_in_channels:
            for i in range(0, in_channels, ori_in_channels):
                copy_channel = min(in_channels - i, ori_in_channels)
                if i == 0 or new_channel_init_mode == "copy":
                    new_patchfy_proj.weight.data[:, i : i + ori_in_channels] = (
                        self.patch_embedding.weight[:, :copy_channel]
                    )
                else:
                    if new_channel_init_mode == "zero":
                        new_patchfy_proj.weight.data[:, i : i + ori_in_channels] = (
                            torch.zeros_like(
                                self.patch_embedding.weight[:, :copy_channel]
                            )
                        )
                    elif new_channel_init_mode == "random":
                        pass
                    else:
                        raise ValueError(
                            f'{new_channel_init_mode} should be selected from "zero", "copy", "random"'
                        )
        self.patch_embedding = new_patchfy_proj
        return self

    def add_channels(self, in_channels: int):
        if getattr(self, "add_channels_mode", False):
            return self
        self.add_channels_mode = True
        return self.set_in_channels(in_channels)

    def get_fsdp_wrap_module_list(
        self,
    ):
        return list(self.blocks)


def _direct_block_forward(module, *args):
    return module(*args)
