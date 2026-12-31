#!/usr/bin/env python3
"""
Pipeline Cache Management
管理 VAE Encoder、DiT、VAE Decoder 的 cache 状态
"""

import torch
from typing import List, Dict, Optional
from dataclasses import dataclass, field


@dataclass
class VAEEncoderCache:
    """VAE Encoder 的 Cache 状态"""
    feat_cache: List[Optional[torch.Tensor]] = field(default_factory=list)
    conv_idx: int = 0

    def __init__(self, num_conv3d_layers: int = 0):
        self.feat_cache = [None] * num_conv3d_layers
        self.conv_idx = 0

    def to_dict(self) -> dict:
        """序列化为可传递的字典（转为 CPU）"""
        return {
            'feat_cache': [
                f.cpu() if f is not None else None
                for f in self.feat_cache
            ],
            'conv_idx': self.conv_idx
        }

    def from_dict(self, data: dict, device: torch.device):
        """从字典恢复（转到指定 GPU）"""
        self.feat_cache = [
            f.to(device) if f is not None else None
            for f in data['feat_cache']
        ]
        self.conv_idx = data['conv_idx']

    def clear(self):
        """清空 cache"""
        for i in range(len(self.feat_cache)):
            self.feat_cache[i] = None
        self.conv_idx = 0


@dataclass
class VAEDecoderCache:
    """VAE Decoder 的 Cache 状态"""
    feat_cache: List[Optional[torch.Tensor]] = field(default_factory=list)
    conv_idx: int = 0

    def __init__(self, num_conv3d_layers: int = 0):
        self.feat_cache = [None] * num_conv3d_layers
        self.conv_idx = 0

    def to_dict(self) -> dict:
        """序列化为可传递的字典（转为 CPU）"""
        return {
            'feat_cache': [
                f.cpu() if f is not None else None
                for f in self.feat_cache
            ],
            'conv_idx': self.conv_idx
        }

    def from_dict(self, data: dict, device: torch.device):
        """从字典恢复（转到指定 GPU）"""
        self.feat_cache = [
            f.to(device) if f is not None else None
            for f in data['feat_cache']
        ]
        self.conv_idx = data['conv_idx']

    def clear(self):
        """清空 cache"""
        for i in range(len(self.feat_cache)):
            self.feat_cache[i] = None
        self.conv_idx = 0


@dataclass
class DiTKVCache:
    """DiT 的 KV Cache 状态"""
    kv_cache: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    last_pred: Optional[torch.Tensor] = None

    def __init__(self, kv_cache_list: Optional[List[Dict[str, torch.Tensor]]] = None):
        self.kv_cache = kv_cache_list if kv_cache_list is not None else []
        self.last_pred = None

    def to_dict(self) -> dict:
        """序列化为可传递的字典（转为 CPU）"""
        return {
            'kv_cache': [
                {
                    'k': item['k'].cpu() if item['k'] is not None else None,
                    'v': item['v'].cpu() if item['v'] is not None else None
                }
                for item in self.kv_cache
            ],
            'last_pred': self.last_pred.cpu() if self.last_pred is not None else None
        }

    def from_dict(self, data: dict, device: torch.device):
        """从字典恢复（转到指定 GPU）"""
        self.kv_cache = [
            {
                'k': item['k'].to(device) if item['k'] is not None else None,
                'v': item['v'].to(device) if item['v'] is not None else None
            }
            for item in data['kv_cache']
        ]
        self.last_pred = data['last_pred'].to(device) if data['last_pred'] is not None else None

    def clear(self):
        """清空 cache"""
        for block_cache in self.kv_cache:
            if block_cache['k'] is not None:
                block_cache['k'].detach_().zero_()
            if block_cache['v'] is not None:
                block_cache['v'].detach_().zero_()
        self.last_pred = None


@dataclass
class SegmentData:
    """流水线中传递的 Segment 数据"""
    segment_id: int

    # Generation 计数器：用于 recenter 后丢弃旧 segment 的结果
    generation: int = 0

    # 时间戳（用于性能监控）
    submit_time: float = 0.0  # 提交到流水线的时间戳
    client_ts_list: List[float] = field(default_factory=list)  # 每帧对应的前端时间戳 (Date.now())

    # 子进程内各阶段耗时（由 serial_pipeline_worker 填充, 单位 ms）
    # {'queue': ms, 'render': ms, 'encode': ms, 'dit': ms, 'decode': ms}
    timing: Optional[dict] = None

    # 原始输入数据
    video_chunk: Optional[torch.Tensor] = None      # [B, C, 12, H, W] - GT video
    text_prompts: Optional[List[str]] = None

    # Render 相关（新增）
    operations_chunk: Optional[List] = None         # 操作序列（9 或 12 个 Operation）
    start_frame_idx: int = 0                        # 全局起始帧索引
    scene_folder: Optional[str] = None              # 场景文件夹路径
    debug_render: bool = False                       # 是否保留 render_chunk 供 debug 使用

    # 预生成的噪声（新增 - 用于保证结果一致性）
    noise_chunk: Optional[torch.Tensor] = None      # [B, 3, 16, 60, 104] - 预生成的噪声

    # Render Worker 输出
    render_chunk: Optional[torch.Tensor] = None     # [B, C, 12, H, W]
    mask_chunk: Optional[torch.Tensor] = None       # [B, 1, 12, H, W]

    # 每帧元数据（camera_pose, at_move_boundary, at_view_boundary）
    frame_metadata: Optional[List[dict]] = None

    # VAE Encoder 阶段
    vae_enc_cache_in: Optional[dict] = None         # 输入 cache
    ref_latent: Optional[torch.Tensor] = None       # 编码后的 ref latent
    render_latent: Optional[torch.Tensor] = None    # 编码后的 render latent
    mask_latent: Optional[torch.Tensor] = None      # mask latent
    vae_enc_cache_out: Optional[dict] = None        # 输出 cache

    # DiT 阶段
    dit_cache_in: Optional[dict] = None             # 输入 KV cache
    conditional_dict: Optional[dict] = None         # 文本条件（共享）
    denoised_latent: Optional[torch.Tensor] = None  # 去噪后的 latent
    dit_cache_out: Optional[dict] = None            # 输出 KV cache

    # VAE Decoder 阶段
    vae_dec_cache_in: Optional[dict] = None         # 输入 cache
    video_output: Optional[torch.Tensor] = None     # 最终输出视频 [B, T, C, H, W]
    vae_dec_cache_out: Optional[dict] = None        # 输出 cache

    def clear_input_data(self):
        """清理输入数据以节省内存"""
        self.video_chunk = None
        self.operations_chunk = None

    def clear_render_data(self):
        """清理 Render 输出数据"""
        self.render_chunk = None
        self.mask_chunk = None

    def clear_intermediate_data(self):
        """清理中间数据以节省内存"""
        self.ref_latent = None
        self.render_latent = None
        self.denoised_latent = None


def count_conv3d_layers(model) -> int:
    """统计模型中 CausalConv3d 层的数量"""
    from .wan.modules.vae import CausalConv3d
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count
