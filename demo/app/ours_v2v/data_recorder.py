#!/usr/bin/env python3
"""
Data Recorder - 用于离线分析的数据录制模块

功能：
1. 记录用户操作序列
2. 保存 render 和 mask 视频
3. 保存相机位姿和性能统计
4. 可选保存 VAE latents
"""

import os
import json
import time
import asyncio
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
import numpy as np
import cv2
import torch


@dataclass
class RecorderConfig:
    """录制器配置"""
    enabled: bool = False
    recordings_dir: str = "debug_recordings"
    video_fps: int = 6
    video_codec: str = "mp4v"  # 'mp4v', 'avc1', 'h264'

    @classmethod
    def from_dict(cls, d: dict) -> 'RecorderConfig':
        return cls(
            enabled=d.get('enabled', False),
            recordings_dir=d.get('recordings_dir', 'debug_recordings'),
            video_fps=d.get('video_fps', 6),
            video_codec=d.get('video_codec', 'mp4v'),
        )


class DataRecorder:
    """
    数据录制器 - 为单个 session 录制所有中间数据

    目录结构：
    debug_recordings/
    └── {session_id}/
        ├── metadata.json          # 会话元数据
        ├── operations.jsonl       # 用户操作序列
        ├── camera_poses.jsonl     # 相机位姿序列
        ├── render.mp4             # Render 视频
        ├── mask.mp4               # Mask 视频
        └── stats.json             # 性能统计
    """

    def __init__(
        self,
        session_id: str,
        scene_id: str,
        config: RecorderConfig,
        video_size: tuple = (832, 480)
    ):
        self.session_id = session_id
        self.scene_id = scene_id
        self.config = config
        self.video_size = video_size  # (width, height)

        # 创建会话目录
        self.session_dir = Path(config.recordings_dir) / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # 文件路径
        self.metadata_path = self.session_dir / "metadata.json"
        self.operations_path = self.session_dir / "operations.jsonl"
        self.poses_path = self.session_dir / "camera_poses.jsonl"
        self.stats_path = self.session_dir / "stats.json"
        self.render_video_path = self.session_dir / "render.mp4"
        self.mask_video_path = self.session_dir / "mask.mp4"

        # 视频写入器
        self.render_writer: Optional[cv2.VideoWriter] = None
        self.mask_writer: Optional[cv2.VideoWriter] = None

        # 统计数据
        self.stats = {
            'session_id': session_id,
            'scene_id': scene_id,
            'start_time': time.time(),
            'end_time': None,
            'total_frames': 0,
            'total_operations': 0,
            'segments': [],
        }

        # 写入队列（异步）
        self._write_queue: asyncio.Queue = asyncio.Queue()
        self._writer_task: Optional[asyncio.Task] = None
        self._running = False

        # 初始化元数据
        self._write_metadata()

        print(f"[DataRecorder] Initialized for session {session_id}")
        print(f"[DataRecorder] Recording to: {self.session_dir}")

    def _write_metadata(self):
        """写入元数据"""
        metadata = {
            'session_id': self.session_id,
            'scene_id': self.scene_id,
            'video_size': self.video_size,
            'video_fps': self.config.video_fps,
            'created_at': time.time(),
            'config': {
                'video_codec': self.config.video_codec,
            }
        }

        with open(self.metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    async def start(self):
        """启动异步写入任务"""
        if self._running:
            return

        self._running = True
        self._writer_task = asyncio.create_task(self._writer_loop())
        print(f"[DataRecorder] Started async writer")

    async def stop(self):
        """停止录制并保存所有数据"""
        if not self._running:
            return

        print(f"[DataRecorder] Stopping recorder for session {self.session_id}...")

        # 停止写入循环
        self._running = False
        if self._writer_task:
            await self._write_queue.put(None)  # 发送停止信号
            await self._writer_task

        # 关闭视频写入器
        self._close_video_writers()

        # 保存统计数据
        self.stats['end_time'] = time.time()
        self.stats['duration'] = self.stats['end_time'] - self.stats['start_time']

        with open(self.stats_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

        print(f"[DataRecorder] Recording saved to: {self.session_dir}")
        print(f"[DataRecorder] Total frames: {self.stats['total_frames']}")
        print(f"[DataRecorder] Total operations: {self.stats['total_operations']}")

    async def _writer_loop(self):
        """异步写入循环"""
        while self._running:
            try:
                item = await asyncio.wait_for(self._write_queue.get(), timeout=1.0)

                if item is None:  # 停止信号
                    break

                # 处理写入任务
                task_type = item.get('type')

                if task_type == 'operation':
                    self._write_operation(item['data'])
                elif task_type == 'frame':
                    self._write_frame(item['data'])
                elif task_type == 'pose':
                    self._write_pose(item['data'])
                elif task_type == 'segment_stats':
                    self._write_segment_stats(item['data'])

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"[DataRecorder] Error in writer loop: {e}")

    def _write_operation(self, data: dict):
        """写入操作数据"""
        with open(self.operations_path, 'a') as f:
            f.write(json.dumps(data) + '\n')
        self.stats['total_operations'] += 1

    def _write_pose(self, data: dict):
        """写入相机位姿"""
        with open(self.poses_path, 'a') as f:
            f.write(json.dumps(data) + '\n')

    def _write_frame(self, data: dict):
        """写入视频帧"""
        frame_idx = data['frame_idx']
        render_frame = data['render_frame']  # numpy array [H, W, 3] BGR
        mask_frame = data['mask_frame']      # numpy array [H, W] uint8

        # 初始化视频写入器（延迟初始化，确保有正确的尺寸）
        if self.render_writer is None:
            self._init_video_writers(render_frame.shape)

        # 写入 render 帧
        if self.render_writer is not None:
            self.render_writer.write(render_frame)

        # 写入 mask 帧（转换为3通道灰度图）
        if self.mask_writer is not None:
            mask_bgr = cv2.cvtColor(mask_frame, cv2.COLOR_GRAY2BGR)
            self.mask_writer.write(mask_bgr)

        self.stats['total_frames'] += 1

    def _write_segment_stats(self, data: dict):
        """记录 segment 统计信息"""
        self.stats['segments'].append(data)

    def _init_video_writers(self, frame_shape: tuple):
        """初始化视频写入器"""
        height, width = frame_shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*self.config.video_codec)

        # Render 视频（彩色）
        self.render_writer = cv2.VideoWriter(
            str(self.render_video_path),
            fourcc,
            self.config.video_fps,
            (width, height),
            isColor=True
        )

        # Mask 视频（灰度，但保存为3通道）
        self.mask_writer = cv2.VideoWriter(
            str(self.mask_video_path),
            fourcc,
            self.config.video_fps,
            (width, height),
            isColor=True
        )

        if not self.render_writer.isOpened():
            print(f"[DataRecorder] Warning: Failed to open render video writer")
            self.render_writer = None

        if not self.mask_writer.isOpened():
            print(f"[DataRecorder] Warning: Failed to open mask video writer")
            self.mask_writer = None

        print(f"[DataRecorder] Video writers initialized: {width}x{height} @ {self.config.video_fps} fps")

    def _close_video_writers(self):
        """关闭视频写入器"""
        if self.render_writer is not None:
            self.render_writer.release()
            self.render_writer = None

        if self.mask_writer is not None:
            self.mask_writer.release()
            self.mask_writer = None

    # ==================== 公共接口 ====================

    async def record_operation(
        self,
        frame_idx: int,
        operation: dict,
        timestamp: float = None
    ):
        """记录用户操作"""
        data = {
            'frame_idx': frame_idx,
            'timestamp': timestamp or time.time(),
            'operation': operation,
        }
        await self._write_queue.put({'type': 'operation', 'data': data})

    async def record_frame(
        self,
        frame_idx: int,
        render_frame: np.ndarray,
        mask_frame: np.ndarray,
        camera_pose: Optional[torch.Tensor] = None,
        timestamp: float = None
    ):
        """记录渲染帧"""
        # 写入帧数据
        frame_data = {
            'frame_idx': frame_idx,
            'render_frame': render_frame,
            'mask_frame': mask_frame,
        }
        await self._write_queue.put({'type': 'frame', 'data': frame_data})

        # 写入相机位姿
        if camera_pose is not None:
            pose_data = {
                'frame_idx': frame_idx,
                'timestamp': timestamp or time.time(),
                'pose': camera_pose.cpu().numpy().tolist(),
            }
            await self._write_queue.put({'type': 'pose', 'data': pose_data})

    async def record_segment_stats(
        self,
        segment_id: int,
        num_frames: int,
        latency_ms: float,
        extra_info: dict = None
    ):
        """记录 segment 统计信息"""
        data = {
            'segment_id': segment_id,
            'num_frames': num_frames,
            'latency_ms': latency_ms,
            'timestamp': time.time(),
        }
        if extra_info:
            data.update(extra_info)

        await self._write_queue.put({'type': 'segment_stats', 'data': data})


class RecorderManager:
    """
    录制管理器 - 管理所有 session 的录制器

    功能：
    1. 为每个 session 创建录制器
    2. 统一管理录制器生命周期
    3. 确保录制目录存在
    """

    def __init__(self, config: RecorderConfig):
        self.config = config
        self.recorders: Dict[str, DataRecorder] = {}

        if not config.enabled:
            print("[RecorderManager] Debug mode disabled, recording is OFF")
            return

        # 确保录制目录存在（不清空旧数据）
        recordings_dir = Path(config.recordings_dir)
        recordings_dir.mkdir(parents=True, exist_ok=True)
        print(f"[RecorderManager] Recording directory ready: {recordings_dir}")

    async def create_recorder(
        self,
        session_id: str,
        scene_id: str,
        video_size: tuple = (832, 480)
    ) -> Optional[DataRecorder]:
        """为 session 创建录制器"""
        if not self.config.enabled:
            return None

        recorder = DataRecorder(
            session_id=session_id,
            scene_id=scene_id,
            config=self.config,
            video_size=video_size
        )

        await recorder.start()
        self.recorders[session_id] = recorder

        return recorder

    async def close_recorder(self, session_id: str):
        """关闭 session 的录制器"""
        if session_id in self.recorders:
            recorder = self.recorders.pop(session_id)
            await recorder.stop()

    async def close_all(self):
        """关闭所有录制器"""
        for session_id in list(self.recorders.keys()):
            await self.close_recorder(session_id)

    def get_recorder(self, session_id: str) -> Optional[DataRecorder]:
        """获取 session 的录制器"""
        return self.recorders.get(session_id)
