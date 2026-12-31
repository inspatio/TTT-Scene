"""
StreamSession - 单个用户会话的流式处理

管理单个会话的状态、操作缓冲和帧输出
"""

import asyncio
import struct
import time
import uuid
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Callable, Any
from enum import Enum

logger = logging.getLogger(__name__)

# Binary protocol frame type header (1 byte)
FRAME_TYPE_FINAL = 0x00
FRAME_TYPE_RENDER = 0x01

# 新二进制帧头大小: 1(type) + 8(client_ts) + 12(pos) + 16(rot_quat) + 1(at_move) + 1(at_view) = 39 bytes
FRAME_HEADER_SIZE = 39


class SessionState(Enum):
    """会话状态"""
    PENDING = "pending"          # 等待分配 GPU
    INITIALIZING = "initializing"  # 正在初始化（加载场景）
    READY = "ready"              # 就绪，可以接收操作
    PROCESSING = "processing"    # 正在处理 segment
    PAUSED = "paused"           # 暂停（空闲超时）
    CLOSED = "closed"           # 已关闭


@dataclass
class Operation:
    """用户操作"""
    move_x: float = 0.0   # [-1, 1] 水平移动，负=左，正=右
    move_y: float = 0.0   # [-1, 1] 前后移动，负=后，正=前
    look_x: float = 0.0   # [-1, 1] 偏航旋转，负=左转，正=右转
    look_y: float = 0.0   # [-1, 1] 俯仰旋转，负=下看，正=上看
    client_ts: float = 0.0  # 前端发送时的毫秒时间戳 (Date.now())

    @classmethod
    def from_dict(cls, d: dict) -> 'Operation':
        return cls(
            move_x=d.get('move_x', 0.0),
            move_y=d.get('move_y', 0.0),
            look_x=d.get('look_x', 0.0),
            look_y=d.get('look_y', 0.0),
            client_ts=d.get('client_ts', 0.0)
        )

    def to_dict(self) -> dict:
        return {
            'move_x': self.move_x,
            'move_y': self.move_y,
            'look_x': self.look_x,
            'look_y': self.look_y,
            'client_ts': self.client_ts
        }


@dataclass
class SessionConfig:
    """会话配置"""
    output_width: int = 832
    output_height: int = 480
    point_size: int = 2

    # segment 配置
    first_segment_size: int = 9   # 第一个 segment 的帧数
    segment_size: int = 12        # 后续 segment 的帧数
    max_buffer_size: int = 32     # buffer 上限，丢弃过旧操作，降低延迟

    # 超时配置
    idle_timeout: float = 300.0   # 空闲超时（秒）

    # 性能监控阈值
    discard_rate_moderate_threshold: float = 5.0  # 中等丢帧率警告阈值（%）
    discard_rate_high_threshold: float = 10.0     # 高丢帧率警告阈值（%）

    @classmethod
    def from_dict(cls, d: dict) -> 'SessionConfig':
        return cls(
            output_width=d.get('output_width', 832),
            output_height=d.get('output_height', 480),
            point_size=d.get('point_size', 2),
            first_segment_size=d.get('first_segment_size', 9),
            segment_size=d.get('segment_size', 12),
            max_buffer_size=d.get('max_buffer_size', 32),
            idle_timeout=d.get('idle_timeout', 300.0),
        )


class StreamSession:
    """
    单个用户会话

    管理：
    - 会话状态
    - 操作缓冲
    - 帧输出队列
    - WebSocket 客户端连接
    """

    def __init__(
        self,
        session_id: str,
        scene_id: str,
        text_prompt: str = "",
        config: Optional[SessionConfig] = None,
        debug_render: bool = False,
    ):
        self.session_id = session_id
        self.scene_id = scene_id
        self.text_prompt = text_prompt
        self.config = config or SessionConfig()
        self.debug_render = debug_render

        # 状态
        self.state = SessionState.PENDING
        self.created_at = time.time()
        self.activated_at: Optional[float] = None  # 从 PENDING 变为 active 的时间戳
        self.queue_position: int = 0  # 排队位置（1-based），0 表示未在队列中

        # Segment 计数
        self.current_segment_id = 0
        self.current_frame_idx = 0
        self.total_frames_generated = 0
        self.max_segments: Optional[int] = None  # 由 WorkerPool 根据预计算数据设置
        self._completed_segments = 0
        self._completed_sent = False  # 是否已发送 completed 消息

        # Generation 计数器：recenter 时递增，用于丢弃旧 segment 的结果
        self.generation = 0

        # 操作缓冲
        self._operation_buffer: List[Operation] = []
        self._buffer_lock = asyncio.Lock()
        self._segment_requested = False  # 🆕 是否已请求处理 segment

        # WebSocket 客户端
        self._ws_clients: List[Any] = []  # List[WebSocket]
        self._ws_lock = asyncio.Lock()

        # Worker pool 引用（由 SessionManager 设置）
        self.worker_pool = None

        # 数据录制器（由 SessionManager 设置）
        self.data_recorder = None

        # 回调
        self._on_segment_ready: Optional[Callable] = None

        # 统计
        self.stats = {
            'segments_processed': 0,
            'frames_generated': 0,
            'total_latency_ms': 0,
            'operations_received': 0,
            'operations_discarded': 0,  # 🆕 丢弃的操作数
        }

        # 性能监控
        self.recent_segment_times = []  # 最近 N 个 segment 的处理时间
        self.recent_segment_timings = []  # 最近 N 个 segment 的 per-stage timing
        self.last_performance_report = 0  # 上次发送性能报告的时间

        # 🆕 日志配置（从环境变量读取）
        import os
        self.log_level = os.environ.get('LOG_LEVEL', 'INFO')  # DEBUG, INFO, WARNING
        self.enable_detailed_logs = self.log_level == 'DEBUG'

        # 🆕 性能统计（轻量级）
        self._perf_stats = {
            'ops_count_at_last_report': 0,
            'buffer_samples': [],
            'pipeline_samples': [],
        }

    @property
    def is_active(self) -> bool:
        """是否处于活跃状态"""
        return self.state in (SessionState.READY, SessionState.PROCESSING)

    @property
    def current_segment_size(self) -> int:
        """当前 segment 需要的操作数"""
        if self.current_segment_id == 0:
            return self.config.first_segment_size
        return self.config.segment_size

    @property
    def buffer_size(self) -> int:
        """当前缓冲区大小"""
        return len(self._operation_buffer)

    def _should_trigger_segment(self) -> bool:
        """检查是否应该触发 segment 处理（需在锁内调用）"""
        return (len(self._operation_buffer) >= self.current_segment_size
                and not self._segment_requested
                and self.state == SessionState.READY)

    def has_pending_segment_request(self) -> bool:
        """检查是否有待处理的 segment 请求（公共接口）"""
        return self._segment_requested

    async def _trigger_segment_if_ready(self) -> bool:
        """如果条件满足，触发 segment 处理（需在锁外调用）"""
        if self._on_segment_ready:
            await self._on_segment_ready(self)
            return True
        return False

    async def push_operations(self, operations: List[Operation]) -> bool:
        """
        接收操作并缓冲（带滑动窗口丢帧）

        Returns:
            bool: 是否触发了 segment 处理请求
        """
        # 持续接收所有操作（含静止帧），保证视频流不中断
        self.stats['operations_received'] += len(operations)

        # 记录操作到录制器
        if self.data_recorder:
            for op in operations:
                await self.data_recorder.record_operation(
                    frame_idx=self.current_frame_idx,
                    operation=op.to_dict(),
                    timestamp=time.time()
                )

        triggered = False
        async with self._buffer_lock:
            self._operation_buffer.extend(operations)
            buffer_size = len(self._operation_buffer)

            # 🔥 滑动窗口：限制 buffer 最大长度，丢弃最旧的操作
            max_buffer_size = self.config.max_buffer_size
            if buffer_size > max_buffer_size:
                discard_count = buffer_size - max_buffer_size
                # Idle ticks after key-up must not erase a short turn while the GPU is busy.
                if getattr(self, '_recorded_controls', None):
                    self._operation_buffer = self._operation_buffer[discard_count:]
                else:
                    kept = []
                    idle_budget = discard_count
                    for item in self._operation_buffer:
                        if idle_budget and not self._is_valid_operation(item):
                            idle_budget -= 1
                        else:
                            kept.append(item)
                    self._operation_buffer = kept[-max_buffer_size:]
                buffer_size = len(self._operation_buffer)
                self.stats['operations_discarded'] += discard_count
                # 静默丢帧，只统计数据，在性能报告中显示丢帧率

            # 检查是否已达到最大 segment 数
            if self.max_segments is not None and self.current_segment_id >= self.max_segments:
                return False

            # 检查是否应该触发处理
            if self._should_trigger_segment():
                self._segment_requested = True
                triggered = True

        # 🔒 在锁外调用回调，避免死锁
        if triggered:
            return await self._trigger_segment_if_ready()

        return False

    async def take_operations_for_segment(self) -> Optional[List[Operation]]:
        """
        供 WorkerPool 调用：从 buffer 中采样 segment_size 个操作

        当 buffer >= segment_size 时，通过智能采样压缩为恰好 segment_size 帧，
        然后清空 buffer。

        Returns:
            操作列表（恰好 segment_size 个），如果不足则返回 None
        """
        async with self._buffer_lock:
            segment_size = self.current_segment_size
            if len(self._operation_buffer) < segment_size:
                # 操作不足，重置标志位，允许后续重新触发
                self._segment_requested = False
                return None

            # 采样：将 buffer（12~32 帧）压缩为恰好 segment_size 帧
            if getattr(self, '_recorded_controls', None):
                begin = self.current_frame_idx
                operations = [Operation.from_dict({**self._recorded_controls[i], 'client_ts': time.time()*1000})
                              if i < len(self._recorded_controls) else Operation()
                              for i in range(begin, begin+segment_size)]
            else:
                operations = self._sample_operations(self._operation_buffer, segment_size)
            self._operation_buffer = []
            self._segment_requested = False

            return operations

    @staticmethod
    def _is_valid_operation(op: Operation) -> bool:
        """判断操作是否有效（有实际移动/旋转）"""
        return (abs(op.move_x) > 1e-6 or abs(op.move_y) > 1e-6
                or abs(op.look_x) > 1e-6 or abs(op.look_y) > 1e-6)

    def _sample_operations(
        self, buffer: List[Operation], segment_size: int
    ) -> List[Operation]:
        """
        区间聚合采样：将 buffer 分为 segment_size 个区间，每个区间内取 mean。

        使用二次函数 1-(1-t)^2 生成非均匀分割点，使得：
        - 尾部（最新）区间短 → 近似原始操作，保证操控响应灵敏
        - 头部（最旧）区间长 → 多帧聚合为平均意图，保持运动连续性
        - 零信息丢失：所有操作都参与聚合，不再硬丢弃

        示例（20→12）：
          旧 [===avg===] [==avg==] [=avg=] [avg] [a] [a] [a] [a] [a] [a] [a] [a] 新
          长区间(聚合) ←──────────────────────────────────────→ 短区间(原样)

        Args:
            buffer: 原始操作列表（12~32 帧）
            segment_size: 目标帧数（通常 12）

        Returns:
            恰好 segment_size 个操作的列表
        """
        buf_len = len(buffer)
        n_valid = sum(1 for op in buffer if self._is_valid_operation(op))

        if buf_len == segment_size:
            print(f"[Sample] {buf_len}→{segment_size} (no-op), valid={n_valid}/{buf_len}", flush=True)
            return buffer[:]

        if buf_len < segment_size:
            print(f"[Sample] {buf_len}→{segment_size} (pad), valid={n_valid}/{buf_len}", flush=True)
            return buffer[:]

        # 用二次函数生成 segment_size+1 个分割点，划分 buffer 为非均匀区间
        # t=0 对应 buffer 头部（旧），t=1 对应 buffer 尾部（新）
        boundaries = []
        for i in range(segment_size + 1):
            t = i / segment_size  # [0, 1] 均匀
            mapped = 1.0 - (1.0 - t) ** 2  # 尾部密集
            idx = int(mapped * buf_len + 0.5)
            boundaries.append(min(idx, buf_len))

        # 确保边界严格递增且覆盖完整 buffer
        boundaries[0] = 0
        boundaries[-1] = buf_len

        # 修正：确保每个区间至少包含 1 个元素
        # 从尾部（新端）开始分配，优先保证新操作不被合并
        for i in range(segment_size, 0, -1):
            if boundaries[i] <= boundaries[i - 1]:
                boundaries[i - 1] = boundaries[i] - 1

        # 对每个区间内的操作取 mean
        result = []
        interval_sizes = []
        for i in range(segment_size):
            start = boundaries[i]
            end = boundaries[i + 1]
            interval_sizes.append(end - start)
            segment_ops = buffer[start:end]
            n = len(segment_ops)
            if n == 1:
                result.append(segment_ops[0])
            else:
                # 区间内取 mean，反映这段时间的平均操控意图
                avg_op = Operation(
                    move_x=sum(op.move_x for op in segment_ops) / n,
                    move_y=sum(op.move_y for op in segment_ops) / n,
                    look_x=sum(op.look_x for op in segment_ops) / n,
                    look_y=sum(op.look_y for op in segment_ops) / n,
                    client_ts=max(op.client_ts for op in segment_ops),
                )
                result.append(avg_op)

        print(f"[Sample] {buf_len}→{segment_size} (interval-mean), "
              f"valid={n_valid}/{buf_len}, intervals={interval_sizes}",
              flush=True)

        return result

    async def push_heartbeat(self):
        """
        心跳消息 - 保持连接并可能触发背景更新
        """
        # 检查是否已达到最大 segment 数
        if self.max_segments is not None and self.current_segment_id >= self.max_segments:
            return

        # 如果缓冲区不足，填充静止操作
        triggered = False
        async with self._buffer_lock:
            if len(self._operation_buffer) < self.current_segment_size:
                # 填充静止操作直到达到 segment 大小
                needed = self.current_segment_size - len(self._operation_buffer)
                static_ops = [Operation() for _ in range(needed)]
                self._operation_buffer.extend(static_ops)

            # 检查是否应该触发处理
            if self._should_trigger_segment():
                self._segment_requested = True
                triggered = True

        # 🔒 在锁外调用回调
        if triggered:
            await self._trigger_segment_if_ready()

    async def on_frame_generated(self, frame_data: bytes, frame_idx: int,
                                  client_ts: float = 0.0,
                                  camera_pose=None,
                                  at_move_boundary: bool = False,
                                  at_view_boundary: bool = False,
                                  operation=None):
        """
        帧生成完成回调

        Args:
            frame_data: JPEG 编码的帧数据
            frame_idx: 帧索引
            client_ts: 前端发送时的 Date.now() 毫秒时间戳
            camera_pose: 3x3 旋转矩阵 + 位置 (4x4 tensor)，用于提取 pos/rotation
            at_move_boundary: 是否被移动边界纠正
            at_view_boundary: 是否被视角限制纠正
            operation: 该帧对应的 Operation，用于推导按键状态
        """
        self.total_frames_generated += 1
        self.stats['frames_generated'] += 1

        # 推送给所有 WebSocket 客户端
        await self._broadcast_frame(
            frame_data, FRAME_TYPE_FINAL,
            frame_idx=frame_idx,
            client_ts=client_ts,
            camera_pose=camera_pose,
            at_move_boundary=at_move_boundary,
            at_view_boundary=at_view_boundary,
            operation=operation,
        )

    async def on_render_frame_generated(self, frame_data: bytes, frame_idx: int,
                                         client_ts: float = 0.0,
                                         camera_pose=None,
                                         at_move_boundary: bool = False,
                                         at_view_boundary: bool = False,
                                         operation=None):
        """
        Render 帧生成完成回调（debug 模式）

        Args:
            frame_data: JPEG 编码的 render 帧数据
            frame_idx: 帧索引
            client_ts: 前端发送时的 Date.now() 毫秒时间戳
            camera_pose: 4x4 camera pose tensor
            at_move_boundary: 是否被移动边界纠正
            at_view_boundary: 是否被视角限制纠正
            operation: 该帧对应的 Operation，用于推导按键状态
        """
        await self._broadcast_frame(
            frame_data, FRAME_TYPE_RENDER,
            frame_idx=frame_idx,
            client_ts=client_ts,
            camera_pose=camera_pose,
            at_move_boundary=at_move_boundary,
            at_view_boundary=at_view_boundary,
            operation=operation,
        )

    async def on_segment_completed(self, segment_id: int, num_frames: int, latency_ms: float, client_ts_list: list = None, timing_detail: dict = None):
        """
        Segment 处理完成回调

        注意：在并行模式下，current_segment_id 已经在触发时递增，这里不再递增
        注意：current_frame_idx 也已在提交时递增，这里不再重复递增
        """
        # 不再递增 current_segment_id，因为在并行模式下已经在触发时递增
        # self.current_segment_id += 1

        # 不再递增 current_frame_idx，因为在并行模式下已经在提交时递增
        # self.current_frame_idx += num_frames
        self.stats['segments_processed'] += 1
        self._completed_segments += 1
        self.stats['total_latency_ms'] += latency_ms

        # 记录处理时间用于性能监控
        self.recent_segment_times.append(latency_ms)
        if len(self.recent_segment_times) > 10:
            self.recent_segment_times.pop(0)  # 只保留最近 10 个

        # 记录 per-stage timing 用于 Dashboard 展示
        if timing_detail:
            self.recent_segment_timings.append(timing_detail)
            if len(self.recent_segment_timings) > 10:
                self.recent_segment_timings.pop(0)

        # 发送状态消息（client_ts_list 不再通过 status 发送，已嵌入帧头）
        status = {
            'type': 'status',
            'segment_id': segment_id,
            'frame_idx': self.current_frame_idx,
            'latency_ms': latency_ms,
            'fps': num_frames / (latency_ms / 1000) if latency_ms > 0 else 0,
        }
        await self._broadcast_status(status)

        # 每 3 秒发送一次性能报告
        now = time.time()
        if now - self.last_performance_report > 3.0:
            await self._send_performance_report()
            self.last_performance_report = now

        # Lifetime stats survive recenter; submitted segments may still be in flight.
        if (not self._completed_sent and self.max_segments is not None
                and self._completed_segments >= self.max_segments):
            self._completed_sent = True
            completed_msg = {
                'type': 'completed',
                'total_segments': self.current_segment_id,
                'total_frames': self.current_frame_idx,
            }
            await self._broadcast_status(completed_msg)
            logger.info(f"[Session {self.session_id}] All segments completed "
                        f"(segments={self.current_segment_id}, frames={self.current_frame_idx})")

    async def add_ws_client(self, ws):
        """添加 WebSocket 客户端"""
        async with self._ws_lock:
            if ws not in self._ws_clients:
                self._ws_clients.append(ws)
                client_info = f"{ws.client.host}:{ws.client.port}" if hasattr(ws, 'client') and ws.client else "unknown"
                logger.info(f"[Session {self.session_id}] WS client added (remote={client_info}), "
                            f"total_clients={len(self._ws_clients)}")

    async def remove_ws_client(self, ws):
        """移除 WebSocket 客户端"""
        async with self._ws_lock:
            if ws in self._ws_clients:
                self._ws_clients.remove(ws)
                client_info = f"{ws.client.host}:{ws.client.port}" if hasattr(ws, 'client') and ws.client else "unknown"
                logger.info(f"[Session {self.session_id}] WS client removed (remote={client_info}), "
                            f"remaining_clients={len(self._ws_clients)}")

    async def _broadcast_frame(self, frame_data: bytes, frame_type: int = FRAME_TYPE_FINAL,
                               frame_idx: int = 0,
                               client_ts: float = 0.0,
                               camera_pose=None,
                               at_move_boundary: bool = False,
                               at_view_boundary: bool = False,
                               operation=None):
        """广播帧给所有客户端（带 51 字节 header）

        Header format (51 bytes, little-endian):
          offset 0:  uint8   frame_type
          offset 1:  int32   frame_idx
          offset 5:  float64 client_ts
          offset 13: float32 pos_x, pos_y, pos_z
          offset 25: float32 rot_x, rot_y, rot_z, rot_w (quaternion)
          offset 41: uint8   at_move_bound
          offset 42: uint8   at_view_bound
          offset 43: uint8   key_move_forward   (从 operation.move_y > 0 推导)
          offset 44: uint8   key_move_backward  (从 operation.move_y < 0 推导)
          offset 45: uint8   key_move_left      (从 operation.move_x < 0 推导)
          offset 46: uint8   key_move_right     (从 operation.move_x > 0 推导)
          offset 47: uint8   key_look_up        (从 operation.look_y > 0 推导)
          offset 48: uint8   key_look_down      (从 operation.look_y < 0 推导)
          offset 49: uint8   key_look_left      (从 operation.look_x < 0 推导)
          offset 50: uint8   key_look_right     (从 operation.look_x > 0 推导)
        """
        # 提取位置和旋转四元数
        pos_x = pos_y = pos_z = 0.0
        rot_x = rot_y = rot_z = 0.0
        rot_w = 1.0

        if camera_pose is not None:
            import numpy as np
            pose_np = camera_pose.cpu().numpy() if hasattr(camera_pose, 'cpu') else np.array(camera_pose)
            pos_x = float(pose_np[0, 3])
            pos_y = float(pose_np[1, 3])
            pos_z = float(pose_np[2, 3])
            # 旋转矩阵 → 四元数
            from scipy.spatial.transform import Rotation
            quat = Rotation.from_matrix(pose_np[:3, :3]).as_quat()  # [x, y, z, w]
            rot_x, rot_y, rot_z, rot_w = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])

        # 从 operation 推导按键状态
        if operation is not None:
            key_move_fwd  = int(operation.move_y > 0)
            key_move_back = int(operation.move_y < 0)
            key_move_left = int(operation.move_x < 0)
            key_move_right = int(operation.move_x > 0)
            key_look_up    = int(operation.look_y > 0)
            key_look_down  = int(operation.look_y < 0)
            key_look_left  = int(operation.look_x < 0)
            key_look_right = int(operation.look_x > 0)
        else:
            key_move_fwd = key_move_back = key_move_left = key_move_right = 0
            key_look_up = key_look_down = key_look_left = key_look_right = 0

        header = struct.pack('<Bid3f4fBB8B',
                             frame_type,
                             frame_idx,
                             client_ts,
                             pos_x, pos_y, pos_z,
                             rot_x, rot_y, rot_z, rot_w,
                             int(at_move_boundary),
                             int(at_view_boundary),
                             key_move_fwd, key_move_back, key_move_left, key_move_right,
                             key_look_up, key_look_down, key_look_left, key_look_right)

        payload = header + frame_data
        async with self._ws_lock:
            dead_clients = []
            for ws in self._ws_clients:
                try:
                    await ws.send_bytes(payload)
                except Exception:
                    dead_clients.append(ws)

            # 清理断开的客户端
            for ws in dead_clients:
                self._ws_clients.remove(ws)
                client_info = f"{ws.client.host}:{ws.client.port}" if hasattr(ws, 'client') and ws.client else "unknown"
                logger.warning(f"[Session {self.session_id}] Dead WS client removed during frame broadcast "
                               f"(remote={client_info}), remaining_clients={len(self._ws_clients)}")

    async def _broadcast_status(self, status: dict):
        """广播状态消息给所有客户端"""
        import json
        message = json.dumps(status)

        async with self._ws_lock:
            dead_clients = []
            for ws in self._ws_clients:
                try:
                    # 添加超时保护
                    await asyncio.wait_for(ws.send_text(message), timeout=1.0)
                except asyncio.TimeoutError:
                    dead_clients.append(ws)
                except Exception:
                    dead_clients.append(ws)

            for ws in dead_clients:
                self._ws_clients.remove(ws)
                client_info = f"{ws.client.host}:{ws.client.port}" if hasattr(ws, 'client') and ws.client else "unknown"
                logger.warning(f"[Session {self.session_id}] Dead WS client removed during status broadcast "
                               f"(remote={client_info}), remaining_clients={len(self._ws_clients)}")

    async def _send_performance_report(self):
        """发送性能报告给前端（性能优化版）"""
        if not self.recent_segment_times:
            return

        # ⚡ 快速路径：基础计算（< 0.1ms）
        avg_segment_time = sum(self.recent_segment_times) / len(self.recent_segment_times)
        frames_per_segment = self.current_segment_size
        actual_fps = (frames_per_segment * 1000) / avg_segment_time

        # 获取并发度信息（无额外开销）
        max_concurrent = 1
        in_flight = 0
        if self.worker_pool:
            if hasattr(self.worker_pool, '_max_in_flight'):
                max_concurrent = self.worker_pool._max_in_flight
            if hasattr(self.worker_pool, '_in_flight_segments'):
                in_flight = self.worker_pool._in_flight_segments

        # 计算操作缓冲区深度
        async with self._buffer_lock:
            buffer_depth = len(self._operation_buffer)

        # 🔧 缓冲区容量：使用配置的 max_buffer_size
        max_buffer_size = self.config.max_buffer_size

        # 计算利用率
        pipeline_utilization = in_flight / max_concurrent if max_concurrent > 0 else 0
        buffer_utilization = buffer_depth / max_buffer_size if max_buffer_size > 0 else 0

        # 发送性能报告给前端
        performance_data = {
            'type': 'performance',
            'actual_fps': round(actual_fps, 2),
            'avg_segment_time_ms': round(avg_segment_time, 1),
            'buffer_depth': buffer_depth,
            'max_buffer_size': max_buffer_size,
            'max_concurrent_segments': max_concurrent,
            'in_flight_segments': in_flight,
            'pipeline_utilization': round(pipeline_utilization, 2),
            'buffer_utilization': round(buffer_utilization, 2),
        }

        await self._broadcast_status(performance_data)

        # ⚡ 日志输出：仅在 INFO 级别以上
        if self.log_level in ['INFO', 'DEBUG']:
            # 计算丢弃率
            ops_received = self.stats['operations_received']
            ops_discarded = self.stats['operations_discarded']
            discard_rate = (ops_discarded / ops_received * 100) if ops_received > 0 else 0

            # 丢帧率警告标识
            discard_indicator = ""
            if discard_rate > 10:
                discard_indicator = " ⚠️"
            elif discard_rate > 5:
                discard_indicator = " ⚡"

            # 基础日志（轻量级，< 0.5ms）
            print(f"[Session {self.session_id}] 📊 Perf: "
                  f"FPS={actual_fps:.1f}, "
                  f"SegTime={avg_segment_time:.0f}ms, "
                  f"Pipeline={in_flight}/{max_concurrent}, "
                  f"Buffer={buffer_depth}/{max_buffer_size}, "
                  f"DiscardRate={discard_rate:.1f}%{discard_indicator}",
                  flush=True)

        # ⚡ 详细日志：仅在 DEBUG 级别
        if self.enable_detailed_logs:
            self._log_detailed_performance(
                avg_segment_time, actual_fps, max_concurrent, in_flight,
                buffer_depth, max_buffer_size,
                pipeline_utilization, buffer_utilization
            )

    def _log_detailed_performance(
        self, avg_segment_time, actual_fps, max_concurrent, in_flight,
        buffer_depth, max_buffer_size,
        pipeline_utilization, buffer_utilization
    ):
        """详细日志输出（仅 DEBUG 模式，性能开销 ~2-3ms）"""

        # 计算趋势（延迟计算）
        trend_indicator = "➡️"
        if len(self.recent_segment_times) >= 5:
            recent_avg = sum(self.recent_segment_times[-3:]) / 3
            older_avg = sum(self.recent_segment_times[:3]) / 3
            if recent_avg > older_avg * 1.1:
                trend_indicator = "📈"
            elif recent_avg < older_avg * 0.9:
                trend_indicator = "📉"

        # 计算输入速率（延迟计算）
        ops_received = self.stats.get('operations_received', 0)
        ops_discarded = self.stats.get('operations_discarded', 0)
        ops_delta = ops_received - self._perf_stats['ops_count_at_last_report']
        self._perf_stats['ops_count_at_last_report'] = ops_received
        input_rate = ops_delta / 3.0  # 每 3 秒统计
        discard_rate = (ops_discarded / ops_received * 100) if ops_received > 0 else 0

        # 状态评估（延迟计算）
        status_emoji = "✅"
        warnings = []

        if pipeline_utilization < 0.5:
            status_emoji = "⚠️"
            warnings.append("Pipeline underutilized")
        elif pipeline_utilization > 0.95:
            status_emoji = "🔥"
            warnings.append("Pipeline at capacity")

        if buffer_utilization > 0.9:
            status_emoji = "⚠️"
            warnings.append("Buffer near full")
        elif buffer_utilization < 0.1:
            warnings.append("Buffer near empty")

        # 丢帧率警告
        if discard_rate > 10:
            status_emoji = "⚠️"
            warnings.append(f"High discard rate ({discard_rate:.1f}%)")
        elif discard_rate > 5:
            warnings.append(f"Moderate discard rate ({discard_rate:.1f}%)")

        # 输出详细日志
        import datetime
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        frames_per_segment = self.current_segment_size
        effective_segment_time = avg_segment_time / max_concurrent

        print(f"[{timestamp}] [Session {self.session_id}] {status_emoji} Performance Report {trend_indicator}")
        print(f"  ├─ FPS: {actual_fps:.1f} (target: {(frames_per_segment * 1000 / effective_segment_time):.1f})")
        print(f"  ├─ Segment Time: {avg_segment_time:.1f}ms (min: {min(self.recent_segment_times):.1f}, max: {max(self.recent_segment_times):.1f})")
        print(f"  ├─ Pipeline: {in_flight}/{max_concurrent} ({pipeline_utilization*100:.0f}%)")
        print(f"  ├─ Buffer: {buffer_depth}/{max_buffer_size} ({buffer_utilization*100:.0f}%)")
        print(f"  ├─ Input Rate: {input_rate:.1f} ops/s")
        print(f"  └─ Operations: received={ops_received}, discarded={ops_discarded} ({discard_rate:.1f}%)")

        if warnings:
            print(f"  ⚠️  Warnings: {', '.join(warnings)}")

        print(flush=True)

        # 异常检测（采样，避免每次都检查）
        self._check_anomalies(buffer_utilization, pipeline_utilization)

    def _check_anomalies(self, buffer_utilization, pipeline_utilization):
        """异常检测（采样版本，降低开销）"""

        # 采样：只保留最近 5 个样本
        self._perf_stats['buffer_samples'].append(buffer_utilization)
        self._perf_stats['pipeline_samples'].append(pipeline_utilization)

        if len(self._perf_stats['buffer_samples']) > 5:
            self._perf_stats['buffer_samples'].pop(0)
            self._perf_stats['pipeline_samples'].pop(0)

        # 只在有足够样本时检查
        if len(self._perf_stats['buffer_samples']) >= 5:
            # 检测缓冲区持续增长
            if all(self._perf_stats['buffer_samples'][i] < self._perf_stats['buffer_samples'][i+1]
                   for i in range(4)):
                print(f"[Session {self.session_id}] ⚠️  WARNING: Buffer continuously growing", flush=True)

            # 检测流水线持续空闲
            avg_util = sum(self._perf_stats['pipeline_samples']) / 5
            if avg_util < 0.5:
                print(f"[Session {self.session_id}] ⚠️  WARNING: Pipeline underutilized "
                      f"(avg {avg_util*100:.0f}% over last 15s)", flush=True)

    async def send_error(self, error: str, message: str):
        """发送错误消息"""
        await self._broadcast_status({
            'type': 'error',
            'error': error,
            'message': message,
        })

    def set_segment_callback(self, callback: Callable):
        """设置 segment 就绪回调"""
        self._on_segment_ready = callback
        # 🔒 重置标志位：新 session 绑定到 WorkerPool 时，
        # 清除 PENDING 期间可能残留的 _segment_requested=True 状态，
        # 确保 push_operations 路径可以正常触发
        self._segment_requested = False

    async def close(self):
        """关闭会话"""
        elapsed = time.time() - self.created_at
        logger.info(f"[Session {self.session_id}] Closing session: "
                     f"lifetime={elapsed:.1f}s, state={self.state.value}, "
                     f"frames_generated={self.total_frames_generated}, "
                     f"segments_processed={self.stats['segments_processed']}, "
                     f"ops_received={self.stats['operations_received']}, "
                     f"ops_discarded={self.stats['operations_discarded']}, "
                     f"ws_clients={len(self._ws_clients)}")
        self.state = SessionState.CLOSED

        # 通知所有客户端
        await self._broadcast_status({
            'type': 'status',
            'message': 'Session closed',
        })

    async def reset_for_recenter(self):
        """重置 session 状态用于 recenter（线程安全）"""
        async with self._buffer_lock:
            self.current_segment_id = 0
            self.current_frame_idx = 0
            self._completed_segments = 0
            self._completed_sent = False
            self._operation_buffer = []
            self._segment_requested = False  # 🆕 重置请求标志
