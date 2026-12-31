"""
WorkerPool - 单 GPU 串行 Pipeline Worker 管理

管理一个串行 pipeline worker 进程，在单 GPU 上顺序执行：
Render → VAE/TAE Encoder → DiT → VAE/TAE Decoder

GPU 通过 CUDA_VISIBLE_DEVICES 环境变量控制。
"""

import asyncio
import torch.multiprocessing as mp
import time
import cv2
import logging
import numpy as np
import torch
from typing import Any, Optional, List, Dict
from dataclasses import dataclass, field
from queue import Empty
from concurrent.futures import ThreadPoolExecutor

from .stream_session import StreamSession, Operation as SessionOperation, SessionState
from .pipeline_cache import SegmentData
from .render_worker import Operation as RenderOperation

logger = logging.getLogger(__name__)


@dataclass
class WorkerPoolConfig:
    """Worker Pool 配置"""
    scene_folders: List[str] = field(default_factory=list)  # 所有场景路径（预加载）
    scene_configs: Dict[str, dict] = field(default_factory=dict)  # 场景特定配置（含 move_speed/rot_speed）
    ss_ratio: float = 1.0
    point_size: int = 2
    video_size: tuple = (480, 832)  # (H, W)
    bg_color: float = 0.0
    precomputed_paths: Optional[dict] = None  # {scene_folder: latents_path}
    jpeg_quality: int = 75  # JPEG 编码质量（1-100）


class WorkerPool:
    """
    Worker Pool - 单 GPU 串行版本

    关键特性：
    - 单进程串行执行 4 个阶段，消除 CPU-GPU 数据拷贝
    - 输出顺序保证（通过 segment_id 排序）
    - 并发控制（避免 GPU OOM）
    - 并行 JPEG 编码优化（4 线程）
    - 子进程健康监控
    """

    def __init__(self, config: WorkerPoolConfig, inference_config_path: str):
        self.config = config
        self.inference_config_path = inference_config_path
        self._jpeg_quality = config.jpeg_quality

        print(f"[WorkerPool] JPEG quality: {self._jpeg_quality}")

        # 状态
        self.is_running = False
        self.current_session: Optional[StreamSession] = None
        self.current_scene: Optional[str] = None

        # 进程和队列
        self.processes: List[mp.Process] = []
        self.q_input: Optional[mp.Queue] = None
        self.q_results: Optional[mp.Queue] = None
        self.q_ready: Optional[mp.Queue] = None

        # 结果收集任务
        self._result_collector_task: Optional[asyncio.Task] = None

        # Worker 崩溃回调（由 SessionManager 注册，崩溃时执行完整的会话清理）
        self._on_crash_callback = None
        self._thread_pool = ThreadPoolExecutor(max_workers=2)  # 🔧 2 个线程：1 个收结果，1 个发任务
        self._encode_pool = ThreadPoolExecutor(max_workers=4)  # 🔧 4 个线程：并行 JPEG 编码

        # 🔒 Segment 发送锁（防止竞态条件）
        self._segment_lock = asyncio.Lock()

        # 并发控制（单 GPU 严格串行：同一时刻只允许 1 个 segment 在流水线中）
        self._in_flight_segments = 0
        self._max_in_flight = 1

        # Assignments and resets share one counter: queued results can outlive a session.
        self._session_generation = 0

        # 预计算数据：每个场景的最大 segment 数
        self._max_segments_per_scene: Dict[str, int] = {}

        # 统计
        self.stats = {
            'segments_processed': 0,
            'total_time': 0,
            'sessions_served': 0,
            'max_in_flight_reached': 0,
        }

    async def start(self) -> bool:
        """
        启动串行 Pipeline Worker 进程

        Returns:
            bool: 是否启动成功
        """
        if self.is_running:
            return True

        print(f"[WorkerPool] Starting serial pipeline worker...")

        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass

        # 创建队列（只需 input + results + ready，无内部阶段队列）
        self.q_input = mp.Queue()
        self.q_results = mp.Queue()
        self.q_ready = mp.Queue()

        # Render 配置
        render_config_dict = {
            'final_width': self.config.video_size[1],
            'final_height': self.config.video_size[0],
            'point_size': self.config.point_size,
            'ss_ratio': self.config.ss_ratio,
            'bg_color': self.config.bg_color,
        }

        scene_folders = self.config.scene_folders or []
        precomputed_paths = self.config.precomputed_paths
        seed = 42

        # 提取每个场景的 segment 数量
        if precomputed_paths:
            import torch as _torch
            print(f"[WorkerPool] Extracting segment counts from precomputed data...")
            for scene_folder, latents_path in precomputed_paths.items():
                try:
                    data = _torch.load(latents_path, map_location='cpu', weights_only=False)
                    num_segments = data.get('num_segments', len(data['video_latents']))
                    self._max_segments_per_scene[scene_folder] = num_segments
                    total_frames = 9 + 12 * (num_segments - 1)
                    import os
                    scene_name = os.path.basename(scene_folder)
                    print(f"[WorkerPool]   {scene_name}: {num_segments} segments ({total_frames} frames)")
                    del data
                except Exception as e:
                    print(f"[WorkerPool]   Failed to read {latents_path}: {e}")

        # 启动单个串行 worker 进程
        from .serial_pipeline_worker import serial_pipeline_worker

        worker_config = {
            'render_config': render_config_dict,
            'inference_config_path': self.inference_config_path,
            'scene_folders': scene_folders,
            'scene_configs': self.config.scene_configs,
            'precomputed_paths': precomputed_paths,
            'seed': seed,
        }

        self.processes = [
            mp.Process(
                target=serial_pipeline_worker,
                args=(self.q_input, self.q_results, self.q_ready, worker_config),
                daemon=True
            ),
        ]

        for p in self.processes:
            p.start()

        # 等待 worker 初始化完成（1 个信号）
        logger.info(f"[WorkerPool] Waiting for worker to initialize...")
        timeout = 1200  # 20 分钟超时（DiT 编译可能较慢）

        loop = asyncio.get_event_loop()
        start_time = time.time()

        while True:
            if time.time() - start_time > timeout:
                logger.error(f"Timeout waiting for worker")
                await self.stop()
                return False

            # 检查子进程是否存活
            if not self.processes[0].is_alive():
                logger.error(f"[WorkerPool] Worker process died during initialization")
                await self.stop()
                return False

            try:
                worker_name = await loop.run_in_executor(
                    self._thread_pool,
                    lambda: self.q_ready.get(timeout=1)
                )
                # 检查是否是初始化错误
                if isinstance(worker_name, str) and worker_name.startswith("ERROR:"):
                    logger.error(f"Worker initialization failed: {worker_name}")
                    await self.stop()
                    return False

                logger.info(f"{worker_name} ready")
                break
            except Empty:
                continue

        self.is_running = True
        self.current_scene = None
        logger.info(f"Worker initialized!")
        logger.info(f"Loaded {len(scene_folders)} scenes, "
                    f"{len(self._max_segments_per_scene)} with precomputed data")

        return True


    async def stop(self):
        """停止所有 Worker 进程"""
        if not self.is_running:
            return

        print(f"[WorkerPool] Stopping workers...")

        # 停止结果收集
        if self._result_collector_task:
            self._result_collector_task.cancel()
            try:
                await self._result_collector_task
            except asyncio.CancelledError:
                pass

        # 发送停止信号
        if self.q_input:
            self.q_input.put(None)

        # 等待进程结束
        for p in self.processes:
            p.join(timeout=5)
            if p.is_alive():
                print(f"[WorkerPool] Process {p.pid} still alive, terminating...")
                p.terminate()
                p.join(timeout=2)
                if p.is_alive():
                    print(f"[WorkerPool] Process {p.pid} still alive after terminate, killing...")
                    p.kill()
                    p.join(timeout=1)

        self.is_running = False
        print(f"[WorkerPool] Stopped")

    async def assign_session(self, session: StreamSession) -> bool:
        """
        分配会话到此 Pool

        Args:
            session: 要分配的会话

        Returns:
            bool: 是否分配成功
        """
        if not self.is_running:
            logger.warning(f"[WorkerPool] Cannot assign session {session.session_id}: pool not running")
            return False

        if self.current_session is not None:
            logger.warning(f"[WorkerPool] Cannot assign session {session.session_id}: "
                           f"already serving session {self.current_session.session_id}")
            return False

        # 重置并发控制状态
        self._in_flight_segments = 0
        self.current_session = session
        self.current_scene = session.scene_id
        session.worker_pool = self

        # 🔒 分配唯一 generation，确保与前一个 session 的 generation 不同
        self._session_generation += 1
        session.generation = self._session_generation

        # 根据预计算数据设置 max_segments
        max_seg = self._max_segments_per_scene.get(session.scene_id)
        route = getattr(session, '_recorded_controls', None)
        if route:
            size = session.config.segment_size
            remaining = max(0, len(route) - session.config.first_segment_size)
            route_segments = 1 + (remaining + size - 1) // size
            max_seg = route_segments if max_seg is None else min(max_seg, route_segments)
        if max_seg is not None:
            session.max_segments = max_seg
            total_frames = session.config.first_segment_size + session.config.segment_size * (max_seg - 1)
            if route:
                total_frames = min(len(route), total_frames)
            logger.info(f"[WorkerPool] [Session {session.session_id}] "
                        f"max_segments={max_seg} ({total_frames} frames)")

        # 设置 segment 回调
        session.set_segment_callback(self._on_segment_ready)

        # 启动结果收集任务
        self._result_collector_task = asyncio.create_task(
            self._collect_results()
        )

        # 发送场景切换命令（携带限制覆盖和最新 scene_config，确保在首段 segment 之前生效）
        limit_overrides = getattr(session, 'limit_overrides', {})
        scene_config = self.config.scene_configs.get(session.scene_id, {})
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._thread_pool,
            lambda: self.q_input.put({
                'type': 'switch_scene',
                'scene_folder': session.scene_id,
                'limit_overrides': limit_overrides,
                'scene_config': scene_config,
            })
        )

        self.stats['sessions_served'] += 1
        logger.info(f"Session: {session.session_id} Assigned "
                     f"(scene={session.scene_id}, sessions_served={self.stats['sessions_served']})")

        return True

    async def release_session(self):
        """释放会话"""
        if self.current_session is None:
            return

        session_id = self.current_session.session_id
        self.current_session.worker_pool = None
        self.current_session = None
        self.current_scene = None

        # 停止结果收集
        if self._result_collector_task:
            self._result_collector_task.cancel()
            try:
                await self._result_collector_task
            except asyncio.CancelledError:
                pass
            self._result_collector_task = None

        # 清理并发控制状态
        self._in_flight_segments = 0

        logger.info(f"Session: {session_id} Released")

    def is_available(self) -> bool:
        """检查是否可以接受新会话"""
        return self.is_running and self.current_session is None

    async def _on_segment_ready(self, session: StreamSession, operations: Optional[List] = None):
        """
        Segment 就绪回调 - 从 session 获取最新操作并发送到流水线

        Args:
            session: 会话
            operations: 可选的操作列表（用于首帧触发），如果为 None 则从 session buffer 获取
        """
        if session != self.current_session:
            logger.warning("Ignoring segment ready for non-current session")
            return

        # 🔒 并发控制：使用锁保护
        async with self._segment_lock:
            if session is not self.current_session:
                return
            if session.max_segments is not None and session.current_segment_id >= session.max_segments:
                return
            # 如果已达到最大并发数，不处理（session buffer 会继续积累）
            if self._in_flight_segments >= self._max_in_flight:
                logger.debug(f"Pipeline full "
                             f"({self._in_flight_segments}/{self._max_in_flight}), "
                             f"request pending in session buffer")
                # Keep the pending request until take_operations_for_segment consumes it.
                return

            # 🔥 获取操作：优先使用传入的 operations，否则从 session buffer 获取
            if operations is None:
                operations = await session.take_operations_for_segment()
                if operations is None:
                    logger.debug("Not enough operations in buffer")
                    return
            else:
                logger.debug(f"Using provided operations (count={len(operations)})")

            # 并行模式：立即获取并递增 segment_id
            segment_id = session.current_segment_id
            session.current_segment_id += 1

            # 转换 Operation 类型：SessionOperation -> RenderOperation
            render_operations = [
                RenderOperation(
                    move_x=op.move_x,
                    move_y=op.move_y,
                    look_x=op.look_x,
                    look_y=op.look_y
                )
                for op in operations
            ]

            # 创建 SegmentData
            segment = SegmentData(segment_id=segment_id)
            segment.generation = session.generation
            segment.submit_time = time.time()
            segment.operations_chunk = render_operations
            segment.start_frame_idx = session.current_frame_idx
            session.current_frame_idx += len(operations)
            route = getattr(session, '_recorded_controls', None)
            if route:
                session.current_frame_idx = min(session.current_frame_idx, len(route))
            segment.scene_folder = session.scene_id
            segment.text_prompts = [session.text_prompt]
            segment.client_ts_list = [op.client_ts for op in operations]
            segment.debug_render = session.debug_render

            # 发送到流水线
            await self._send_segment_to_pipeline(segment)

    async def _send_segment_to_pipeline(self, segment: SegmentData):
        """发送 segment 到流水线（需在 _segment_lock 保护下调用）"""
        segment_id = segment.segment_id

        # 并行模式：保持 READY 状态，允许连续触发多个 segment
        self._in_flight_segments += 1

        # 更新统计
        if self._in_flight_segments > self.stats['max_in_flight_reached']:
            self.stats['max_in_flight_reached'] = self._in_flight_segments

        logger.debug(f"Sending segment {segment_id} to pipeline "
                     f"(in_flight: {self._in_flight_segments}/{self._max_in_flight})")

        # 发送到流水线
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._thread_pool,
            lambda: self.q_input.put(segment)
        )
        logger.debug(f"Segment {segment_id} sent to pipeline queue")

    async def _collect_results(self):
        """异步收集流水线结果，含子进程健康监控"""
        loop = asyncio.get_event_loop()
        logger.debug("Result collector started")

        while True:
            try:
                # 检查子进程是否存活
                if self.processes and not self.processes[0].is_alive():
                    logger.error("Worker process died unexpectedly!")
                    # 用 create_task 异步调度，避免在自身 task 内取消自身（死锁）
                    asyncio.create_task(self._handle_worker_crash())
                    break

                # 从结果队列获取
                result = await loop.run_in_executor(
                    self._thread_pool,
                    lambda: self.q_results.get(timeout=1)
                )

                if result is None:
                    logger.debug("Result collector received termination signal")
                    break

                # 检查子进程报告的错误
                if hasattr(result, 'error') and result.error:
                    logger.error(f"Worker reported error for segment {result.segment_id}: {result.error}")

                await self._handle_result(result)

            except Empty:
                continue
            except asyncio.CancelledError:
                logger.warning("Result collector cancelled")
                break
            except Exception as e:
                logger.error(f"Error collecting result: {str(e)}")
                import traceback
                traceback.print_exc()

        logger.debug("Result collector stopped")

    async def _handle_worker_crash(self):
        """Worker 进程崩溃后的清理：标记 pool 停止，通知 SessionManager 关闭当前会话"""
        logger.error("Cleaning up after worker death")
        # 先标记停止，防止新会话被分配进来（is_available() 依赖 is_running）
        self.is_running = False
        if self._on_crash_callback and self.current_session is not None:
            await self._on_crash_callback(self.current_session)

    async def _handle_result(self, result: SegmentData | tuple[int, int]):
        """
        处理流水线输出的结果

        完成后检查 session 是否有待处理请求
        """
        # A small notification can arrive before the decoded frames. Never
        # release the same slot twice, even on a late result after a reset.
        if isinstance(result, tuple):
            generation, segment_id = result
            await self._release_slot(generation, segment_id)
            return
        await self._release_slot(result.generation, result.segment_id, not getattr(result, 'error', None))
        session = self.current_session
        if session is None or result.generation != session.generation:
            return
        if getattr(result, 'error', None):
            await session._broadcast_status({'type': 'error', 'error': 'generation_failed',
                                             'message': str(result.error), 'segment_id': result.segment_id})
            return
        await self._process_result(result)

    async def _release_slot(self, generation, segment_id, schedule=True):
        async with self._segment_lock:
            session = self.current_session
            if session is None or generation != session.generation:
                return
            if not self._in_flight_segments or segment_id != session.current_segment_id - 1:
                return
            self._in_flight_segments -= 1
            pending = schedule and session.has_pending_segment_request()
        if pending:
            await self._on_segment_ready(session)

    def _encode_frame_jpeg(self, frame_np_rgb: np.ndarray) -> bytes:
        """在线程池中编码单帧为 JPEG（CPU 密集型）"""
        frame_bgr = cv2.cvtColor(frame_np_rgb, cv2.COLOR_RGB2BGR)
        _, jpeg_data = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        return jpeg_data.tobytes()

    async def _process_result(self, result: SegmentData):
        """处理流水线输出的结果（按序输出，并行 JPEG 编码）"""
        if self.current_session is None:
            return

        session = self.current_session
        segment_id = result.segment_id

        # 丢弃 recenter 之前的旧 segment
        if result.generation != session.generation:
            print(f"[WorkerPool] Discarding stale segment {segment_id} "
                  f"(gen {result.generation} != {session.generation})")
            return

        # 🔍 时间戳 1：收到结果
        t_receive = time.time()

        # 获取生成的视频（VAE Decoder 输出）
        video_output = result.video_output  # [1, T, C, H, W]

        if video_output is None:
            print(f"[WorkerPool] Segment {segment_id} has no output")
            return

        # 🔍 时间戳 2：开始转换
        t_convert_start = time.time()

        # 转换为帧：[1, T, C, H, W] → [T, C, H, W]
        video = video_output[0]  # [T, C, H, W]
        # The model pads the final batch; only encode frames on the recorded route.
        route = getattr(session, '_recorded_controls', None)
        if route:
            video = video[:max(0, len(route) - result.start_frame_idx)]
        num_frames = video.shape[0]

        # # 预先转换所有帧为 numpy（批量操作，比逐帧快）
        # frames_np = []
        # for frame_idx in range(num_frames):
        #     frame = video[frame_idx]  # [C, H, W]
        #     # frame_np = (frame.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        #     frame_np = (frame.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        #     frames_np.append(frame_np)
        video_uint8 = video if video.dtype == torch.uint8 else (video.detach().float() * 255).clamp(0, 255).to(torch.uint8)
        video_uint8 = video_uint8.permute(0, 2, 3, 1)

        # 4. 一次性搬运整个视频数据到 CPU
        video_np = video_uint8.cpu().numpy()

        # 5. 如果你后续的代码必须要求 frames_np 是一个 list
        frames_np = list(video_np)

        t_convert_end = time.time()
        convert_time = (t_convert_end - t_convert_start) * 1000

        # 🔍 时间戳 3：并行 JPEG 编码
        t_encode_start = time.time()

        loop = asyncio.get_event_loop()
        # 🔧 并行编码所有帧
        encode_futures = [
            loop.run_in_executor(self._encode_pool, self._encode_frame_jpeg, frame_np)
            for frame_np in frames_np
        ]
        jpeg_bytes_list = await asyncio.gather(*encode_futures)

        t_encode_end = time.time()
        encode_time = (t_encode_end - t_encode_start) * 1000

        # 🔍 时间戳 4：发送帧
        t_send_start = time.time()

        for frame_idx, jpeg_bytes in enumerate(jpeg_bytes_list):
            if session is not self.current_session or result.generation != session.generation:
                return
            global_frame_idx = result.start_frame_idx + frame_idx
            # 从 frame_metadata 获取每帧的 camera_pose 和 boundary flags
            meta = {}
            if result.frame_metadata and frame_idx < len(result.frame_metadata):
                meta = result.frame_metadata[frame_idx]
            client_ts = 0.0
            if result.client_ts_list and frame_idx < len(result.client_ts_list):
                client_ts = result.client_ts_list[frame_idx]
            await session.on_frame_generated(
                jpeg_bytes, global_frame_idx,
                client_ts=client_ts,
                camera_pose=meta.get('camera_pose'),
                at_move_boundary=meta.get('at_move_boundary', False),
                at_view_boundary=meta.get('at_view_boundary', False),
                operation=meta.get('operation'),
            )

        t_send_end = time.time()
        send_time = (t_send_end - t_send_start) * 1000

        # Debug: encode and send render frames
        if session.debug_render and result.render_chunk is not None:
            t_render_start = time.time()
            # render_chunk: [1, 3, T, H, W], float32, [-1,1], CPU shared memory
            render_video = result.render_chunk[0, :, :num_frames]  # [3, T, H, W]
            render_video = render_video.permute(1, 2, 3, 0)   # [T, H, W, 3]
            render_uint8 = ((render_video + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
            render_frames_np = list(render_uint8.numpy())

            render_jpeg_list = await asyncio.gather(*[
                loop.run_in_executor(self._encode_pool, self._encode_frame_jpeg, f)
                for f in render_frames_np
            ])

            for ridx, jpeg_bytes in enumerate(render_jpeg_list):
                if session is not self.current_session or result.generation != session.generation:
                    return
                meta = {}
                if result.frame_metadata and ridx < len(result.frame_metadata):
                    meta = result.frame_metadata[ridx]
                client_ts = 0.0
                if result.client_ts_list and ridx < len(result.client_ts_list):
                    client_ts = result.client_ts_list[ridx]
                await session.on_render_frame_generated(
                    jpeg_bytes, 0,
                    client_ts=client_ts,
                    camera_pose=meta.get('camera_pose'),
                    at_move_boundary=meta.get('at_move_boundary', False),
                    at_view_boundary=meta.get('at_view_boundary', False),
                    operation=meta.get('operation'),
                )

            t_render_end = time.time()
            render_time = (t_render_end - t_render_start) * 1000
            print(f"  ├─ RenderDebug: {render_time:.1f}ms ({len(render_frames_np)} frames)")

        if session is not self.current_session or result.generation != session.generation:
            return
        # 🔍 计算总延迟
        t_complete = time.time()
        total_latency = (t_complete - result.submit_time) * 1000
        postproc_time = convert_time + encode_time

        # 五段式详细日志
        timing = result.timing
        if timing:
            inference_time = timing['render'] + timing['encode'] + timing['dit'] + timing['decode']
            result_wait = total_latency - timing['queue'] - inference_time - postproc_time - send_time
            fps = num_frames * 1000 / total_latency if total_latency > 0 else 0
            print(f"[WorkerPool] ⚡ Seg{segment_id}: {num_frames}f {total_latency:.0f}ms {fps:.1f}fps")
            print(f"  ├─ Queue:      {timing['queue']:6.0f}ms  (wait in mp.Queue)")
            print(f"  ├─ Inference:  {inference_time:6.0f}ms  (Render+Encode+DiT+Decode)")
            print('  Stage wall ms:', {k:round(timing[k],1) for k in ('render','encode','dit','decode')})
            print(f"  ├─ ResultWait: {result_wait:6.0f}ms  (GPU done → main process)")
            print(f"  ├─ PostProc:   {postproc_time:6.0f}ms  (Convert+JPEG)")
            print(f"  └─ WsSend:     {send_time:6.0f}ms  (WebSocket send)", flush=True)
        else:
            print(f"[WorkerPool] ⚡ Seg{segment_id}: {num_frames}f {total_latency:.0f}ms "
                  f"({num_frames * 1000 / total_latency:.1f} fps)", flush=True)

        # 更新统计
        self.stats['segments_processed'] += 1
        self.stats['total_time'] += total_latency

        # 通知会话
        timing_detail = None
        if timing:
            timing_detail = {
                'queue': round(timing['queue'], 1),
                'inference': round(inference_time, 1),
                'result_wait': round(max(result_wait, 0), 1),
                'postproc': round(postproc_time, 1),
                'ws_send': round(send_time, 1),
            }
        await session.on_segment_completed(segment_id, num_frames, total_latency,
                                           client_ts_list=result.client_ts_list,
                                           timing_detail=timing_detail)

    async def recenter_session(self, session_id: str):
        """重置会话（recenter）"""
        if self.current_session is None or self.current_session.session_id != session_id:
            return

        session = self.current_session

        # 重置并发控制：generation 递增和计数器清零在同一个锁内，确保原子性
        async with self._segment_lock:
            if self.current_session is not session:
                return
            self._session_generation += 1
            session.generation = self._session_generation
            old_in_flight = self._in_flight_segments
            self._in_flight_segments = 0

        # 重置会话状态
        await session.reset_for_recenter()

        # 发送场景切换命令到 Render Worker（携带限制覆盖和最新 scene_config）
        limit_overrides = getattr(session, 'limit_overrides', {})
        scene_config = self.config.scene_configs.get(session.scene_id, {})
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            self._thread_pool,
            lambda: self.q_input.put({
                'type': 'switch_scene',
                'scene_folder': session.scene_id,
                'limit_overrides': limit_overrides,
                'scene_config': scene_config,
            })
        )

        print(f"[WorkerPool] Session {session_id} recentered "
              f"(generation={session.generation}, released {old_in_flight} stale slots)")
