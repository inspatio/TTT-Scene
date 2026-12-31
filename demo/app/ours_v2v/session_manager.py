"""
SessionManager - 会话管理器

管理所有会话和 GPU Worker Pool 资源，支持：
- 多 GPU 并行
- 会话排队
- 场景缓存
"""

import asyncio
import os
import uuid
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

from .stream_session import StreamSession, SessionState, SessionConfig, Operation
from .worker_pool import WorkerPool, WorkerPoolConfig
from .data_recorder import RecorderManager, RecorderConfig
from .storage import SessionRepository

logger = logging.getLogger(__name__)


class SessionQueueFullError(Exception):
    """等待队列已满，拒绝新连接"""
    pass


@dataclass
class SessionManagerConfig:
    """SessionManager 配置"""
    # 渲染配置（必填，由 server.py 从 config.yaml 传入）
    move_speed: float
    rot_speed: float

    max_active_sessions: int = 1  # 同时最大活跃session数
    max_waiting_queue_size: int = 5  # 等待队列最大深度
    queue_timeout: float = 300.0  # 排队超时（秒）

    # 推理配置
    inference_config_path: str = "ours_v2v/configs/inference_1B3_ema.yaml"
    default_config_path: str = "ours_v2v/configs/default_config.yaml"

    # 场景配置
    scenes_root: str = "/data/scenes"

    # 渲染配置
    video_size: tuple = (480, 832)
    point_size: int = 2
    ss_ratio: float = 1.0
    bg_color: float = 0.0
    sector_radius: float = 1.0  # 移动半径（米）
    sector_angle: float = 180.0  # 单侧角度（180=完整圆）

    # JPEG 编码配置
    jpeg_quality: int = 75  # JPEG 编码质量（1-100）

    # Debug 录制配置
    debug_config: Optional[dict] = None  # Debug 模式配置

    # 开发模式：只加载指定场景
    dev_scenes: Optional[List[str]] = None


class SessionManager:
    _pool: WorkerPool

    """
    会话管理器

    核心职责：
    1. 管理 Worker Pool（单 GPU）
    2. 管理会话生命周期
    3. 会话与 GPU 资源的分配
    4. 超出容量时的排队处理（最多 max_waiting_queue_size 个等待）
    """

    def __init__(self, config: SessionManagerConfig, repository: Optional[SessionRepository] = None):
        self.config = config

        # 会话管理
        self._sessions: Dict[str, StreamSession] = {}
        self._active_count: int = 0  # 当前Active会话数
        self._queue_processor_task: Optional[asyncio.Task] = None
        # 场景缓存
        self._scene_cache: Dict[str, dict] = {}
        # 状态
        self.is_initialized = False
        # 锁
        self._lock = asyncio.Lock()

        # 数据库 repository（可选）
        self._repository = repository

        # 数据录制管理器
        self.recorder_manager: Optional[RecorderManager] = None
        if config.debug_config:
            recorder_config = RecorderConfig.from_dict(config.debug_config)
            if recorder_config.enabled:
                self.recorder_manager = RecorderManager(recorder_config)
                logger.debug(f"[SessionManager] Debug recording enabled: {recorder_config.recordings_dir}")

        # 实例状态上报任务
        self._server_reporter_task: Optional[asyncio.Task] = None

    async def initialize(self):
        """初始化 SessionManager"""
        if self.is_initialized:
            return

        logger.info("SessionManager Initializing...")

        # 先扫描场景，获取所有场景路径
        await self._scan_scenes()

        # 收集所有场景路径和配置
        scene_folders = [info['path'] for info in self._scene_cache.values()]
        logger.debug(f"Found {len(scene_folders)} scenes to pre-load")

        # 构建预计算数据路径映射 {scene_folder: latents_path}
        precomputed_paths = self._build_precomputed_paths(scene_folders)

        scene_configs = {
            info['path']: info['scene_config']
            for info in self._scene_cache.values()
        }

        # 创建 Worker Pool（固定 1 个，GPU 通过 CUDA_VISIBLE_DEVICES 控制）
        pool_config = WorkerPoolConfig(
            scene_folders=scene_folders,
            scene_configs=scene_configs,
            ss_ratio=self.config.ss_ratio,
            point_size=self.config.point_size,
            video_size=self.config.video_size,
            bg_color=self.config.bg_color,
            precomputed_paths=precomputed_paths,
            jpeg_quality=self.config.jpeg_quality,
        )

        self._pool = WorkerPool(
            config=pool_config,
            inference_config_path=self.config.inference_config_path,
        )
        self._pool._on_crash_callback = self._on_worker_crash
        logger.info("Creating WorkerPool")

        # 启动队列处理任务
        self._queue_processor_task = asyncio.create_task(self._process_queue())

        # 预加载：服务启动时就加载所有模型和场景
        if scene_folders:
            logger.info("Starting WorkerPool ...")
            success = await self._pool.start()
            if success:
                logger.info("WorkerPool ready")
            else:
                raise RuntimeError("WorkerPool failed to start")

            logger.debug(f"All workers pre-loaded with {len(scene_folders)} scenes")
        else:
            logger.warning("No scenes found, workers will be loaded on first connection")

        self.is_initialized = True

        # 启动实例状态上报任务
        self._server_reporter_task = asyncio.create_task(self._report_server_status())

    async def shutdown(self):
        """关闭 SessionManager"""
        logger.info("Shutting down...")

        # 停止队列处理
        if self._queue_processor_task:
            self._queue_processor_task.cancel()
            try:
                await self._queue_processor_task
            except asyncio.CancelledError:
                pass

        # 停止实例状态上报（会在 CancelledError 里执行注销）
        if self._server_reporter_task:
            self._server_reporter_task.cancel()
            try:
                await self._server_reporter_task
            except asyncio.CancelledError:
                pass

        # 关闭所有会话
        for session in list(self._sessions.values()):
            await self.close_session(session.session_id)

        # 关闭录制管理器
        if self.recorder_manager:
            await self.recorder_manager.close_all()

        # 停止所有 Worker Pools
        await self._pool.stop()

        self.is_initialized = False
        logger.info("Shutdown complete")

    async def create_session(
            self,
            scene_id: str,
            text_prompt: str = "",
            config: Optional[dict] = None,
            debug_render: bool = False,
            limit_overrides: Optional[dict] = None,
    ) -> dict:
        """
        创建新会话（不触发首段生成，由调用方在 WebSocket 注册后调用 trigger_first_segment）

        Args:
            scene_id: 场景 ID
            text_prompt: 生成提示词
            config: 可选的会话配置
            limit_overrides: 前端传来的限制参数覆盖（sector_radius, sector_angle, view_cone_angle, move_speed, rot_speed）

        Returns:
            dict: 包含 session_id, queued 等

        Raises:
            ValueError: 场景不存在
            RuntimeError: 达到最大会话数
        """
        # 验证场景
        scene_info = await self._get_scene_info(scene_id)
        if scene_info is None:
            raise ValueError(f"Scene '{scene_id}' not found")

        # 每次创建会话时重新读取 scene_config.yaml，支持动态修改
        self._reload_scene_config(scene_id)

        async with self._lock:
            # 并发安全：在锁内检查容量并创建 session
            if self._active_count >= self.config.max_active_sessions:
                pending_count = sum(1 for s in self._sessions.values()
                                    if s.state == SessionState.PENDING)
                if pending_count >= self.config.max_waiting_queue_size:
                    raise SessionQueueFullError()

            # 创建会话
            session_id = str(uuid.uuid4())
            session_config = SessionConfig.from_dict(config or {})

            session = StreamSession(
                session_id=session_id,
                scene_id=scene_info['path'],  # 使用完整路径
                text_prompt=text_prompt,
                config=session_config,
                debug_render=debug_render,
            )
            session.limit_overrides = limit_overrides or {}
            if (config or {}).get('film_route'):
                if 'film_route' not in scene_info:
                    raise ValueError('No recorded path for this scene')
                session._recorded_controls = self._film_routes[scene_id]['operations']
                session.limit_overrides = {'view_cone_angle': 180., 'move_speed': self._film_routes[scene_id]['move_speed']}

            self._sessions[session_id] = session

        # 创建数据录制器（如果启用，在锁外进行避免阻塞）
        if self.recorder_manager:
            recorder = await self.recorder_manager.create_recorder(
                session_id=session_id,
                scene_id=scene_id,
                video_size=(session_config.output_width, session_config.output_height)
            )
            session.data_recorder = recorder

        logger.info(f"Session {session_id[:8]} Created: scene={scene_id}, debug_render={debug_render}, "
                    f"limit_overrides={limit_overrides}")

        # 尝试分配 GPU 资源
        assigned = await self._try_assign_session(session)

        if not assigned:
            # 进入等待状态，不阻塞，由 WebSocket 端点负责等待分配和推送进度
            session.state = SessionState.PENDING
            pending_pos = sum(1 for s in self._sessions.values()
                              if s.state == SessionState.PENDING)
            session.queue_position = pending_pos
            logger.info(f"Session {session_id[:8]} waiting at position {pending_pos}, "
                        f"active_sessions={self._active_count}")

            if self._repository:
                asyncio.create_task(self._repository.record_session_queued(session_id))

            return {
                'session_id': session_id,
                'scene_id': scene_id,
                'queued': True,
                'queue_position': pending_pos,
                'frame_size': {
                    'width': session_config.output_width,
                    'height': session_config.output_height,
                },
            }

        # GPU 已分配，_active_count 已在 _try_assign_session 内递增
        session.state = SessionState.READY
        session.activated_at = time.time()
        logger.info(f"Session {session_id[:8]} GPU assigned ok, state=READY")

        if self._repository:
            asyncio.create_task(self._repository.record_session_created(session_id))

        return {
            'session_id': session_id,
            'scene_id': scene_id,
            'queued': False,
            'frame_size': {
                'width': session_config.output_width,
                'height': session_config.output_height,
            },
        }

    async def trigger_first_segment(self, session_id: str):
        """
        触发首段生成（用于延迟模式，在 WebSocket 客户端注册后调用）

        Args:
            session_id: 会话 ID
        """
        session = self._sessions.get(session_id)
        if session is None:
            return

        # 检查会话是否已关闭
        if session.state == SessionState.CLOSED:
            return

        # 🔒 防护：如果 Seg0 已经通过 push_operations 路径提交，不再重复提交
        if session.current_segment_id != 0:
            logger.info(f"Session {session_id[:8]} Seg0 already submitted "
                        f"(current_segment_id={session.current_segment_id}), skipping trigger_first_segment")
            return

        session.state = SessionState.INITIALIZING
        first_segment_size = session.config.first_segment_size
        static_ops = [Operation() for _ in range(first_segment_size)]

        try:
            # 🔧 直接调用回调，绕过 push_operations 的过滤逻辑
            if session._on_segment_ready:
                session.state = SessionState.READY  # 先设置为 READY
                await session._on_segment_ready(session, static_ops)
            else:
                logger.warning(f"Session {session_id[:8]} No segment callback registered, cannot trigger first segment")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Session {session_id[:8]} Error triggering first segment: {str(e)}")
            import traceback
            traceback.print_exc()

    async def close_session(self, session_id: str) -> bool:
        """
        关闭会话

        Args:
            session_id: 会话 ID

        Returns:
            bool: 是否成功关闭
        """
        session = self._sessions.get(session_id)
        if session is None:
            logger.warning(f"Session {session_id[:8]} close_session called but session not found")
            return False

        elapsed = time.time() - session.created_at
        logger.info(f"Session {session_id[:8]} Closing: state={session.state.value}, "
                    f"lifetime={elapsed:.1f}s, frames={session.total_frames_generated}, "
                    f"segments={session.stats['segments_processed']}, "
                    f"ws_clients={len(session._ws_clients)}")

        # 关闭数据录制器
        if self.recorder_manager and hasattr(session, 'data_recorder') and session.data_recorder:
            await self.recorder_manager.close_recorder(session_id)

        # 释放 GPU 资源
        was_active = session.state != SessionState.PENDING
        if session.worker_pool:
            await session.worker_pool.release_session()

        # 关闭会话
        await session.close()

        # 从管理器移除
        self._sessions.pop(session_id)
        if was_active:
            self._active_count -= 1
        else:
            self._decrement_queue_positions()

        logger.info(f"Session {session_id[:8]} Closed and removed, remaining_sessions={len(self._sessions)}")

        return True

    async def get_session(self, session_id: str) -> Optional[StreamSession]:
        """获取会话"""
        return self._sessions.get(session_id)

    async def recenter_session(self, session_id: str):
        """
        重置会话的相机位置

        触发新的首段渲染，帧通过 WebSocket 广播给客户端。
        """
        session = self._sessions.get(session_id)
        if session is None:
            return

        # 检查会话是否已关闭
        if session.state == SessionState.CLOSED:
            return

        # 委托给 WorkerPool 重置并发控制状态和发送场景切换命令
        if session.worker_pool:
            await session.worker_pool.recenter_session(session_id)

        # 触发新的首段渲染（帧会通过 _broadcast_frame 推给 WebSocket 客户端）
        first_segment_size = session.config.first_segment_size
        static_ops = [Operation() for _ in range(first_segment_size)]

        try:
            await session.push_operations(static_ops)
        except asyncio.CancelledError:
            # 会话被关闭，忽略
            pass

    async def get_scenes(self) -> List[dict]:
        """获取所有可用场景"""
        return list(self._scene_cache.values())

    async def get_scene_thumbnail(self, scene_id: str) -> Optional[bytes]:
        """获取场景缩略图"""
        scene_info = self._scene_cache.get(scene_id)
        if scene_info is None:
            return None

        thumb_path = Path(scene_info['path']) / 'thumb.png'
        if not thumb_path.exists():
            # 尝试其他格式
            for ext in ['jpg', 'jpeg', 'png']:
                thumb_path = Path(scene_info['path']) / f'thumb.{ext}'
                if thumb_path.exists():
                    break
            else:
                return None

        return thumb_path.read_bytes()

    async def _try_assign_session(self, session: StreamSession) -> bool:
        """尝试将会话分配到 Worker Pool"""
        async with self._lock:
            if not self._pool.is_available():
                return False
            success = await self._pool.assign_session(session)
            if success:
                self._active_count += 1
            return success

    async def _process_queue(self):
        """处理等待队列"""
        while True:
            try:
                if any(s.state == SessionState.PENDING for s in self._sessions.values()):
                    await self._activate_next_session()
                await asyncio.sleep(0.5)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"error in queue processor: {str(e)}")
                await asyncio.sleep(1)

    async def _activate_next_session(self):
        """从 _sessions 找最早的 PENDING session 并分配到 pool"""
        async with self._lock:
            if not self._pool.is_available():
                return

            pending = [s for s in self._sessions.values()
                       if s.state == SessionState.PENDING]
            if not pending:
                return

            session = min(pending, key=lambda s: s.created_at)
            session_id = session.session_id

            success = await self._pool.assign_session(session)
            if not success:
                logger.warning(f"Session {session_id[:8]} Pool assignment failed, will retry")
                return  # 下一轮循环重试，无需放回队头

            # 分配成功后再次检查 session 是否还活着（防止 assign 期间被 close_session 清理）
            if session_id not in self._sessions:
                logger.info(f"Session {session_id[:8]} Was closed during assignment, releasing pool")
                await self._pool.release_session()
                return

            self._active_count += 1
            session.state = SessionState.READY
            session.activated_at = time.time()
            session.queue_position = 0
            self._decrement_queue_positions()
            logger.info(f"Session {session_id[:8]} Dequeued and assigned to pool")

    def _decrement_queue_positions(self) -> None:
        """出队后将所有 PENDING session 的 queue_position 各减 1"""
        for s in self._sessions.values():
            if s.state == SessionState.PENDING and s.queue_position > 1:
                s.queue_position -= 1

    def _build_precomputed_paths(self, scene_folders: List[str]) -> Optional[Dict[str, str]]:
        """
        构建 {scene_folder: latents_path} 映射

        直接在每个场景目录下查找 preprocessed.pt 文件。
        """
        mapping = {}
        for scene_folder in scene_folders:
            pt_path = Path(scene_folder) / "preprocessed.pt"
            if pt_path.exists():
                mapping[scene_folder] = str(pt_path)

        if mapping:
            logger.info(f"Found precomputed latents for {len(mapping)}/{len(scene_folders)} scenes")
        else:
            logger.warning(f"No precomputed latents (preprocessed.pt) found in any scene")
            return None

        return mapping

    def _load_scene_config(self, scene_dir: Path) -> dict:
        """从磁盘读取单个场景的 scene_config.yaml，返回配置字典"""
        scene_id = scene_dir.name
        scene_config_path = scene_dir / 'scene_config.yaml'

        sector_radius = self.config.sector_radius
        sector_angle = self.config.sector_angle
        view_cone_angle = 15.0
        lookat = None
        move_speed = self.config.move_speed
        rot_speed = self.config.rot_speed
        walkable_grid = None
        repeat = None
        pause = None
        display_name = None
        free_camera = False

        if scene_config_path.exists():
            try:
                import yaml
                with open(scene_config_path, 'r') as f:
                    scene_config = yaml.safe_load(f)
                    if scene_config:
                        sector_radius = scene_config.get('sector_radius', sector_radius)
                        sector_angle = scene_config.get('sector_angle', sector_angle)
                        view_cone_angle = scene_config.get('view_cone_angle', view_cone_angle)
                        display_name = scene_config.get('display_name')
                        free_camera = scene_config.get('free_camera') is True
                        lookat = scene_config.get('lookat', lookat)
                        move_speed = scene_config.get('move_speed', move_speed)
                        rot_speed = scene_config.get('rot_speed', rot_speed)
                        walkable_grid = scene_config.get('walkable_grid', None)
                        repeat = scene_config.get('repeat', None)
                        # pause: 支持扁平 [s1,e1,s2,e2,...] 或二维 [[s1,e1],[s2,e2],...] 格式
                        raw_pause = scene_config.get('pause', None)
                        if raw_pause:
                            if isinstance(raw_pause[0], (list, tuple)):
                                pause = [list(p) for p in raw_pause]
                            else:
                                pause = [[raw_pause[i], raw_pause[i+1]] for i in range(0, len(raw_pause), 2)]
                        print(f"[SessionManager] Scene {scene_id}: sector_radius={sector_radius}, sector_angle={sector_angle}")
                        print(f"[SessionManager]   View limit: cone_angle={view_cone_angle}, lookat={lookat}")
            except Exception as e:
                logger.error(f"Failed to load scene_config.yaml for {scene_id}: {str(e)}")

        return {
            'display_name': display_name,
            'free_camera': free_camera,
            'sector_radius': sector_radius,
            'sector_angle': sector_angle,
            'view_cone_angle': view_cone_angle,
            'lookat': lookat,
            'move_speed': move_speed,
            'rot_speed': rot_speed,
            'walkable_grid': walkable_grid,
            'repeat': repeat,
            'pause': pause,
        }

    def _reload_scene_config(self, scene_id: str):
        """重新从磁盘读取指定场景的 scene_config.yaml，更新缓存和 worker pool"""
        scene_info = self._scene_cache.get(scene_id)
        if scene_info is None:
            return

        scene_dir = Path(scene_info['path'])
        new_config = self._load_scene_config(scene_dir)
        scene_info['scene_config'] = new_config
        logger.warning(f"Reloaded scene_config for {scene_id}")

        # 同步更新 worker pool 中的 scene_configs
        scene_path = scene_info['path']
        self._pool.config.scene_configs[scene_path] = new_config

    async def _scan_scenes(self):
        """扫描场景目录"""
        scenes_root = Path(self.config.scenes_root)
        import json
        routes = scenes_root.parent/'recorded_route.json'
        self._film_routes = json.loads(routes.read_text()) if self.config.dev_scenes and routes.is_file() else {}
        if not scenes_root.exists():
            logger.error(f"Scenes root not found: {scenes_root}")
            return

        if self.config.dev_scenes:
            logger.warning(f"[Dev mode: only loading scenes {self.config.dev_scenes}")

        folders = (scenes_root / name for name in self.config.dev_scenes) if self.config.dev_scenes else scenes_root.iterdir()
        for scene_dir in folders:
            if not scene_dir.is_dir():
                continue

            geometry=scene_dir/'geometry'
            if not (geometry/'order.json').is_file():
                geometry=Path(os.environ.get('LIVE_ROOT','.'))/'ppt_geometry'/scene_dir.name
            if not (scene_dir/'frames_pcd').exists() and not (geometry/'order.json').is_file():
                continue

            scene_id = scene_dir.name

            # dev_scenes 过滤
            if self.config.dev_scenes and scene_id not in self.config.dev_scenes:
                continue

            # 统计帧数
            pcd_files = list((scene_dir / 'frames_pcd').glob('*.ply'))
            frame_count=len(pcd_files)
            for info_name in ['scene.json','conversion.json']:
                info_file=scene_dir/info_name
                if info_file.is_file():
                    import json
                    info=json.loads(info_file.read_text())
                    frame_count=info.get('frames',info.get('frame_count',frame_count));break

            # 读取场景配置
            scene_config = self._load_scene_config(scene_dir)

            self._scene_cache[scene_id] = {
                **({'film_route': len(self._film_routes[scene_id]['operations'])} if scene_id in self._film_routes else {}),
                'id': scene_id,
                'name': scene_config.get('display_name') or {
                    '1080_00000046': 'Beach',
                    '1080_00000005': 'Robot Kitchen',
                    '1080_00000041': 'Cooking',
                    '1080_00000043': 'Picnic',
                    '1080_00000045': 'Pond',
                    '1080_00000034': 'Castle',
                }.get(scene_id, scene_id),
                'path': str(scene_dir),
                'frame_count': frame_count,
                'thumbnail': f'/api/scenes/{scene_id}/thumbnail',
                'scene_config': scene_config,
            }

    def get_map_data(self, scene_id: str, limit_overrides: Optional[dict] = None) -> Optional[dict]:
        """
        获取场景的可行域 map 数据（供前端调试面板可视化）

        Args:
            scene_id: 场景 ID
            limit_overrides: 前端传来的限制参数覆盖

        Returns:
            dict with map, resolution, rows, cols, initial_pos; or None if scene not found
        """
        scene_info = self._scene_cache.get(scene_id)
        if scene_info is None:
            return None

        scene_config = scene_info['scene_config']
        if scene_config.get('free_camera', False):
            return None
        scene_path = Path(scene_info['path'])

        # 应用 limit_overrides
        sector_radius = scene_config.get('sector_radius', self.config.sector_radius)
        sector_angle = scene_config.get('sector_angle', self.config.sector_angle)
        if limit_overrides:
            sector_radius = limit_overrides.get('sector_radius', sector_radius)
            sector_angle = limit_overrides.get('sector_angle', sector_angle)

        # 读取 initial_pose
        extrinsic_path = scene_path / 'extrinsic.txt'
        if not extrinsic_path.exists():
            logger.warning(f"extrinsic.txt not found for scene {scene_id}")
            return None

        import numpy as np
        data = np.loadtxt(str(extrinsic_path))
        w2c_34 = data[0:3, :4].astype(np.float32)
        w2c = np.vstack([w2c_34, np.array([[0, 0, 0, 1]], dtype=np.float32)])
        initial_pose = np.linalg.inv(w2c)
        initial_pos = initial_pose[:3, 3]

        # 获取 walkable_grid
        walkable_grid = scene_config.get('walkable_grid')
        if walkable_grid:
            # 直接使用 scene_config 中定义的 walkable_grid
            grid_config = walkable_grid
        else:
            # 从扇形参数生成
            from .movement_strategies.grid_strategy import GridStrategy
            grid_config = GridStrategy.generate_sector_map(
                sector_radius=sector_radius,
                sector_angle=sector_angle,
                initial_pose=initial_pose,
            )

        # 解析 map 字符串为 2D int array
        resolution = grid_config.get('resolution', 0.1)
        map_str = grid_config['map']
        rows = [line for line in map_str.strip().split('\n') if line.strip()]
        map_2d = [[int(ch) for ch in row.strip()] for row in rows]

        # 获取 lookat（优先 limit_overrides，其次 scene_config，最后默认值）
        lookat = scene_config.get('lookat', None)
        if limit_overrides:
            lookat = limit_overrides.get('lookat', lookat)
        if lookat is None:
            lookat = [0.0, 0.0, 3.0]

        result = {
            'map': map_2d,
            'resolution': resolution,
            'rows': len(map_2d),
            'cols': len(map_2d[0]) if map_2d else 0,
            'initial_pos': {
                'x': float(initial_pos[0]),
                'y': float(initial_pos[1]),
                'z': float(initial_pos[2]),
            },
            'lookat': {
                'x': float(lookat[0]),
                'y': float(lookat[1]),
                'z': float(lookat[2]),
            },
            'repeat': limit_overrides.get('repeat', scene_config.get('repeat', None)) if limit_overrides else scene_config.get('repeat', None),
            'pause': limit_overrides.get('pause', scene_config.get('pause', None)) if limit_overrides else scene_config.get('pause', None),
        }
        logger.info(f"[get_map_data] Returning keys: {list(result.keys())}, lookat={result.get('lookat')}")
        return result

    async def _get_scene_info(self, scene_id: str) -> Optional[dict]:
        """获取场景信息"""
        return self._scene_cache.get(scene_id)

    async def _on_worker_crash(self, session: 'StreamSession'):
        """Worker 进程崩溃回调：通过标准 close_session 执行完整清理并释放队列"""
        logger.error(f"Worker crashed, closing active session {session.session_id[:8]}")
        await self.close_session(session.session_id)
        # close_session 会：
        # 1. session.close() → 向 WebSocket 客户端发送 FRAME_TYPE_FINAL
        # 2. _active_count -= 1 → 触发 _process_queue() 下一轮激活排队会话
        # 注意：此时 _result_collector_task 已 break 退出，release_session() 中
        # cancel(_result_collector_task) 是 no-op，不会有自取消问题

    def get_queue_stats(self) -> dict:
        """获取当前队列统计信息"""
        _active_states = {SessionState.READY, SessionState.INITIALIZING,
                          SessionState.PROCESSING, SessionState.PAUSED}
        active_sessions = [s for s in self._sessions.values() if s.state in _active_states]
        pending_count = sum(1 for s in self._sessions.values() if s.state == SessionState.PENDING)

        current = active_sessions[0] if active_sessions else None

        # 从活跃会话中读取性能指标
        actual_fps = None
        avg_timing = None
        if current and current.recent_segment_timings:
            timings = current.recent_segment_timings
            keys = timings[0].keys()
            avg_timing = {
                k: round(sum(t[k] for t in timings) / len(timings), 1)
                for k in keys
            }
            total_latency = sum(avg_timing.values())
            if total_latency > 0:
                frames_per_segment = current.current_segment_size
                actual_fps = round((frames_per_segment * 1000) / total_latency, 2)

        return {
            'active_count': len(active_sessions),
            'waiting_count': pending_count,
            'current_session': current.session_id[:8] if current else "",
            'activated_at': int(current.activated_at) if current else None,
            'total_sessions': len(self._sessions),
            'actual_fps': actual_fps,
            'avg_timing': avg_timing,
        }

    async def _report_server_status(self):
        """定时上报实例状态到 server 表（启动注册，每秒更新，停止注销）"""
        import os
        import socket
        name = os.environ.get('INSTANCE_NAME') or socket.gethostname()
        if self._repository:
            await self._repository.register_server(name, self.get_queue_stats())
        try:
            while True:
                await asyncio.sleep(1)
                if self._repository:
                    await self._repository.update_server(name, self.get_queue_stats())
        except asyncio.CancelledError:
            if self._repository:
                await self._repository.unregister_server(name)
