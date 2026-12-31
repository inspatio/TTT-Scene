#!/usr/bin/env python3
"""
RTVM Realtime Server
集成 ours_v2v GPU 推理模块的实时视频生成服务
"""

import sys
import os
from ttt_scene.bootstrap import setup
setup()
import asyncio
import json
import logging
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, Response
import uvicorn

# 确保 ours_v2v 模块可以被导入
RTVM_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(RTVM_ROOT))

# 配置
CONFIG_PATH = Path(os.environ.get('RTVM_CONFIG_PATH', str(RTVM_ROOT / "config.yaml")))
with open(CONFIG_PATH, 'r') as f:
    CONFIG = yaml.safe_load(f)

# 配置日志
_log_cfg = CONFIG.get('logging', {})
logging.basicConfig(
    level=getattr(logging, _log_cfg.get('level', 'INFO').upper(), logging.INFO),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
# 抑制 uvicorn access 日志里的噪音（WebSocket ping/pong 等）
logging.getLogger('uvicorn.access').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# GPU SessionManager（延迟初始化）
gpu_session_manager = None

# DB SessionRepository（延迟初始化）
session_repo = None


def get_session_manager_config():
    """从配置文件构建 SessionManagerConfig"""
    from ours_v2v.session_manager import SessionManagerConfig

    ours_v2v_cfg = CONFIG.get('ours_v2v', {})
    render_cfg = CONFIG.get('render', {})
    debug_cfg = CONFIG.get('debug', {})
    streaming_cfg = CONFIG.get('streaming', {})

    return SessionManagerConfig(
        max_active_sessions=ours_v2v_cfg.get('max_active_sessions', 1),
        max_waiting_queue_size=ours_v2v_cfg.get('max_waiting_queue_size', 5),
        queue_timeout=ours_v2v_cfg.get('queue_timeout', 300.0),
        inference_config_path=os.environ.get(
            'RTVM_INFERENCE_CONFIG_PATH',
            str(RTVM_ROOT / "ours_v2v" / "configs" / "inference_1B3_ema.yaml")
        ),
        default_config_path=os.environ.get(
            'RTVM_DEFAULT_CONFIG_PATH',
            str(RTVM_ROOT / "ours_v2v" / "configs" / "default_config.yaml")
        ),
        scenes_root=ours_v2v_cfg.get('scenes_root', '/data/scenes'),
        video_size=(render_cfg.get('height', 480), render_cfg.get('width', 832)),
        point_size=render_cfg.get('point_size', 2),
        ss_ratio=render_cfg.get('ss_ratio', 1.0),
        move_speed=render_cfg.get('move_speed', 0.03),
        rot_speed=render_cfg.get('rot_speed', 0.8),
        bg_color=render_cfg.get('bg_color', 0.0),
        jpeg_quality=streaming_cfg.get('jpeg_quality', 75),
        debug_config=debug_cfg if debug_cfg.get('enabled', False) else None,
        dev_scenes=ours_v2v_cfg.get('dev_scenes', None),
    )


# ==================== Lifespan ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global gpu_session_manager, session_repo

    logging.info("Starting up...")

    # Uvicorn handles termination and resumes this lifespan to close the pool.
    try:
        from ours_v2v.session_manager import SessionManager
        config = get_session_manager_config()
        gpu_session_manager = SessionManager(config, repository=session_repo)
        await gpu_session_manager.initialize()
        logging.info("GPU SessionManager initialized")
    except Exception as e:
        logging.error(f"Failed to initialize GPU SessionManager: {str(e)}")
        import traceback
        traceback.print_exc()
        gpu_session_manager = None
        raise

    yield

    logging.info("Shutting down...")
    if gpu_session_manager:
        await gpu_session_manager.shutdown()
    if session_repo:
        await session_repo.close()


# FastAPI app
app = FastAPI(title="RTVM Realtime Server", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
static_dir = RTVM_ROOT / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# 检查是否有构建后的前端
FRONTEND_DIST = RTVM_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/world/assets", StaticFiles(directory=assets_dir), name="assets")


# ==================== HTTP Routes ====================

@app.get("/world/favicon.png")
async def world_favicon():
    """Favicon for /world/ path"""
    favicon_path = RTVM_ROOT / "frontend" / "dist" / "favicon.png"
    if favicon_path.exists():
        return FileResponse(favicon_path, media_type="image/png")
    raise HTTPException(status_code=404)


@app.get("/favicon.svg")
async def favicon():
    """Favicon"""
    favicon_path = RTVM_ROOT / "frontend" / "dist" / "favicon.svg"
    if favicon_path.exists():
        return FileResponse(favicon_path, media_type="image/svg+xml")
    public_favicon = RTVM_ROOT / "frontend" / "public" / "favicon.svg"
    if public_favicon.exists():
        return FileResponse(public_favicon, media_type="image/svg+xml")
    raise HTTPException(status_code=404)


@app.get("/world/", response_class=HTMLResponse)
@app.get("/world", response_class=HTMLResponse)
async def world_index():
    """World 前端入口"""
    dist_html = RTVM_ROOT / "frontend" / "dist" / "index.html"
    if dist_html.exists():
        return FileResponse(dist_html)
    raise HTTPException(status_code=404, detail="Frontend not built")


@app.get("/", response_class=HTMLResponse)
async def index():
    """主页 - 重定向到 /world/"""
    return HTMLResponse(content="""
    <html>
    <head>
        <meta http-equiv="refresh" content="0; url=/world/" />
    </head>
    <body style="font-family: sans-serif; padding: 40px; text-align: center;">
        <p>Redirecting to <a href="/world/">/world/</a>...</p>
    </body>
    </html>
    """, status_code=200)


@app.get("/socket.io/")
async def socket_io_stub():
    """静默处理 Socket.IO 轮询请求（避免日志污染）"""
    return Response(status_code=404)


@app.get("/api/scenes")
async def get_scenes(request: Request):
    """获取场景列表"""
    if not gpu_session_manager:
        raise HTTPException(status_code=503, detail="GPU service not available")

    # 记录国内/国外访问
    client_ip = request.headers.get("x-real-ip") or request.client.host
    is_cn = (client_ip != "47.86.60.27")
    if session_repo:
        asyncio.ensure_future(session_repo.record_visit(is_cn))

    scenes = await gpu_session_manager.get_scenes()
    return {"scenes": scenes}


@app.get("/api/scenes/{scene_id}/thumbnail")
async def get_scene_thumbnail(scene_id: str):
    """获取场景缩略图"""
    if not gpu_session_manager:
        raise HTTPException(status_code=503, detail="GPU service not available")

    thumb_data = await gpu_session_manager.get_scene_thumbnail(scene_id)
    if thumb_data is None:
        # 返回默认缩略图
        default_thumb = RTVM_ROOT / "static" / "default_thumb.png"
        if default_thumb.exists():
            return FileResponse(default_thumb)
        raise HTTPException(status_code=404, detail="Thumbnail not found")

    return Response(content=thumb_data, media_type="image/png")


@app.get("/api/config")
async def get_config():
    """获取前端配置"""
    return {
        "render": CONFIG.get('render', {}),
        "gpu_enabled": gpu_session_manager is not None,
    }

@app.get("/api/health")
async def get_health():
    """获取健康检查状态"""
    return {"status": "healthy"}


@app.get("/api/servers")
async def get_servers():
    """获取所有在线实例的状态列表（供 dashboard 多实例汇总展示）"""
    if not session_repo:
        return {"servers": []}
    servers = await session_repo.list_servers()
    return {"servers": servers}


@app.get("/api/stats/sessions")
async def get_session_stats():
    """今日/全量会话统计"""
    if not session_repo:
        return {"total": 0, "today": 0}
    total, today = await asyncio.gather(
        session_repo.count_total(),
        session_repo.count_today(),
    )
    return {"total": total, "today": today}


@app.get("/api/stats/visits")
async def get_visit_stats():
    """国内/国外访问统计"""
    if not session_repo:
        return {"cn": 0, "ext": 0}
    return await session_repo.get_visit_stats()


@app.get("/api/stats/hourly")
async def get_hourly_stats(dates: str, type: str = "session"):
    if not session_repo:
        return {"data": [], "granularity": "hourly"}

    date_list   = [d.strip() for d in dates.split(",") if d.strip()]
    create_type = 1 if type != "waiting" else 2

    if len(date_list) == 1:
        date_str = date_list[0]
        hour_map = await session_repo.hourly_stats(date_str, create_type)
        data = [{"date": date_str, "hour": h, "count": hour_map.get(h, 0)} for h in range(24)]
        return {"data": data, "granularity": "hourly"}
    else:
        data = [
            {"date": d, "count": await session_repo.daily_count(d, create_type)}
            for d in date_list
        ]
        return {"data": data, "granularity": "daily"}



# ==================== WebSocket ====================

@app.websocket("/ws/frames")
async def websocket_frames(websocket: WebSocket):
    """
    WebSocket 帧推流端点（唯一的前端连接入口）

    协议：
    - 前端发送 {type: 'start', scene: 'xxx'} 创建/切换会话
    - 前端发送 {type: 'control', ...} 控制相机
    - 后端推送 binary JPEG 帧
    - 后端推送 {type: 'status/queue_status/error', ...} 状态消息
    """
    from ours_v2v.stream_session import SessionState, Operation

    await websocket.accept()
    client_host = websocket.client.host if websocket.client else "unknown"
    client_port = websocket.client.port if websocket.client else 0
    ws_tag = f"{client_host}:{client_port}"
    logger.info(f"[WS] Client connected (remote={ws_tag})")

    session_id: Optional[str] = None
    _pending_task: Optional[asyncio.Task] = None

    async def _cleanup_current_session():
        """清理当前会话"""
        nonlocal session_id, _pending_task

        # 取消排队等待任务
        if _pending_task and not _pending_task.done():
            logger.info(f"[WS:{ws_tag}] Cancelling pending task for session {session_id[:8]}")
            _pending_task.cancel()
            try:
                await _pending_task
            except (asyncio.CancelledError, Exception):
                pass
            _pending_task = None

        # 清理会话
        if session_id and gpu_session_manager:
            sid = session_id
            session_id = None  # 先清空，避免重复清理
            logger.info(f"[WS:{ws_tag}] Cleaning up session {sid}")

            session = await gpu_session_manager.get_session(sid)
            if session:
                await session.remove_ws_client(websocket)
            await gpu_session_manager.close_session(sid)
            logger.info(f"[WS:{ws_tag}] Session {sid} cleaned up")

    async def _wait_and_trigger(sid: str):
        """后台任务：排队等待 GPU 分配 + 触发首段生成"""
        nonlocal session_id
        try:
            session = await gpu_session_manager.get_session(sid)
            if not session:
                return

            # 排队等待（带超时）
            if session.state == SessionState.PENDING:
                queue_timeout = gpu_session_manager.config.queue_timeout
                elapsed = 0.0

                if session.queue_position > 0:
                    await websocket.send_json({
                        "type": "queue_status",
                        "status": "waiting",
                        "position": session.queue_position,
                    })

                while session.state == SessionState.PENDING:
                    await asyncio.sleep(1.0)
                    elapsed += 1.0

                    if elapsed >= queue_timeout:
                        logger.warning(f"[WS:{ws_tag}] [Session {sid}] Queue timeout after {int(elapsed)}s")
                        await websocket.send_json({
                            "type": "error",
                            "error": "queue_timeout",
                            "message": f"waiting in queue timed out after {int(elapsed)} seconds. Please try again later.",
                        })
                        # 显式清理超时的 session
                        try:
                            await gpu_session_manager.close_session(sid)
                        except Exception as e:
                            logger.warning(f"[WS:{ws_tag}] Error closing timed-out session {sid}: {e}")
                        session_id = None
                        return

                    if session.queue_position > 0:
                        await websocket.send_json({
                            "type": "queue_status",
                            "status": "waiting",
                            "position": session.queue_position,
                        })

                # 分配成功
                logger.info(f"[WS:{ws_tag}] [Session {sid[:8]}] GPU assigned after {elapsed:.1f}s in queue")
                await websocket.send_json({
                    "type": "queue_status",
                    "status": "active",
                })

            # 触发首段生成
            await gpu_session_manager.trigger_first_segment(sid)
        except asyncio.CancelledError:
            # 任务被取消（场景切换），不做任何清理，由 _cleanup_current_session 处理
            raise

    async def _handle_start(scene_id: str, debug_render: bool = False, limit_overrides: dict = None, film_route=False):
        """处理 start 消息：创建会话 + 启动后台排队/触发任务"""
        nonlocal session_id, _pending_task

        logger.info(f"[WS:{ws_tag}] Start request: scene={scene_id}, debug_render={debug_render}")

        # 关闭旧 session
        await _cleanup_current_session()

        # 创建会话
        result = await gpu_session_manager.create_session(scene_id, debug_render=debug_render, limit_overrides=limit_overrides, config={'film_route': film_route})
        session_id = result["session_id"]

        await websocket.send_json({
            "type": "status",
            "message": f"Session created for scene: {scene_id}",
            "session_id": session_id
        })

        session = await gpu_session_manager.get_session(session_id)
        if not session:
            logger.error(f"[WS:{ws_tag}] Session {session_id[:8]} not found after creation")
            return

        # 先注册 WebSocket 客户端，确保后续所有帧都能广播到
        await session.add_ws_client(websocket)
        logger.info(f"[WS:{ws_tag}] WebSocket registered to session {session_id[:8]}")

        # 发送 map_data（每次都发，不再依赖 debug_render）
        try:
            map_data = gpu_session_manager.get_map_data(scene_id, limit_overrides=limit_overrides)
            if map_data:
                await websocket.send_json({
                    "type": "map_data",
                    **map_data,
                })
                logger.info(f"[WS:{ws_tag}] Sent map_data ({map_data['rows']}x{map_data['cols']})")
        except Exception as e:
            logger.warning(f"[WS:{ws_tag}] Failed to send map_data: {e}")

        # 启动后台任务处理排队等待和首段触发（不阻塞消息循环）
        _pending_task = asyncio.create_task(_wait_and_trigger(session_id))

    try:
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=1.0
                )
                msg = json.loads(data)

                if msg.get("type") == "start":
                    scene_id = msg.get("scene")
                    debug_render = msg.get("debug_render", False)
                    # 提取前端传来的限制参数覆盖
                    limit_overrides = {}
                    for key in ('sector_radius', 'sector_angle', 'view_cone_angle', 'move_speed', 'rot_speed'):
                        if key in msg:
                            limit_overrides[key] = float(msg[key])
                    if 'repeat' in msg:
                        limit_overrides['repeat'] = int(msg['repeat'])
                    if 'lookat' in msg:
                        limit_overrides['lookat'] = [float(v) for v in msg['lookat']]
                    if 'pause' in msg:
                        # 前端传来扁平数组 [s1,e1,s2,e2,...]，转为二维 [[s1,e1],[s2,e2],...]
                        flat = [int(v) for v in msg['pause']]
                        limit_overrides['pause'] = [[flat[i], flat[i+1]] for i in range(0, len(flat), 2)]
                    if scene_id and gpu_session_manager:
                        try:
                            await _handle_start(scene_id, debug_render=debug_render, limit_overrides=limit_overrides, film_route=msg.get('film_route') is True)
                        except WebSocketDisconnect:
                            # Client already disconnected (e.g. rapid scene switching),
                            # don't attempt to send error back — just let the outer handler clean up
                            raise
                        except Exception as e:
                            from ours_v2v.session_manager import SessionQueueFullError
                            try:
                                if isinstance(e, SessionQueueFullError):
                                    await websocket.send_json({
                                        "type": "error",
                                        "error": "queue_full",
                                        "message": "Server busy, too many sessions in queue. Please try again later.",
                                    })
                                else:
                                    await websocket.send_json({
                                        "type": "error",
                                        "error": "load_failed",
                                        "message": str(e)
                                    })
                            except Exception:
                                # WebSocket already closed, can't send error — silently ignore
                                logger.debug(f"[WS:{ws_tag}] Could not send error to client (connection closed): {e}")

                elif msg.get("type") == "control":
                    if session_id and gpu_session_manager:
                        session = await gpu_session_manager.get_session(session_id)
                        if session:
                            # recenter
                            if msg.get("recenter"):
                                await gpu_session_manager.recenter_session(session_id)
                                continue

                            # 解析操作
                            client_ts = msg.get("ts", 0.0)
                            if "operations" in msg:
                                operations = [Operation.from_dict(op) for op in msg["operations"]]
                            else:
                                move_local = msg.get("move_local", [0, 0, 0])
                                look_delta = msg.get("look_delta", [0, 0])
                                operations = [Operation(
                                    move_x=move_local[0],
                                    move_y=move_local[2],
                                    look_x=look_delta[0],
                                    look_y=look_delta[1],
                                    client_ts=client_ts
                                )]

                            # 操作统计在 session.stats 中，性能报告会显示
                            await session.push_operations(operations)

            except asyncio.TimeoutError:
                continue

    except WebSocketDisconnect:
        logger.info(f"[WS:{ws_tag}] Client disconnected (session={session_id[:8] if session_id else 'None'})")
    except Exception as e:
        logger.exception(f"[WS:{ws_tag}] Unexpected error: {e}")
    finally:
        logger.info(f"[WS:{ws_tag}] Finalizing connection cleanup (session={session_id[:8] if session_id else 'None'})")
        await _cleanup_current_session()


# ==================== Main ====================

def main():
    """启动服务器"""
    host = CONFIG['server']['host']
    port = int(os.environ.get('PORT', CONFIG['server']['port']))  # 转换为整数

    print("=" * 60)
    print("RTVM Realtime Server")
    print("=" * 60)
    print(f"  Server:        http://{host}:{port}")
    gpu_cfg = CONFIG.get('ours_v2v', {})
    print(f"  GPU:           CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'default 0')}")
    print(f"  Max Active:    {gpu_cfg.get('max_active_sessions', 1)}")
    print(f"  Max Queue:     {gpu_cfg.get('max_waiting_queue_size', 5)}")
    print(f"  Scenes Root:   {gpu_cfg.get('scenes_root', '/data/scenes')}")
    print("=" * 60)

    # 自定义日志配置：过滤 socket.io 404 请求
    class SocketIOFilter(logging.Filter):
        def filter(self, record):
            # 过滤掉 socket.io 的 404 请求日志
            if hasattr(record, 'getMessage'):
                msg = record.getMessage()
                if '/socket.io/' in msg and '404' in msg:
                    return False
                # 过滤掉监控面板API，避免频繁访问时日志过多
                if '/api/servers' in msg or '/api/stats/sessions' in msg or '/api/stats/visits' in msg or '/api/stats/hourly' in msg:
                    return False
            return True

    # 配置 uvicorn 日志
    log_config = uvicorn.config.LOGGING_CONFIG
    log_config["formatters"]["access"]["fmt"] = '%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'

    # 添加过滤器到 access logger
    logging.getLogger("uvicorn.access").addFilter(SocketIOFilter())

    # The stream already carries JPEGs. Avoid compressing every frame again.
    uvicorn.run(app, host=host, port=port, log_config=log_config, ws_per_message_deflate=False)


if __name__ == "__main__":
    main()
