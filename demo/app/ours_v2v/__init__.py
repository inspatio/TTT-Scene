"""
ours_v2v 实时推理模块

提供基于扩散模型的实时视频生成服务，支持：
- 多会话管理
- 多 GPU 并行
- 流式帧输出
"""

from .session_manager import SessionManager
from .stream_session import StreamSession, Operation

__all__ = ['SessionManager', 'StreamSession', 'Operation']
