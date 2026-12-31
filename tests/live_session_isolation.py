"""Regression: a late result after Reset must never enter the next connection."""
import asyncio
import os
from pathlib import Path
from queue import Queue
import sys
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'demo/app')]
from ttt_scene.bootstrap import setup
setup()
from ours_v2v.pipeline_cache import SegmentData
from ours_v2v.stream_session import Operation, SessionState, StreamSession
from ours_v2v.worker_pool import WorkerPool, WorkerPoolConfig


async def main():
    os.environ['LIVE_ROOT'] = str(ROOT / 'demo')
    pool = WorkerPool(WorkerPoolConfig(), '')
    pool.q_input = Queue()
    pool.is_running = True
    pool._collect_results = AsyncMock()  # Deliver results in a controlled order below.
    pool._process_result = AsyncMock()
    try:
        a = StreamSession('a', 'orbit11906')
        b = StreamSession('b', 'orbit11906')
        assert await pool.assign_session(a)
        old = SegmentData(0, generation=a.generation)
        await pool.recenter_session('a')
        late = SegmentData(0, generation=a.generation)
        await pool.release_session()
        assert await pool.assign_session(b)
        current = SegmentData(0, generation=b.generation)
        b.current_segment_id = 1
        pool._in_flight_segments = 1
        for result in (old, late):
            await pool._handle_result(result)
            pool._process_result.assert_not_awaited()
            assert pool._in_flight_segments == 1
        await pool._handle_result(current)
        pool._process_result.assert_awaited_once_with(current)
        assert pool._in_flight_segments == 0
        b.state = SessionState.READY
        await b.push_operations([Operation() for _ in range(12)])
        assert b.current_segment_id == 2 and pool._in_flight_segments == 1
        await b.push_operations([Operation() for _ in range(12)])
        assert b.has_pending_segment_request()
        await pool._handle_result((a.generation, 1))
        assert b.current_segment_id == 2
        pool.q_results = Queue()
        pool.q_results.put((b.generation, 1))
        pool.q_results.put(None)
        await WorkerPool._collect_results(pool)
        assert b.current_segment_id == 3 and not b.has_pending_segment_request()
        await pool._handle_result(SegmentData(1, generation=b.generation))
        assert pool._in_flight_segments == 1
        await pool._handle_result(SegmentData(2, generation=b.generation))
        assert pool._in_flight_segments == 0
        print('SESSION_ISOLATION_PASSED', old.generation, late.generation, current.generation)
    finally:
        await pool.release_session()
        pool._thread_pool.shutdown()
        pool._encode_pool.shutdown()


if __name__ == '__main__':
    asyncio.run(main())
