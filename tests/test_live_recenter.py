from pathlib import Path
import runpy
import unittest
from unittest.mock import AsyncMock

# Isolate the session logic from the server package's CUDA imports.
StreamSession = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'demo/app/ours_v2v/stream_session.py'))['StreamSession']


class RecenterTest(unittest.IsolatedAsyncioTestCase):
    async def test_completion_counts_only_the_current_route(self):
        session = StreamSession('test', 'p08')
        session.max_segments = 2
        session._broadcast_status = AsyncMock()
        for _ in range(2):
            session.current_segment_id = 2
            session.current_frame_idx = 11
            await session.on_segment_completed(0, 9, 30)
            messages = session._broadcast_status.call_args_list
            self.assertFalse(any(c.args[0]['type'] == 'completed' for c in messages))
            await session.on_segment_completed(1, 2, 30)
            self.assertEqual([c.args[0] for c in messages if c.args[0]['type'] == 'completed'],
                             [{'type': 'completed', 'total_segments': 2, 'total_frames': 11}])
            await session.reset_for_recenter()
            session._broadcast_status.reset_mock()
        self.assertEqual(session.stats['segments_processed'], 4)
