"""Exercise resume and integrity checks without downloading model weights."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from scripts import download_assets as assets


class DownloadTest(unittest.TestCase):
    def test_interrupted_transfer(self):
        payload = b'a' * 1048576 + b'final block'
        received = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                received.append(self.headers.get('Range'))
                if len(received) == 1:
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:1048576])
                    return
                self.send_response(206)
                self.send_header('Content-Range', f'bytes 1048576-{len(payload)-1}/{len(payload)}')
                self.end_headers()
                self.wfile.write(payload[1048576:])

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                dest = Path(tmp) / 'weights'
                url = f'http://127.0.0.1:{server.server_port}/weights'
                assets.download(url, dest, hashlib.sha256(payload).hexdigest())
                self.assertEqual(received, [None, 'bytes=1048576-'])
                self.assertEqual(dest.read_bytes(), payload)
            finally:
                server.shutdown()
                thread.join()

    def test_bad_download_does_not_replace_weights(self):
        with tempfile.TemporaryDirectory() as tmp, patch('time.sleep'):
            dest = Path(tmp) / 'weights'
            dest.write_bytes(b'previous')
            with patch('urllib.request.urlopen') as request:
                response = request.return_value.__enter__.return_value
                response.status = 200
                response.headers = {}
                response.read.side_effect = [b'bad', b''] * 4
                with self.assertRaisesRegex(SystemExit, 'SHA-256 mismatch'):
                    assets.download('https://example.org/weights', dest, '0' * 64)
            self.assertEqual(dest.read_bytes(), b'previous')
