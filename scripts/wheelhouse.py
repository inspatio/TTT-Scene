"""Fetch the pinned Linux packages from a mirror, checking PyPI's BLAKE2b digests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def matches(path, digest):
    if not path.is_file():
        return False
    h = hashlib.blake2b(digest_size=32)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def fetch_packages():
    manifest = Path(__file__).with_name("runtime-linux-cu126.txt")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    dest = cache / "ttt-scene" / hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(entry):
        a, b, rest, name = entry.split("/")
        digest = a + b + rest
        path = dest / name
        if matches(path, digest):
            return path
        with TemporaryDirectory(dir=dest) as tmp:
            pending = Path(tmp) / "download"
            for host in ("mirrors.aliyun.com/pypi", "pypi.tuna.tsinghua.edu.cn", "files.pythonhosted.org"):
                result = subprocess.run([
                    "curl", "-fsSL", "--connect-timeout", "10", "--max-time", "900",
                    "--speed-limit", "1024", "--speed-time", "45", "--retry", "2",
                    "-o", str(pending), f"https://{host}/packages/{entry}",
                ])
                if not result.returncode and matches(pending, digest):
                    pending.replace(path)
                    return path
        raise SystemExit(f"Could not download and verify {name}. Rerun with --mirror.")

    entries = manifest.read_text().splitlines()
    print(f"Checking {len(entries)} packages in {dest}", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        files = list(pool.map(fetch, entries))
    return dest, next(p for p in files if p.name.startswith("flash_attn-"))
