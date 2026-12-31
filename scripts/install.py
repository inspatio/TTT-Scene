"""Install and verify TTT-Scene in the activated Linux Conda environment."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
OMEGA = "https://codeload.github.com/facebookresearch/vggt-omega/zip/39a0cb8af88554f15ddcb5354cd52bde588fa014"
OMEGA_SHA = "fc39c6942a7eb2867457f060d2c902aa5c5ec94bd2434e58e10e122fb1b6c145"


def installed(name, version):
    try:
        return metadata.version(name) == version
    except metadata.PackageNotFoundError:
        return False


def has_omega():
    if not installed("vggt-omega", "0.0.1"):
        return False
    source = json.loads(metadata.distribution("vggt-omega").read_text("direct_url.json") or "{}")
    return source.get("archive_info", {}).get("hashes", {}).get("sha256") == OMEGA_SHA


def run(label, *args, executable=PYTHON):
    print(f"\n==> {label}", flush=True)
    result = subprocess.run([executable, *args], cwd=ROOT)
    if result.returncode:
        if label in ("Runtime dependencies", "PyTorch for CUDA 12.6", "FlashAttention-2") and "--no-index" not in args:
            raise SystemExit(f"{label} failed. If PyPI timed out or pip found no matching "
                             "distribution, retry with: python scripts/install.py --mirror")
        raise SystemExit(f"{label} failed. Fix the error above and rerun python scripts/install.py.")


def cuda_build_env():
    env = os.environ.copy()
    env["CUDA_HOME"] = sys.prefix
    env.setdefault("MAX_JOBS", "4")
    env["FLASH_ATTENTION_FORCE_BUILD"] = "TRUE"
    # Conda supplies the compiler; the PyTorch wheels supply the math headers.
    target = Path(sys.prefix) / "targets" / "x86_64-linux"
    nvidia = Path(sysconfig.get_path("purelib")) / "nvidia"
    includes = [target / "include", *sorted(nvidia.glob("*/include"))]
    for key, paths in (("CPATH", includes), ("LIBRARY_PATH", [target / "lib"])):
        dirs = [str(path) for path in paths if path.is_dir()]
        if env.get(key):
            dirs.append(env[key])
        if dirs:
            env[key] = os.pathsep.join(dirs)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", action="store_true", help="Use verified PyPI mirrors (requires curl).")
    options = parser.parse_args()
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "x86_64", (3, 10)):
        raise SystemExit("Use the Linux x86-64 Python 3.10 environment from the README.")
    prefix = Path(sys.prefix)
    nvcc = prefix / "bin/nvcc"
    if not nvcc.is_file() or "release 12.6," not in subprocess.check_output([nvcc, "-V"], text=True):
        raise SystemExit("Activate the Conda environment with cuda-nvcc=12.6 from the README.")

    os.environ.setdefault("PIP_RETRIES", "6")
    os.environ.setdefault("PIP_TIMEOUT", "120")
    os.environ.setdefault("PIP_RESUME_RETRIES", "6")
    pip = ("-m", "pip", "install")
    sources = ()
    flash = "flash-attn==2.8.3"
    if options.mirror:
        from wheelhouse import fetch_packages
        folder, flash = fetch_packages()
        sources = ("--no-index", "--find-links", str(folder))
    if not (installed("torch", "2.10.0+cu126") and installed("torchvision", "0.25.0+cu126")):
        run("PyTorch for CUDA 12.6", *pip, *sources, "-r", "scripts/torch-cu126.txt")
    # MoviePy and antlr4 also use setuptools; avoid downloading it for each build.
    os.environ.setdefault("UV_HTTP_TIMEOUT", "120")
    os.environ.setdefault("UV_HTTP_RETRIES", "6")
    uv = prefix / "bin/uv"
    args = ("--no-build-isolation", "-r", "requirements.txt",
            "torch==2.10.0+cu126", "torchvision==0.25.0+cu126")
    args += sources
    if uv.is_file():
        run("Runtime dependencies", "pip", "install", "--python", PYTHON, *args, executable=uv)
    else:
        run("Runtime dependencies", *pip, *args)
    if not has_omega():
        run("VGGT-Omega", *pip, "--no-build-isolation", "--no-deps", "--force-reinstall",
            f"vggt-omega @ {OMEGA}#sha256={OMEGA_SHA}")
    if not installed("flash-attn", "2.8.3"):
        os.environ.update(cuda_build_env())
        print(f"Building FlashAttention-2 with MAX_JOBS={os.environ['MAX_JOBS']}. "
              "The first build can take over an hour.", flush=True)
        run("FlashAttention-2", *pip, *sources, "--no-build-isolation", "--no-binary", "flash-attn",
            str(flash))
    run("Dependency check", "-m", "pip", "check")
    run("Import check", "-c", "import torch, torchvision, flash_attn, vggt_omega, cv2, diffusers, transformers")
    print("TTT-Scene installation complete.")


if __name__ == "__main__":
    main()
