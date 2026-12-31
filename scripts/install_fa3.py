"""Build the Hopper kernels used by TTT-Scene 14B."""
import subprocess
import sys

from install import cuda_build_env


def main():
    env = cuda_build_env()
    # BF16, 128 channels per head. Keep split and variable-length attention.
    for option in (
        "BACKWARD", "SM80", "FP16", "FP8", "PAGEDKV", "APPENDKV", "SOFTCAP",
        "HDIM64", "HDIM96", "HDIM192", "HDIM256", "HDIMDIFF64", "HDIMDIFF192",
    ):
        env["FLASH_ATTENTION_DISABLE_" + option] = "TRUE"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "./tmp/flash-attention/hopper",
         "--no-build-isolation"], env=env, check=True,
    )


if __name__ == "__main__":
    main()
