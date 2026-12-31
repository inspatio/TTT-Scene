<h1 align="center">TTT-Scene: Persistent Scene Memory for Real-Time Interactive 4D Scene Generation</h1>

<p align="center">Official inference code for <strong>TTT-Scene 14B</strong>.</p>

<p align="center"><a href="https://inspatio.github.io/ttt-scene/">Project Page</a> &nbsp;|&nbsp; <a href="https://inspatio.github.io/ttt-scene/assets/TTT-Scene.pdf">Paper PDF</a> &nbsp;|&nbsp; <a href="https://huggingface.co/inspatio/TTT-Scene">Hugging Face</a> &nbsp;|&nbsp; <a href="#quick-start">Quick Start</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a></p>

![First visits and revisits in a dynamic scene, followed by two users exploring from the same saved memory.](assets/teaser.png)

TTT-Scene lets you explore beyond the frame of a reference image or video and revisit what the model generated. It combines a fixed-size test-time training (TTT) state with earlier frames selected by camera coverage. Save the state and frames once, then explore the same scene along different paths.

<details>
<summary>How scene memory works</summary>

<img src="assets/pipeline.png" alt="Four-step video generation with parallel TTT and history attention at each generator layer." width="100%">

</details>

## Installation

Use Linux x86-64 with Conda, Git, a C++ compiler, a BF16-capable NVIDIA GPU and a driver compatible with CUDA 12.6. From the repository root, run:

```bash
conda create -n ttt_scene -y --override-channels -c conda-forge \
  python=3.10 pip uv 'setuptools>=68,<81' wheel ninja \
  cuda-nvcc=12.6 cuda-cudart-dev=12.6 'ffmpeg=*=gpl_*'
conda activate ttt_scene
python scripts/install.py
```

The installer downloads PyTorch for CUDA 12.6, builds VGGT-Omega and FlashAttention-2, and checks the environment. The first FlashAttention-2 build can take over an hour. It uses four parallel jobs by default. To limit memory use, run `MAX_JOBS=2 python scripts/install.py`.

If PyPI is slow or pip reports no matching distribution, try `python scripts/install.py --mirror` (requires curl). This uses verified mirrors for PyPI packages. PyTorch wheels still come from PyTorch, VGGT-Omega from GitHub, and model weights from their original hosts.

### FlashAttention-3 on Hopper

The reference videos use FlashAttention-3, including the single-GPU Quick Start. On Hopper GPUs, run the following commands to use the same backend. With CUDA 12.6, the installer downloads additional compiler tools from NVIDIA.

```bash
git clone https://github.com/Dao-AILab/flash-attention.git tmp/flash-attention
git -C tmp/flash-attention checkout 5835c733e7e9c07606b045255768e8a7e9e851bd
python scripts/install_fa3.py
```

Look for `[ATTN_BACKEND] fa3_dense` in the Quick Start log to confirm that FlashAttention-3 is active.

### Model weights

Download [TTT-Scene 14B](https://huggingface.co/inspatio/TTT-Scene) (about 75 GB), the Wan2.1 components and TAEHV for Quick Start, Scene Editing and Multi-User Exploration:

```bash
hf download inspatio/TTT-Scene TTT-Scene-14B.safetensors --local-dir checkpoints/14B
python scripts/download_assets.py --official --pretrained-root ./pretrained --skip-vggt --verify
```

If a download is interrupted, rerun the same command. The scripts reuse completed files and resume partial downloads when the server supports it.

## Quick Start

Start with R348 to generate an orbit around the scene:

```bash
bash run_example.sh quick-start --example r348
```

Open `outputs/r348/generated.mp4` (257 frames at 832 × 480 and 16 fps). Compare scene details before the camera turns away and when it returns to the same view.

<details>
<summary>Five more opening shots</summary>

```bash
bash run_example.sh quick-start --example r309
bash run_example.sh quick-start --example r324
bash run_example.sh quick-start --example r361
bash run_example.sh quick-start --example r373
bash run_example.sh quick-start --example r74
```

</details>

Each example folder (`examples/<name>/`) includes a reference video (`ref.mp4`), caption (`caption.txt`), camera path (`trajectory.npz`) and lossless projection (`warp.mkv`). The projection supplies the RGB frames and visibility masks for inference.

To generate the same shot using eight GPUs:

```bash
bash run_example.sh quick-start --example r348 --num_gpus 8 --output outputs/r348_8gpu
```

## Scene Editing

Add an aquarium to scene memory and see what changes when the camera returns:

```bash
bash run_example.sh edit --example s82_aquarium_full
```

In `outputs/edit/s82_aquarium_full/`, compare `control/generated.mp4` (original scene) with `edited/generated.mp4` (aquarium added). Both videos continue from the same scene memory. Watch the return visit after frame 189.

<details>
<summary>More scene edits</summary>

```bash
bash run_example.sh edit --example s04_teal_table_solid_v5
bash run_example.sh edit --example s26_lampwall
bash run_example.sh edit --example market_oranges_contact
bash run_example.sh edit --example kitchen_plant
bash run_example.sh edit --example garage_wallvent
bash run_example.sh edit --example shop_parked
```

The script applies the patches in `patches.zip` to the history frames and saves both videos under `outputs/edit/<example>/`.

</details>

<details>
<summary>Edit history frames yourself</summary>

Allow about 20 GB of disk space for the scene snapshot and history frames in this example.

```bash
bash run_example.sh edit --example market_oranges_contact --stage export --output outputs/my_edit
```

Modify the PNGs under `outputs/my_edit/history/edited/` in an external editor, keeping their names and dimensions. To specify the edit region, place a matching black and white PNG in `outputs/my_edit/history/masks/` (white marks the edited region). For frames without a mask, the region is inferred from pixel changes. Then run:

```bash
bash run_example.sh edit --example market_oranges_contact --stage resume --output outputs/my_edit
```

Generation resumes from the saved scene memory. The model can retrieve your edited frames when the camera returns.

</details>

## Multi-User Exploration

```bash
bash run_example.sh shared --example live324_wide
```

User A explores the living room and saves the scene memory to `outputs/shared/live324_wide/memory_A/`. B and C each start from that memory and follow different paths.

Open `outputs/shared/live324_wide/` and compare `A/generated.mp4`, `B/generated.mp4` and `C/generated.mp4`. Look at the layout and details of the same area from different viewpoints.

<details>
<summary>More exploration routes</summary>

```bash
bash run_example.sh shared --example orbit15301
bash run_example.sh shared --example workshop_left
bash run_example.sh shared --example garage_right
```

</details>

## Live Demo

The live demo uses [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) to estimate depth and camera parameters. Request access on the model page, then sign in with the approved account and download the weights:

```bash
hf auth login
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir checkpoints/VGGT-Omega
```

Only the live demo needs VGGT-Omega weights. For accelerated interaction, use eight Hopper GPUs (SM90) with FlashAttention-3 installed. `--prewarm` loads all four scenes and warms up the model at startup:

```bash
bash run_example.sh live --gpus 0,1,2,3,4,5,6,7 --accelerate --prewarm
```

For a single GPU or an environment with FlashAttention-2 only, run:

```bash
bash run_example.sh live --gpus 0
```

The first launch can take 15 minutes or more to build the scenes and compile the model. Follow progress in `model.log` in the directory printed in the terminal. Subsequent launches reuse the caches in `outputs/live/cache/` and `tmp/cache/`.

**Running on a remote server?** Open a second terminal on your **local computer** and keep this SSH connection open. Replace `user@server` and `22` with your SSH login and port:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18971:127.0.0.1:18971 -p 22 user@server
```

When the server prints `Ready:`, open the [demo](http://127.0.0.1:18971/world/) or [Toy workshop (P08)](http://127.0.0.1:18971/world/?world=p08&mode=film) in your local browser.

If local port `18971` is busy, change only the first `18971` in the SSH command to `18972` and open [http://127.0.0.1:18972/world/](http://127.0.0.1:18972/world/).

- **Film route**: The model generates frames live from the camera controls recorded for the project video. In Toy workshop, compare the wall details as the camera turns away and back.
- **Free explore**: Move with `WASD` and turn with the arrow keys.

The project video shows the live demo at 2× speed. Press `Ctrl+C` in the terminal running the demo to stop the server.

## License

Our code and generator weights are licensed under [Apache-2.0](LICENSE). Third-party code, models and media retain their own licenses. VGGT-Omega code and weights have noncommercial restrictions. See [third-party notices](THIRD_PARTY_NOTICES.md).

## Acknowledgements

We thank the teams behind [InSpatio-World](https://github.com/inspatio/inspatio-world), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [VGGT-Omega](https://github.com/facebookresearch/vggt-omega), [TAEHV](https://github.com/madebyollin/taehv) and [FlashAttention](https://github.com/Dao-AILab/flash-attention) for sharing their work.
