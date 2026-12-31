<h1 align="center">TTT-Scene：面向实时交互式 4D 场景生成的持久场景记忆</h1>

<p align="center"><strong>TTT-Scene 14B</strong> 官方推理代码</p>

<p align="center"><a href="https://inspatio.github.io/ttt-scene/">项目主页</a> &nbsp;|&nbsp; <a href="https://inspatio.github.io/ttt-scene/assets/TTT-Scene.pdf">论文 PDF</a> &nbsp;|&nbsp; <a href="https://huggingface.co/inspatio/TTT-Scene">模型权重</a> &nbsp;|&nbsp; <a href="#快速开始">快速开始</a> &nbsp;|&nbsp; <a href="README.md">English</a></p>

![动态场景中的首次访问与重访，以及两位用户从同一份记忆出发的独立探索。](assets/teaser.png)

TTT-Scene 让你从一张图片或一段视频出发，探索画面之外的空间。镜头转回来时，模型通过固定大小的测试时训练（TTT）状态和按相机视野检索的历史帧，保留先前生成的场景细节。保存状态和历史帧后，多位用户可以沿不同路线探索同一场景。

<details>
<summary>场景记忆的工作原理</summary>

<img src="assets/pipeline.png" alt="四步视频生成流程，以及生成器每一层并行工作的 TTT 记忆与历史注意力。" width="100%">

</details>

## 环境安装

在 Linux x86-64 上准备 Conda、Git、C++ 编译器、支持 BF16 的 NVIDIA GPU 和兼容 CUDA 12.6 的驱动。在仓库根目录运行：

```bash
conda create -n ttt_scene -y --override-channels -c conda-forge \
  python=3.10 pip uv 'setuptools>=68,<81' wheel ninja \
  cuda-nvcc=12.6 cuda-cudart-dev=12.6 'ffmpeg=*=gpl_*'
conda activate ttt_scene
python scripts/install.py
```

安装脚本会下载 CUDA 12.6 版 PyTorch，编译安装 VGGT-Omega 和 FlashAttention-2，并检查环境。首次编译 FlashAttention-2 可能需要一个多小时，默认并行执行 4 个任务。内存有限时，可运行 `MAX_JOBS=2 python scripts/install.py`。

如果访问 PyPI 较慢或 pip 提示找不到匹配的版本，可运行 `python scripts/install.py --mirror`（需要 curl）。镜像仅用于下载 PyPI 依赖，脚本会逐个核对文件摘要。PyTorch 安装包仍从 PyTorch 官网下载，VGGT-Omega 源码来自 GitHub，模型权重也沿用各自的下载地址。

### 在 Hopper GPU 上安装 FlashAttention-3

项目示例视频使用 FlashAttention-3 生成，单卡快速开始也一样。使用 Hopper GPU 时，请运行以下命令安装相同的注意力后端。使用 CUDA 12.6 时，安装脚本会从 NVIDIA 下载额外的编译工具。

```bash
git clone https://github.com/Dao-AILab/flash-attention.git tmp/flash-attention
git -C tmp/flash-attention checkout 5835c733e7e9c07606b045255768e8a7e9e851bd
python scripts/install_fa3.py
```

运行快速开始时，日志中的 `[ATTN_BACKEND] fa3_dense` 表示已启用 FlashAttention-3。

### 模型权重

下载 [TTT-Scene 14B](https://huggingface.co/inspatio/TTT-Scene)（约 75 GB）、Wan2.1 组件和 TAEHV，供快速开始、场景编辑和多用户探索使用：

```bash
hf download inspatio/TTT-Scene TTT-Scene-14B.safetensors --local-dir checkpoints/14B
python scripts/download_assets.py --official --pretrained-root ./pretrained --skip-vggt --verify
```

下载中断后，重新运行对应命令即可。脚本会复用已下载的文件，并在服务器支持时断点续传。

## 快速开始

先用 R348 生成一段环绕视频：

```bash
bash run_example.sh quick-start --example r348
```

打开 `outputs/r348/generated.mp4`（832 × 480，16 帧/秒，共 257 帧）。比较镜头离开前和回到同一位置后的画面，观察场景细节是否保持一致。

<details>
<summary>另外五个开场镜头</summary>

```bash
bash run_example.sh quick-start --example r309
bash run_example.sh quick-start --example r324
bash run_example.sh quick-start --example r361
bash run_example.sh quick-start --example r373
bash run_example.sh quick-start --example r74
```

</details>

每个示例的输入都在 `examples/<示例名>/`：参考视频 `ref.mp4`、文字描述 `caption.txt`、相机轨迹 `trajectory.npz` 和无损投影 `warp.mkv`。投影包含颜色和可见性掩码，可直接用于推理。

使用 8 张 GPU 生成同一段视频：

```bash
bash run_example.sh quick-start --example r348 --num_gpus 8 --output outputs/r348_8gpu
```

## 场景编辑

在场景记忆中添加一个鱼缸，观察镜头转回时的变化：

```bash
bash run_example.sh edit --example s82_aquarium_full
```

打开 `outputs/edit/s82_aquarium_full/`，对比 `control/generated.mp4`（原场景）和 `edited/generated.mp4`（加入鱼缸）。两段视频从同一份场景记忆继续生成，重点看第 189 帧之后的回访。

<details>
<summary>更多场景编辑示例</summary>

```bash
bash run_example.sh edit --example s04_teal_table_solid_v5
bash run_example.sh edit --example s26_lampwall
bash run_example.sh edit --example market_oranges_contact
bash run_example.sh edit --example kitchen_plant
bash run_example.sh edit --example garage_wallvent
bash run_example.sh edit --example shop_parked
```

脚本自动将 `patches.zip` 中的贴图应用到历史帧。每组对照视频都保存在 `outputs/edit/<示例名>/` 下。

</details>

<details>
<summary>自己修改历史帧</summary>

请为这个示例预留约 20 GB 磁盘空间，用于保存场景快照和历史帧。

```bash
bash run_example.sh edit --example market_oranges_contact --stage export --output outputs/my_edit
```

在外部编辑器中修改 `outputs/my_edit/history/edited/` 内的 PNG，保留文件名和尺寸。如需精确指定编辑区域，可在 `outputs/my_edit/history/masks/` 中放入同名、同尺寸的黑白 PNG，白色表示编辑区域。没有掩码的帧会根据像素变化自动识别编辑区域。完成后运行：

```bash
bash run_example.sh edit --example market_oranges_contact --stage resume --output outputs/my_edit
```

模型会从导出时保存的场景记忆继续生成，回访时会读取修改后的历史帧。

</details>

## 多用户探索

```bash
bash run_example.sh shared --example live324_wide
```

用户 A 先探索客厅，将场景记忆保存到 `outputs/shared/live324_wide/memory_A/`。B 和 C 分别从这份记忆出发，沿不同路线探索。

打开 `outputs/shared/live324_wide/`，对比 `A/generated.mp4`、`B/generated.mp4` 和 `C/generated.mp4`，观察同一区域在不同视角下的布局和细节。

<details>
<summary>更多探索路线</summary>

```bash
bash run_example.sh shared --example orbit15301
bash run_example.sh shared --example workshop_left
bash run_example.sh shared --example garage_right
```

</details>

## 交互演示

交互演示使用 [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) 估计深度和相机参数。在模型页申请访问权限，获批后使用该账号登录并下载权重：

```bash
hf auth login
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir checkpoints/VGGT-Omega
```

只有交互演示需要 VGGT-Omega 权重。加速模式推荐使用八张 Hopper GPU（SM90）并安装 FlashAttention-3。启动时加上 `--prewarm`，可提前加载四个场景并预热模型：

```bash
bash run_example.sh live --gpus 0,1,2,3,4,5,6,7 --accelerate --prewarm
```

使用单卡或只安装了 FlashAttention-2 时，运行：

```bash
bash run_example.sh live --gpus 0
```

首次启动需要构建场景和编译模型，可能需要十几分钟。可在终端显示的日志目录中查看 `model.log`。后续启动会复用 `outputs/live/cache/` 和 `tmp/cache/` 中的缓存。

**在远程服务器上运行时**，请在**本机**另开一个终端，运行以下命令并保持连接。将 `user@server` 和 `22` 替换为登录服务器时使用的用户名、主机地址和 SSH 端口：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18971:127.0.0.1:18971 -p 22 user@server
```

服务器终端显示 `Ready:` 后，在本机浏览器打开[交互页面](http://127.0.0.1:18971/world/)，或[直接从玩具工坊（P08）开始](http://127.0.0.1:18971/world/?world=p08&mode=film)。

如果本机端口 `18971` 已被占用，只需将 SSH 命令中的第一个 `18971` 改为 `18972`，然后打开 [http://127.0.0.1:18972/world/](http://127.0.0.1:18972/world/)。

- **Film route**：模型按项目视频中记录的相机操作实时生成画面。在玩具工坊中，留意镜头转开再转回时的墙面细节。
- **Free explore**：用 `WASD` 移动，方向键转动视角。

项目视频中的交互片段以两倍速播放。在启动演示的终端按 `Ctrl+C` 停止服务。

## 许可证

本项目自有代码和生成模型权重采用 [Apache-2.0](LICENSE)。第三方代码、模型和素材遵循各自的许可条款。VGGT-Omega 代码和权重受非商业使用条款限制，详见[第三方声明](THIRD_PARTY_NOTICES.md)。

## 致谢

感谢 [InSpatio-World](https://github.com/inspatio/inspatio-world)、[Wan2.1](https://github.com/Wan-Video/Wan2.1)、[Self-Forcing](https://github.com/guandeh17/Self-Forcing)、[VGGT-Omega](https://github.com/facebookresearch/vggt-omega)、[TAEHV](https://github.com/madebyollin/taehv) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention) 团队的开源工作。
