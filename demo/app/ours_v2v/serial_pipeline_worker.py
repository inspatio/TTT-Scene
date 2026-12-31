#!/usr/bin/env python3
"""
Serial Pipeline Worker — 统一串行 pipeline worker

将 Render → VAE/TAE Encoder → DiT → VAE/TAE Decoder 四个阶段合并到
一个进程中串行执行，所有中间 tensor 保持在 GPU 上，消除进程间 CPU-GPU 数据拷贝。

GPU 通过 CUDA_VISIBLE_DEVICES 环境变量控制（固定使用 cuda:0）。
"""

import torch
import time
import traceback
import cv2
import numpy as np
import sys
import os
from queue import Empty
from typing import List, Optional, Dict
from einops import rearrange


def _setup_import_path():
    """设置 import 路径，确保在 worker 进程中能正确导入模块"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)


def _to_queue_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a GPU tensor to CPU shared memory for queue transfer."""
    return tensor.contiguous().cpu().share_memory_()


def _save_render_generation_comparison(
    render_chunk, video_output, segment, artifact_run_dir
):
    """Save actual render RGB and decoded generation side by side every 30 frames."""
    interval = 30
    if not artifact_run_dir:
        return
    output_dir = os.path.join(artifact_run_dir, "comparison")

    # render: BCTHW [-1, 1], generated: BTCHW [0, 1]
    render_frames = ((render_chunk[0].permute(1, 2, 3, 0).float() * 0.5 + 0.5)
                     .clamp(0, 1))
    generated_frames = video_output[0].permute(0, 2, 3, 1).float().clamp(0, 1)
    frame_count = min(render_frames.shape[0], generated_frames.shape[0])

    for local_idx in range(frame_count):
        global_idx = segment.start_frame_idx + local_idx
        if global_idx % interval != 0:
            continue

        try:
            os.makedirs(output_dir, exist_ok=True)
            render_rgb = (render_frames[local_idx].cpu().numpy() * 255.0).round().astype(np.uint8)
            generated_rgb = (generated_frames[local_idx].cpu().numpy() * 255.0).round().astype(np.uint8)
            comparison_rgb = np.concatenate([render_rgb, generated_rgb], axis=1)
            comparison_bgr = cv2.cvtColor(comparison_rgb, cv2.COLOR_RGB2BGR)

            output_path = os.path.join(output_dir, f"{global_idx:06d}.png")
            temp_path = os.path.join(output_dir, f"{global_idx:06d}.tmp.png")
            if not cv2.imwrite(temp_path, comparison_bgr):
                raise IOError(f"OpenCV failed to write {temp_path}")
            os.replace(temp_path, output_path)
            print(f"[Pipeline] Saved render/generation comparison: {output_path}", flush=True)
        except Exception as e:
            print(f"[Pipeline] Warning: Failed to save comparison frame {global_idx}: {e}", flush=True)


def _get_encoder_decoder_type(config_path):
    """从主 config.yaml 中读取 encoder_type/decoder_type 和 tae checkpoint"""
    from omegaconf import OmegaConf

    # 优先读取环境变量 RTVM_CONFIG_PATH（与 server.py 保持一致）
    env_config_path = os.environ.get('RTVM_CONFIG_PATH')
    if env_config_path and os.path.exists(env_config_path):
        main_config = OmegaConf.load(env_config_path)
    else:
        # fallback：向上遍历目录查找 config.yaml
        config_dir = os.path.dirname(config_path)
        for levels in ["../..", ".."]:
            candidate = os.path.join(config_dir, levels, "config.yaml")
            if os.path.exists(candidate):
                main_config = OmegaConf.load(candidate)
                break
        else:
            return "vae", "vae", None

    encoder_type = "vae"
    decoder_type = "vae"
    tae_checkpoint = None
    if hasattr(main_config, 'ours_v2v'):
        cfg = main_config.ours_v2v
        encoder_type = cfg.get('encoder_type', 'vae')
        decoder_type = cfg.get('decoder_type', 'vae')
        if hasattr(cfg, 'tae'):
            tae_checkpoint = cfg.tae.get('checkpoint_path', None)
    return encoder_type, decoder_type, tae_checkpoint


def serial_pipeline_worker(input_queue, result_queue, ready_queue, config: dict):
    """
    统一串行 pipeline worker 进程

    Args:
        input_queue: 接收 SegmentData 或场景切换命令
        result_queue: 输出 SegmentData（含 video_output）
        ready_queue: 初始化完成信号
        config: 配置字典，包含：
            - render_config: 渲染参数 dict
            - inference_config_path: DiT 推理配置路径
            - scene_folders: 场景文件夹列表
            - scene_configs: 场景配置字典
            - precomputed_paths: {scene_folder: latents_path}
            - seed: 随机种子
    """
    try:
        _serial_pipeline_worker_impl(input_queue, result_queue, ready_queue, config)
    except Exception as e:
        print(f"[Pipeline] Fatal error during initialization: {e}", flush=True)
        traceback.print_exc()
        try:
            ready_queue.put(f"ERROR: {e}")
        except Exception:
            pass


def _serial_pipeline_worker_impl(input_queue, result_queue, ready_queue, config: dict):
    """串行 worker 实现（被 serial_pipeline_worker 包裹用于错误处理）"""
    _setup_import_path()

    # ==================== 基础设置 ====================
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    print('TIMING_COMPLETION_BOUNDARIES v1',flush=True)
    print(f"[Pipeline] Starting on {device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')})", flush=True)

    inference_config_path = config['inference_config_path']
    render_config_dict = config['render_config']
    scene_folders = config.get('scene_folders', [])
    scene_configs = config.get('scene_configs', {})
    precomputed_paths = config.get('precomputed_paths', {})
    seed = config.get('seed', 42)

    from ours_v2v.utils.misc import set_seed
    set_seed(seed)

    t_total_init_start = time.time()

    # ==================== 1. 加载 DiT（最先加载，GPU 干净时编译更快）====================
    dit_pipeline, reset_kv_cache, noise_generator, dit_precomputed = _init_dit(
        inference_config_path, device, seed, precomputed_paths
    )

    # ==================== 2. 加载 VAE/TAE（encoder + decoder 共享实例）====================
    codec_state = _init_codec(inference_config_path, device, precomputed_paths, scene_folders)

    # ==================== 3. 加载 RenderWorker ====================
    render_worker_instance = _init_render(render_config_dict, device, scene_folders, scene_configs)

    t_total_init_end = time.time()
    print(f"[Pipeline] All models loaded in {t_total_init_end - t_total_init_start:.1f}s, ready for inference!", flush=True)

    # 发送初始化完成信号
    ready_queue.put("Pipeline Worker")

    # ==================== 推理循环 ====================
    processed_count = 0
    current_scene_folder = None
    cached_conditional_dict = None
    cached_last_pred = None

    while True:
        try:
            item = input_queue.get(timeout=10)
        except Empty:
            continue

        if item is None:
            print(f"[Pipeline] Received termination signal, processed {processed_count} segments", flush=True)
            result_queue.put(None)
            break

        # 场景切换命令
        if isinstance(item, dict) and item.get('type') == 'switch_scene':
            scene_folder = item['scene_folder']
            limit_overrides = item.get('limit_overrides', {})
            scene_config = item.get('scene_config', {})
            t_switch_start = time.time()
            current_scene_folder, cached_conditional_dict = _handle_scene_switch(
                scene_folder, limit_overrides,
                render_worker_instance, codec_state, dit_precomputed,
                scene_config=scene_config,
            )
            t_switch_end = time.time()
            print(f"[Pipeline] Scene switch took {(t_switch_end - t_switch_start)*1000:.1f}ms", flush=True)
            cached_last_pred = None
            continue

        # 正常 segment 处理
        segment = item
        segment_id = segment.segment_id

        try:
            t_start = time.time()

            # 场景自动切换（如果 segment 携带了不同的 scene_folder）
            if segment.scene_folder and segment.scene_folder != current_scene_folder:
                current_scene_folder, cached_conditional_dict = _handle_scene_switch(
                    segment.scene_folder, {},
                    render_worker_instance, codec_state, dit_precomputed
                )
                cached_last_pred = None

            with torch.no_grad():
                # ---- Stage 1: Render ----
                ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
                ev[0].record()
                t_render_start = time.time()
                render_chunk, mask_chunk = _do_render(
                    render_worker_instance, segment, device
                )
                ev[1].record()
                t_render_end = time.time()

                # ---- Stage 2: Encode ----
                t_encode_start = time.time()
                ref_latent, render_latent, mask_latent = _do_encode(
                    codec_state, render_chunk, mask_chunk, segment
                )
                ev[2].record()
                t_encode_end = time.time()

                # 保留 render_chunk 到 decode 完成，用于保存实际 render / generation 对比图。
                debug_render_chunk = render_chunk if hasattr(segment, 'debug_render') and getattr(segment, 'debug_render', False) else None
                del mask_chunk

                # ---- Stage 3: DiT ----
                t_dit_start = time.time()
                if segment_id == 0:
                    reset_kv_cache()
                    cached_last_pred = None

                segment.live_K = render_worker_instance.K_render
                segment.live_source_c2w = render_worker_instance.current_scene['initial_pose']
                denoised_latent, cached_last_pred = _do_dit(
                    dit_pipeline, ref_latent, render_latent, mask_latent,
                    segment, cached_conditional_dict, cached_last_pred,
                    noise_generator, reset_kv_cache
                )
                ev[3].record()
                t_dit_end = time.time()

                # Sample the next controls while this worker decodes and transfers
                # the current block. The GPU worker still processes blocks in order.
                result_queue.put((segment.generation, segment_id))

                del ref_latent, render_latent, mask_latent

                # ---- Stage 4: Decode ----
                t_decode_start = time.time()
                video_output = _do_decode(codec_state, denoised_latent, segment)
                ev[4].record()
                t_decode_end = time.time()

                del denoised_latent

                if os.getenv('LIVE_SAVE_ARTIFACTS') == '1':
                    _save_render_generation_comparison(
                        render_chunk, video_output, segment,
                        render_worker_instance.artifact_run_dir,
                    )

                # 只在最终输出时才搬到 CPU（通过 queue 传递给主进程）
                segment.video_output = _to_queue_tensor((video_output.detach().float() * 255).clamp_(0, 255).to(torch.uint8))
                if debug_render_chunk is not None:
                    segment.render_chunk = _to_queue_tensor(debug_render_chunk)
                else:
                    segment.render_chunk = None
                del render_chunk

                # 清理中间字段
                segment.operations_chunk = None
                segment.ref_latent = None
                segment.render_latent = None
                segment.mask_latent = None
                segment.denoised_latent = None

            print('CUDA_PHASE',segment_id,{k:round(a.elapsed_time(b),3) for k,a,b in zip(['render','encode','dit_wait','decode'],ev,ev[1:])},flush=True)
            t_end = time.time()
            processed_count += 1

            # 将各阶段耗时写入 segment，由主进程合并打印
            segment.timing = {
                'queue': (t_start - segment.submit_time) * 1000,
                'render': (t_render_end - t_render_start) * 1000,
                'encode': (t_encode_end - t_encode_start) * 1000,
                'dit': (t_dit_end - t_dit_start) * 1000,
                'decode': (t_decode_end - t_decode_start) * 1000,
            }
            # Report completion boundaries, not asynchronous Python enqueue durations.
            # This prevents pending Wan-VAE encoding from being charged to DiT.
            segment.timing_enqueue = dict(segment.timing)
            segment.timing.update({k:a.elapsed_time(b) for k,a,b in zip(
                ('render','encode','dit','decode'),ev,ev[1:])})
            segment.t_done = time.time()  # GPU 完成时间戳，用于计算 result_wait

            result_queue.put(segment)

        except Exception as e:
            print(f"[Pipeline] Error processing segment {segment_id}: {e}", flush=True)
            traceback.print_exc()
            try:
                segment.video_output = None
                segment.error = str(e)
                result_queue.put(segment)
            except Exception:
                print(f"[Pipeline] Failed to send error result for segment {segment_id}", flush=True)

    # An empty authenticated message ends the model pool, unlike a client disconnect.
    try:
        dit_pipeline.send_bytes(b'')
    except (BrokenPipeError, ConnectionResetError):
        pass  # The model already exited.
    finally:
        dit_pipeline.close()
    # Close the shared-tensor listener before multiprocessing unlinks its directory on NFS.
    from multiprocessing import resource_sharer
    result_queue.close()
    result_queue.join_thread()
    resource_sharer.stop()
    print("[Pipeline] Exiting.", flush=True)


# ============================================================================
# 初始化函数
# ============================================================================



def _init_codec(inference_config_path, device, precomputed_paths, scene_folders):
    """加载 VAE/TAE 模型（encoder+decoder 共享实例），预加载 video latents"""
    print(f"[Pipeline] === Loading Codec (VAE/TAE) ===", flush=True)
    t_start = time.time()

    encoder_type, decoder_type, tae_checkpoint = _get_encoder_decoder_type(inference_config_path)
    use_tae_enc = (encoder_type == "tae")
    use_tae_dec = (decoder_type == "tae")

    state = {
        'use_tae_enc': use_tae_enc,
        'use_tae_dec': use_tae_dec,
        'device': device,
        # TAE（encoder/decoder 各自独立的 StreamingTAEHV，不能共享——reset() 会同时清两端状态）
        'tae': None,
        'streaming_tae_enc': None,
        'streaming_tae_dec': None,
        # VAE
        'vae': None,
        'vae_mean': None,
        'vae_inv_std': None,
        # 预计算数据
        'precomputed_data': {},
        'current_scene_folder': None,
        'current_video_latents': None,
    }

    # TAE 模式
    if use_tae_enc or use_tae_dec:
        from ours_v2v.taehv import TAEHV, StreamingTAEHV
        print(f"[Pipeline]   Loading TAE model from {tae_checkpoint}...", flush=True)
        tae = TAEHV(checkpoint_path=tae_checkpoint).to(device, torch.float16)
        tae.eval()
        # encoder/decoder 各用独立的 StreamingTAEHV（共享底层 TAEHV 权重，但流式状态独立）
        streaming_tae_enc = StreamingTAEHV(tae) if use_tae_enc else None
        streaming_tae_dec = StreamingTAEHV(tae) if use_tae_dec else None
        state['tae'] = tae
        state['streaming_tae_enc'] = streaming_tae_enc
        state['streaming_tae_dec'] = streaming_tae_dec
        print(f"[Pipeline]   TAE loaded (latent_channels={tae.latent_channels})", flush=True)

        # warmup encoder
        if use_tae_enc:
            print(f"[Pipeline]   Warming up TAE encoder...", flush=True)
            with torch.no_grad():
                dummy_9 = torch.randn(1, 9, 3, 480, 832, device=device, dtype=torch.float16)
                for t_idx in range(9):
                    streaming_tae_enc.encode(dummy_9[:, t_idx:t_idx+1])
                streaming_tae_enc.flush_encoder()
                streaming_tae_enc.reset()

                dummy_12 = torch.randn(1, 12, 3, 480, 832, device=device, dtype=torch.float16)
                for t_idx in range(12):
                    streaming_tae_enc.encode(dummy_12[:, t_idx:t_idx+1])
                streaming_tae_enc.flush_encoder()
                streaming_tae_enc.reset()
            print(f"[Pipeline]   TAE encoder warmup done", flush=True)

        # warmup decoder
        if use_tae_dec:
            print(f"[Pipeline]   Warming up TAE decoder...", flush=True)
            with torch.no_grad():
                dummy_lat = torch.randn(1, 1, tae.latent_channels, 60, 104, device=device, dtype=torch.float16)
                for _ in range(3):
                    streaming_tae_dec.decode(dummy_lat)
                    while streaming_tae_dec.decode() is not None:
                        pass
                streaming_tae_dec.flush_decoder()
                streaming_tae_dec.reset()

                for _ in range(3):
                    streaming_tae_dec.decode(dummy_lat)
                    while streaming_tae_dec.decode() is not None:
                        pass
                streaming_tae_dec.flush_decoder()
                streaming_tae_dec.reset()
            print(f"[Pipeline]   TAE decoder warmup done", flush=True)

    # VAE 模式
    if not use_tae_enc or not use_tae_dec:
        from utils.wan_wrapper import WanVAEWrapper
        print(f"[Pipeline]   Loading VAE model...", flush=True)
        vae = WanVAEWrapper()
        vae.to(device)
        vae.eval()
        vae.model = vae.model.to(torch.bfloat16)
        vae_mean = vae.mean.to(device=device, dtype=torch.bfloat16)
        vae_inv_std = (1.0 / vae.std).to(device=device, dtype=torch.bfloat16)
        state['vae'] = vae
        state['vae_mean'] = vae_mean
        state['vae_inv_std'] = vae_inv_std

        # warmup
        print(f"[Pipeline]   Warming up VAE...", flush=True)
        with torch.no_grad():
            scale = [vae_mean, vae_inv_std]
            dummy_9 = torch.randn(1, 3, 9, 480, 832, device=device, dtype=torch.bfloat16)
            dummy_12 = torch.randn(1, 3, 12, 480, 832, device=device, dtype=torch.bfloat16)
            _ = vae.encode_to_latent(dummy_9)
            vae.model.clear_cache()
            _ = vae.model.encode(dummy_9, scale)
            _ = vae.model.cached_encode(dummy_12, scale)
            vae.model.clear_cache()

            dummy_lat = torch.randn(1, 3, 16, 60, 104, device=device, dtype=torch.bfloat16)
            _ = vae.model.decode(dummy_lat.permute(0, 2, 1, 3, 4), scale)
            vae.model.clear_cache()
            _ = vae.model.decode(dummy_lat.permute(0, 2, 1, 3, 4), scale)
            _ = vae.model.cached_decode(dummy_lat.permute(0, 2, 1, 3, 4), scale)
            vae.model.clear_cache()
        print(f"[Pipeline]   VAE warmup done", flush=True)

    # 预加载 video latents
    if precomputed_paths:
        print(f"[Pipeline]   Pre-loading video latents for {len(precomputed_paths)} scenes...", flush=True)
        for scene_folder, latents_path in precomputed_paths.items():
            scene_name = os.path.basename(scene_folder)
            try:
                data = torch.load(latents_path, map_location=device, weights_only=False)
                if 'video_latents' not in data:
                    print(f"[Pipeline]     {scene_name}: missing 'video_latents' key", flush=True)
                    continue
                video_latents = [
                    lat.to(dtype=torch.bfloat16) if lat.dtype != torch.bfloat16 else lat
                    for lat in data['video_latents']
                ]
                state['precomputed_data'][scene_folder] = {
                    'video_latents': video_latents,
                    'num_segments': len(video_latents),
                }
                memory_mb = sum(lat.numel() * lat.element_size() for lat in video_latents) / 1e6
                print(f"[Pipeline]     {scene_name}: {len(video_latents)} segments, {memory_mb:.1f} MB", flush=True)
                del data
            except Exception as e:
                print(f"[Pipeline]     {scene_name}: failed to load: {e}", flush=True)

    t_end = time.time()
    print(f"[Pipeline]   Codec total init: {t_end - t_start:.1f}s", flush=True)
    return state


def _init_render(render_config_dict, device, scene_folders, scene_configs):
    """加载 RenderWorker 和所有场景"""
    print(f"[Pipeline] === Loading RenderWorker ===", flush=True)
    t_start = time.time()

    from ours_v2v.render_worker import RenderWorker, RenderConfig

    if isinstance(scene_folders, str):
        scene_folders = [scene_folders]

    render_config = RenderConfig(**render_config_dict)
    render_config.device = "cuda:0"

    print(f"[Pipeline]   Pre-loading {len(scene_folders)} scenes...", flush=True)
    render_worker_instance = RenderWorker(scene_folders, render_config, scene_configs=scene_configs)
    print(f"[Pipeline]   Loaded {len(render_worker_instance.scenes)} scenes", flush=True)

    # Warmup
    from ours_v2v.render_worker import Operation
    dummy_op = Operation(0.0, 0.0, 0.0, 0.0)

    print(f"[Pipeline]   Warming up render (9 frames x 3 + 12 frames x 3)...", flush=True)
    for _ in range(3):
        for _ in range(9):
            render_worker_instance.render_frame(dummy_op, 0,gpu_rgb=True)
        render_worker_instance.reset_pose()
    for _ in range(3):
        for _ in range(12):
            render_worker_instance.render_frame(dummy_op, 0,gpu_rgb=True)
        render_worker_instance.reset_pose()
    render_worker_instance.reset_pose()

    t_end = time.time()
    print(f"[Pipeline]   RenderWorker init: {t_end - t_start:.1f}s", flush=True)
    if os.environ.get('LIVE_RESIDENT_GEOMETRY') == '1':
        from pathlib import Path
        from .ppt_projection import Projection
        for scene_path, scene_data in render_worker_instance.scenes.items():
            geometry=Path(os.environ['LIVE_ROOT'])/'ppt_geometry'/Path(scene_path).name
            if (geometry/'order.json').is_file() and scene_data.get('ppt_projection') is None:
                scene_data['ppt_projection']=Projection(geometry, device)
        torch.cuda.synchronize()
    return render_worker_instance


# ============================================================================
# 场景切换
# ============================================================================

def _handle_scene_switch(scene_folder, limit_overrides, render_worker_instance, codec_state, dit_precomputed, scene_config=None):
    """原子性场景切换：同时重置所有组件"""
    scene_name = os.path.basename(scene_folder)
    print(f"[Pipeline] Switching to scene: {scene_name}", flush=True)

    # 1. Render（传入最新 scene_config，确保动态修改生效）
    render_worker_instance.switch_scene(scene_folder, limit_overrides=limit_overrides, scene_config=scene_config)

    # 2. Codec (encoder precomputed data + streaming TAE reset)
    if scene_folder in codec_state['precomputed_data']:
        codec_state['current_scene_folder'] = scene_folder
        codec_state['current_video_latents'] = codec_state['precomputed_data'][scene_folder]['video_latents']
    else:
        codec_state['current_scene_folder'] = scene_folder
        codec_state['current_video_latents'] = None

    from pathlib import Path
    import json
    clock_file=Path(scene_folder)/'source_clock.json'
    render_worker_instance.reference_clock_override=json.loads(clock_file.read_text()) if clock_file.exists() else None

    if codec_state['streaming_tae_enc'] is not None:
        codec_state['streaming_tae_enc'].reset()
    if codec_state['streaming_tae_dec'] is not None:
        codec_state['streaming_tae_dec'].reset()

    # 3. DiT text embeddings
    cached_conditional_dict = None
    if scene_folder in dit_precomputed:
        cached_conditional_dict = dit_precomputed[scene_folder]['text_embeddings']

    print(f"[Pipeline] Scene switch complete: {scene_name} "
          f"(precomputed={'yes' if codec_state['current_video_latents'] is not None else 'no'})",
          flush=True)

    return scene_folder, cached_conditional_dict


# ============================================================================
# 推理阶段函数（tensor 保持在 GPU，不搬到 CPU）
# ============================================================================

def _do_render(render_worker_instance, segment, device):
    """Render 阶段：渲染点云，返回 GPU tensor"""
    segment_id = segment.segment_id

    if segment_id == 0:
        render_worker_instance.reset_pose()

    # 检查场景切换
    if segment.scene_folder and segment.scene_folder != render_worker_instance.current_scene_folder:
        render_worker_instance.switch_scene(segment.scene_folder)

    render_results = []
    gpu_rgb = os.getenv('LIVE_SAVE_ARTIFACTS') != '1'
    for idx, operation in enumerate(segment.operations_chunk):
        pcd_idx = segment.start_frame_idx + idx
        # A source clock maps timeline frames to a shorter, deduplicated geometry bank.
        # render_frame must see the timeline index before looking up the source row.
        if getattr(render_worker_instance, 'reference_clock_override', None) is None:
            pcd_idx = min(pcd_idx, len(render_worker_instance.point_clouds) - 1)
        result = render_worker_instance.render_frame(operation, pcd_idx, gpu_rgb=gpu_rgb)
        render_results.append(result)

    # 保存每帧的元数据（camera_pose, boundary flags, operation）
    poses = torch.stack([r.camera_pose for r in render_results]).cpu()
    segment.frame_metadata = [
        {
            'camera_pose': poses[idx],
            'at_move_boundary': result.at_move_boundary,
            'at_view_boundary': result.at_view_boundary,
            'operation': segment.operations_chunk[idx],
        }
        for idx, result in enumerate(render_results)
    ]

    # 组装成 [B, C, T, H, W]（直接在 GPU 上，不搬到 CPU）
    if gpu_rgb:
        rgb_dtype = torch.bfloat16 if 'ppt_projection' in render_worker_instance.current_scene else torch.float32
        rgb = torch.stack([r.rgb_image for r in render_results]).to(rgb_dtype).div_(127.5).sub_(1.)
        mask = torch.stack([r.mask_image for r in render_results]).float().div_(255.)
        return rgb.permute(3, 0, 1, 2)[None], mask[None, None]
    rgb_frames = []
    mask_frames = []
    for result in render_results:
        rgb = cv2.cvtColor(result.rgb_image, cv2.COLOR_BGR2RGB)
        rgb_frames.append(torch.from_numpy(rgb).to(device).float() / 127.5 - 1.0)
        mask = torch.from_numpy(result.mask_image).to(device).float().unsqueeze(-1) / 255.0
        mask_frames.append(mask)

    render_video = torch.stack(rgb_frames, dim=0)  # [T, H, W, 3]
    mask_video = torch.stack(mask_frames, dim=0)    # [T, H, W, 1]

    render_chunk = rearrange(render_video, 't h w c -> 1 c t h w')
    mask_chunk = rearrange(mask_video, 't h w c -> 1 c t h w')

    return render_chunk, mask_chunk


def _do_encode(codec_state, render_chunk, mask_chunk, segment):
    """Encode 阶段：编码 render→latent，tensor 保持在 GPU"""
    from ours_v2v.utils.render_warper import convert_mask_video

    device = codec_state['device']
    segment_id = segment.segment_id

    # ref latent（预计算）
    ref_latent = codec_state['current_video_latents'][segment_id]

    # render → latent
    render = render_chunk.to(dtype=torch.bfloat16)
    mask = mask_chunk.to(dtype=torch.bfloat16)

    if codec_state['use_tae_enc']:
        streaming_tae = codec_state['streaming_tae_enc']
        tae = codec_state['tae']

        if segment_id == 0:
            streaming_tae.reset()

        # BCTHW [-1,1] bf16 → NTCHW [0,1] fp16
        render_tae = render.permute(0, 2, 1, 3, 4)
        render_tae = ((render_tae * 0.5 + 0.5).clamp(0, 1)).to(torch.float16)

        T_frames = render_tae.shape[1]
        t_ds = tae.t_downscale
        if T_frames % t_ds != 0:
            n_pad = t_ds - T_frames % t_ds
            first_frame = render_tae[:, 0:1]
            pad_frames = first_frame.repeat(1, n_pad, 1, 1, 1)
            render_tae = torch.cat([pad_frames, render_tae], dim=1)
            T_frames = render_tae.shape[1]

        seg_latents = []
        for t_idx in range(T_frames):
            frame = render_tae[:, t_idx:t_idx+1]
            lat = streaming_tae.encode(frame)
            if lat is not None:
                seg_latents.append(lat)
        while True:
            lat = streaming_tae.encode()
            if lat is None:
                break
            seg_latents.append(lat)

        render_latent = torch.cat(seg_latents, dim=1).to(torch.bfloat16)
    else:
        vae = codec_state['vae']
        vae_mean = codec_state['vae_mean']
        vae_inv_std = codec_state['vae_inv_std']
        scale = [vae_mean, vae_inv_std]

        with torch.autocast('cuda', dtype=torch.bfloat16):
            if segment_id == 0:
                render_latent = vae.model.encode(render, scale)
            else:
                render_latent = vae.model.cached_encode(render, scale)
        render_latent = render_latent.permute(0, 2, 1, 3, 4)  # BCTHW → BTCHW

    mask_latent = convert_mask_video(mask, add_padding=(segment_id == 0))

    return ref_latent, render_latent, mask_latent




def _do_decode(codec_state, denoised_latent, segment):
    """Decode 阶段：latent→视频，tensor 保持在 GPU"""
    segment_id = segment.segment_id

    if codec_state['use_tae_dec']:
        streaming_tae = codec_state['streaming_tae_dec']

        if segment_id == 0:
            streaming_tae.reset()

        latent_tae = denoised_latent.to(torch.float16)
        T_lat = latent_tae.shape[1]

        seg_decoded = []
        for t_idx in range(T_lat):
            lat_frame = latent_tae[:, t_idx:t_idx+1]
            frame = streaming_tae.decode(lat_frame)
            if frame is not None:
                seg_decoded.append(frame)
            while True:
                frame = streaming_tae.decode()
                if frame is None:
                    break
                seg_decoded.append(frame)

        video = torch.cat(seg_decoded, dim=1)
        video = video.float().clamp(0, 1)
    else:
        vae = codec_state['vae']
        vae_mean = codec_state['vae_mean']
        vae_inv_std = codec_state['vae_inv_std']
        scale = [vae_mean, vae_inv_std]

        latent_permuted = denoised_latent.to(dtype=vae_mean.dtype).permute(0, 2, 1, 3, 4)  # BTCHW → BCTHW

        if segment_id == 0:
            video = vae.model.decode(latent_permuted[0].unsqueeze(0), scale)
        else:
            video = vae.model.cached_decode(latent_permuted[0].unsqueeze(0), scale)

        video = video.permute(0, 2, 1, 3, 4)  # BCTHW → BTCHW
        video = (video * 0.5 + 0.5).clamp(0, 1)

    return video

from .live_sp import init_backend as _init_dit, generate as _do_dit
