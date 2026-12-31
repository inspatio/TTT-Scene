"""Run TTT-Scene from reference media, a caption and a target camera path."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .bootstrap import ROOT, setup
setup()


def prepare_rgbd(source, caption, route, depth):
    """Project an aligned still and its depth in the first camera's coordinates."""
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from .geometry import HEIGHT, WIDTH
    from utils.render_warper import Warper, convert_mask_video
    from utils.wan_wrapper import WanTextEncoder, WanVAEWrapper

    if depth.ndim != 2 or not depth.size or not np.isfinite(depth).all() or depth.min() <= 0:
        raise ValueError('source_depth must be a positive finite H x W depth map')
    poses, k, ids = route
    n = len(ids)
    frames = ((n + 14) // 12) * 12 - 3
    index = np.minimum(np.arange(frames), n - 1)
    with Image.open(source) as image:
        image = image.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    with torch.no_grad():
        rgb = torch.tensor(np.array(image), device='cuda', dtype=torch.float32).permute(2, 0, 1)[None] / 127.5 - 1
        z = torch.as_tensor(depth, device='cuda', dtype=torch.float32)[None, None]
        z = F.interpolate(z, (HEIGHT, WIDTH), mode='bilinear', align_corners=False).clamp(.0001, 10000)
        rt, kt = torch.from_numpy(poses[index]).cuda(), torch.from_numpy(k[index]).cuda()
        warper = Warper()
        images, masks = [], []
        for start in range(0, frames, 8):
            batch = slice(start, start + 8)
            b = len(rt[batch])
            r, m, _, _ = warper.forward_warp(
                rgb.expand(b, -1, -1, -1), None, z.expand(b, -1, -1, -1),
                torch.eye(4, device='cuda')[None].expand(b, -1, -1), rt[batch],
                kt[:1].expand(b, -1, -1), kt[batch])
            images.append(r.cpu())
            masks.append(m.cpu())
        # The still-image pipeline encodes the floating-point warp directly.
        pixels = torch.cat(images).permute(1, 0, 2, 3)[None]
        visible = convert_mask_video(torch.cat(masks).permute(1, 0, 2, 3)[None] * 2 - 1)
        source_pixels = rgb.cpu()[:, :, None].expand(-1, -1, frames, -1, -1).contiguous()
        text = WanTextEncoder().eval().to('cuda', torch.bfloat16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prompt = text([caption])['prompt_embeds'].cpu()
        del text
        torch.cuda.empty_cache()
        vae = WanVAEWrapper().eval().to('cuda', torch.bfloat16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref = vae.encode_to_latent(source_pixels.to('cuda', torch.bfloat16)).cpu()
            projected = vae.encode_to_latent(pixels.to('cuda', torch.bfloat16)).cpu()
        return dict(ref=ref, render=torch.cat([visible.to(projected.dtype), projected], dim=2),
                    prompt=prompt, w2c=rt.cpu()[None], intrinsics=kt.cpu()[None], frames=frames,
                    display_frames=n, latent_frames=ref.shape[1], codec='wan')


def read_warp(path, count):
    """FFV1 stores RGB and binary visibility in a single BGRA stream."""
    import numpy as np
    from .geometry import WIDTH, HEIGHT
    if isinstance(path, list):
        if not path or any(n <= 0 for _, n in path) or sum(n for _, n in path) != count:
            raise ValueError('Warp segment lengths do not match the trajectory')
        parts = [read_warp(p, n) for p, n in path]
        return tuple(np.concatenate(items, axis=0) for items in zip(*parts))
    if not path.is_file():
        raise FileNotFoundError(f'{path} missing. Restore the supplied example warp.')
    # FFmpeg replaced -vsync with -fps_mode. Preserve every frame on both versions.
    options = subprocess.check_output(['ffmpeg', '-hide_banner', '-h', 'full'])
    sync = ['-fps_mode', 'passthrough'] if b'-fps_mode' in options else ['-vsync', '0']
    cmd = ['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '4', '-i', str(path),
           '-map', '0:v:0', *sync, '-frames:v', str(count + 1), '-pix_fmt', 'rgba', '-f', 'rawvideo', '-']
    buf = subprocess.check_output(cmd)
    if len(buf) != count * HEIGHT * WIDTH * 4:
        raise ValueError(f'Warp does not match the trajectory: {path}')
    frames = np.frombuffer(buf, dtype=np.uint8).reshape(count, HEIGHT, WIDTH, 4)
    alpha = frames[..., 3]
    if not np.all((alpha == 0) | (alpha == 255)) or not np.any(alpha == 0):
        raise ValueError(f'Expected the example visibility mask in the alpha channel of {path}')
    return frames[..., :3].copy(), alpha == 255


def prepare(source, caption, trajectory_path, *, reconstruction=None, shared=None, warp=None):
    import numpy as np
    import torch
    from .geometry import reconstruct, trajectory, render
    from utils.render_warper import convert_mask_video
    from utils.wan_wrapper import WanTextEncoder, WanVAEWrapper

    torch.set_num_threads(4)
    if warp is not None and reconstruction is None:
        from .geometry import read_rgb, align_reference
        reconstruction = align_reference(read_rgb(source)), None
    elif reconstruction is None:
        with np.load(trajectory_path, allow_pickle=False) as data:
            if 'source_depth' in data:
                if Path(source).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
                    raise ValueError('source_depth requires a single reference image')
                print('Projecting the reference image with its aligned depth', flush=True)
                return prepare_rgbd(source, caption, trajectory(trajectory_path, 1), data['source_depth'])
        print(f'Reconstructing {source} with VGGT-Omega', flush=True)
        reconstruction = reconstruct(source)
    rgb, geometry = reconstruction
    route = trajectory(trajectory_path, len(rgb))
    poses, k, ids = route
    n = len(ids)
    frames = ((n + 14) // 12) * 12 - 3
    index = np.minimum(np.arange(frames), n - 1)
    with torch.no_grad():
        if warp is not None:
            print(f'Reading lossless projection and visibility from {warp}', flush=True)
            images, known = read_warp(warp, n)
        else:
            print(f'Projecting {len(rgb)} reference frames to {n} target frames', flush=True)
            images, known = render(rgb, geometry, route)
        torch.cuda.empty_cache()
        print('Encoding caption and video', flush=True)
        if shared is None:
            text = WanTextEncoder().eval().to('cuda', torch.bfloat16)
            prompt = text([caption])['prompt_embeds'].cpu()
            del text
        else:
            prompt = shared['prompt']
        torch.cuda.empty_cache()
        vae = WanVAEWrapper().eval().to('cuda', torch.bfloat16)

        def encode(pixels):
            x = torch.from_numpy(pixels).permute(3, 0, 1, 2)[None].to('cuda', torch.bfloat16)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return vae.encode_to_latent(x / 127.5 - 1).cpu()

        projected = encode(images[index])
        ref = encode(rgb[ids[index]]) if shared is None else shared['ref']
        masks = torch.from_numpy(known[index]).float()[None, None] * 2 - 1
        visible = convert_mask_video(masks).to(projected.dtype)
        return dict(ref=ref, render=torch.cat([visible, projected], dim=2), prompt=prompt,
                    w2c=torch.from_numpy(poses[index])[None], intrinsics=torch.from_numpy(k[index])[None],
                    frames=frames, display_frames=n, latent_frames=ref.shape[1], codec='wan')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--example', choices=['r309', 'r324', 'r348', 'r361', 'r373', 'r74'])
    inputs.add_argument('--input', type=Path)
    p.add_argument('--caption')
    p.add_argument('--trajectory', type=Path)
    p.add_argument('--num_gpus', '--num-gpus', type=int, choices=[1, 8], default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path)
    p.add_argument('--save-latents', action='store_true', help='Keep generated latents for comparison')
    args = p.parse_args()
    warp = None
    if args.example:
        scene = ROOT / 'examples' / args.example
        if args.trajectory is not None:
            p.error('--trajectory requires --input. Bundled examples use their original camera paths.')
        warp = scene / 'warp.mkv'
        args.input = scene / 'ref.mp4'
        args.trajectory = scene / 'trajectory.npz'
        if args.caption is None:
            args.caption = (scene / 'caption.txt').read_text().strip()
    if not args.caption or not args.trajectory:
        p.error('--input requires --caption and --trajectory')
    name = args.example or args.input.stem
    out = args.output or ROOT / 'outputs' / name
    import torch
    if torch.cuda.device_count() < args.num_gpus:
        p.error(f'Expected {args.num_gpus} visible CUDA devices')
    data = prepare(args.input, args.caption, args.trajectory, warp=warp)
    torch.cuda.empty_cache()
    if args.num_gpus == 1:
        from .engine import Engine
        engine = Engine('14B', decoder='wan', noise_source='cuda')
        try:
            engine.run(data, out, seed=args.seed, video_only=not args.save_latents)
        finally:
            engine.close()
    else:
        import tempfile
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as work:
            features = Path(work) / 'features.pt'
            torch.save(data, features)
            subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                            '--nproc-per-node=8', '-m', 'ttt_scene', '--model', '14B',
                            '--input', str(features), '--output', str(out), '--decoder', 'wan',
                            '--seed', str(args.seed), '--noise-source', 'cuda',
                            *([] if args.save_latents else ['--video-only'])], check=True)
    print('Video:', out / 'generated.mp4')


if __name__ == '__main__':
    main()
