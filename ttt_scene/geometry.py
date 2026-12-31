"""Estimate video geometry in first-camera coordinates and project to a target path."""
from .bootstrap import ROOT, setup
setup()

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

WIDTH, HEIGHT = 832, 480
CHECKPOINT = ROOT / 'checkpoints/VGGT-Omega/vggt_omega_1b_512.pt'


def read_rgb(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f'No frames decoded from {path}')
    return np.stack(frames)


@torch.no_grad()
def estimate(rgb, checkpoint=CHECKPOINT):
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import _balanced_target_shape
    from vggt_omega.utils.pose_enc import encoding_to_camera

    model = VGGTOmega().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    oh, ow = rgb.shape[1:3]
    h, w = _balanced_target_shape(oh / ow, 512, 16)
    frames = np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BICUBIC)) for f in rgb])
    images = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().float().div_(255)
    pred = model.cuda()(images.cuda())
    extrinsic, intrinsic = encoding_to_camera(pred['pose_enc'], (h, w))
    cameras = np.tile(np.eye(4, dtype=np.float32), (len(rgb), 1, 1))
    cameras[:, :3] = extrinsic[0].float().cpu().numpy()
    cameras = cameras @ np.linalg.inv(cameras[0])
    k = intrinsic[0].float().cpu().numpy()
    k[:, 0] *= ow / w
    k[:, 1] *= oh / h
    z = pred['depth'][0, ..., 0].float().cpu().numpy()
    if not np.isfinite(z).all() or z.min() <= 0:
        raise ValueError('Invalid depth prediction')
    return z, k, cameras


def reconstruct(path):
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    python = os.environ.get('TTT_SCENE_GEOMETRY_PYTHON')
    if not python:
        return _reconstruct(path)
    # Keep the geometry model and its CUDA runtime out of the generator process.
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        dest = Path(directory) / 'geometry.npz'
        subprocess.run([python, '-B', '-m', 'ttt_scene.geometry', str(path), str(dest)], check=True)
        with np.load(dest, allow_pickle=False) as data:
            return data['rgb'], (data['depth'], data['k'], data['poses'])


def reference_crop(h, w):
    cw, ch = min(w, int(h * WIDTH / HEIGHT)), min(h, int(w * HEIGHT / WIDTH))
    x, y = (w - cw) // 2, (h - ch) // 2
    return np.s_[y:y + ch, x:x + cw]


def align_reference(rgb):
    h, w = rgb.shape[1:3]
    if (w, h) == (WIDTH, HEIGHT):
        return rgb
    crop = reference_crop(h, w)
    return np.stack([np.asarray(Image.fromarray(f[crop]).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)) for f in rgb])


def _reconstruct(path):
    rgb = read_rgb(path)
    z, k, cameras = estimate(rgb)
    h, w = rgb.shape[1:3]
    # Keep the full field of view during reconstruction, then crop RGB and depth together.
    crop = reference_crop(h, w)
    y, x = crop[0].start, crop[1].start
    cw, ch = crop[1].stop - x, crop[0].stop - y
    size = (WIDTH, HEIGHT)
    rgb = align_reference(rgb)
    k[:, 0, 2] -= x
    k[:, 1, 2] -= y
    k[:, 0] *= WIDTH / cw
    k[:, 1] *= HEIGHT / ch
    depth = np.stack([cv2.resize(cv2.resize(f, (w, h), interpolation=cv2.INTER_NEAREST)[crop],
                                 size, interpolation=cv2.INTER_NEAREST) for f in z])
    return rgb, (depth, k, cameras)


def trajectory(path, source_count):
    with np.load(path, allow_pickle=False) as data:
        poses = data['target_w2c'].astype(np.float32)
        k = data['intrinsics'].astype(np.float32)
        ids = data['source_ids'] if 'source_ids' in data else np.rint(
            np.linspace(0, source_count - 1, len(poses))).astype(np.int64)
    n = len(poses)
    if not n or poses.shape != (n, 4, 4) or k.shape != (n, 3, 3):
        raise ValueError('Expected target_w2c [T,4,4] and intrinsics [T,3,3]')
    if not np.isfinite(poses).all() or not np.isfinite(k).all() or np.any(k[:, (0, 1), (0, 1)] <= 0):
        raise ValueError('Invalid camera parameters')
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= source_count:
        raise ValueError('source_ids must index the decoded reference frames')
    return poses, k, ids


def backproject(grid, depth, k, pose):
    xyz = grid @ np.linalg.inv(k).T
    xyz *= depth.reshape(-1, 1)
    camera = np.linalg.inv(pose)
    # Match the original three-term FP32 fused dot product across BLAS builds.
    world = xyz[:, :1] * camera[:3, 0]
    for j in (1, 2):
        world = (world + xyz[:, j:j + 1].astype(np.float64) * camera[:3, j]).astype(np.float32)
    return world + camera[:3, 3]


def splat(points, colors, extrinsic, intrinsic):
    xyz = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    z = xyz[:, 2]
    uv = (xyz @ intrinsic.T)[:, :2] / z[:, None].clamp_min(1e-6)
    valid = ((z > 1e-5) & (uv[:, 0] > -1) & (uv[:, 0] < WIDTH)
             & (uv[:, 1] > -1) & (uv[:, 1] < HEIGHT))
    uv, z, colors = uv[valid], z[valid], colors[valid]
    accum = points.new_zeros((HEIGHT * WIDTH, 4))
    if len(z):
        log_z = torch.log1p(z.clamp(0, 1000))
        depth_weight = torch.exp(-50 * log_z / log_z.max().clamp_min(1e-5))
        base = uv.floor().long()
        frac = uv - base
        for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
            x, y = base[:, 0] + dx, base[:, 1] + dy
            inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
            wx = frac[:, 0] if dx else 1 - frac[:, 0]
            wy = frac[:, 1] if dy else 1 - frac[:, 1]
            w = (depth_weight * wx * wy)[:, None]
            values = torch.cat([colors * w, w], 1)
            # Atomic sums at a pixel can otherwise vary across identical runs.
            enabled = torch.are_deterministic_algorithms_enabled()
            warn = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                accum.index_add_(0, y[inside] * WIDTH + x[inside], values[inside])
            finally:
                torch.use_deterministic_algorithms(enabled, warn_only=warn)
    # Filter the accumulated weights with the same tent as the colors before division.
    kernel = points.new_tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
    image = accum.view(HEIGHT, WIDTH, 4).permute(2, 0, 1)[None]
    sums = F.conv2d(image, kernel.expand(4, 1, 3, 3), padding=1, groups=4)[0].permute(1, 2, 0)
    visible = sums[:, :, 3:] > 0
    rgb = torch.where(visible, sums[:, :, :3] / sums[:, :, 3:].clamp_min(1e-30), -1.)
    return ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy(), visible[..., 0].cpu().numpy()


@torch.no_grad()
def render(rgb, geometry, route):
    depth, source_k, source_pose = geometry
    poses, k, ids = route
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    grid = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3).astype(np.float32)
    images = np.empty((len(ids), HEIGHT, WIDTH, 3), np.uint8)
    known = np.empty(images.shape[:-1], bool)
    last = None
    for i, sid in enumerate(ids):
        if sid != last:
            points = backproject(grid, depth[sid], source_k[sid], source_pose[sid])
            points = torch.from_numpy(points).cuda()
            colors = torch.from_numpy(rgb[sid].reshape(-1, 3).astype(np.float32) / 127.5 - 1).cuda()
            last = sid
        images[i], known[i] = splat(points, colors, torch.from_numpy(poses[i]).cuda(),
                                    torch.from_numpy(k[i]).cuda())
    if ids[0] == 0 and np.allclose(poses[0], np.eye(4), atol=1e-5) and np.allclose(k[0], source_k[0], rtol=.03, atol=3):
        images[0], known[0] = rgb[0], True
    return images, known


if __name__ == '__main__':
    import sys
    torch.set_num_threads(2)
    rgb, (depth, k, poses) = _reconstruct(sys.argv[1])
    np.savez(sys.argv[2], rgb=rgb, depth=depth, k=k, poses=poses)
