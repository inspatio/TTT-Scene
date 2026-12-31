"""Causal camera-frustum retrieval for an older target block."""

from dataclasses import dataclass
import math

import torch


@dataclass
class RelatedBlockSelection:
    index: torch.Tensor
    score: torch.Tensor
    valid: torch.Tensor


def _camera_points(count, near, far, intrinsic, height, width):
    """Deterministically unproject a pixel/depth grid into camera space."""
    side = max(2, int(round(count ** (1.0 / 3.0))))
    device, dtype = intrinsic.device, intrinsic.dtype
    z = torch.linspace(float(near), float(far), side, device=device, dtype=dtype)
    u = torch.linspace(0.5, float(width) - 0.5, side, device=device, dtype=dtype)
    v = torch.linspace(0.5, float(height) - 0.5, side, device=device, dtype=dtype)
    zz, vv, uu = torch.meshgrid(z, v, u, indexing="ij")
    pixels = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1).reshape(-1, 3)
    rays = pixels @ torch.linalg.inv(intrinsic).transpose(-1, -2)
    xyz = rays * zz.reshape(-1, 1)
    return torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)


def _current_frustum_points_world(
    w2c, intrinsics, current, chunk_size, height, width, near, far, samples
):
    """Unproject the current block once; candidates reuse these world points."""
    points = []
    for offset in range(int(chunk_size)):
        frame = int(current) * int(chunk_size) + offset
        camera_points = _camera_points(
            samples, near, far, intrinsics[frame], height, width
        )
        points.append(
            camera_points @ torch.linalg.inv(w2c[frame]).transpose(-1, -2)
        )
    return points


def _overlap_from_world_points(
    world_points, history_w2c, history_k, height, width, near, far
):
    scores = []
    for points_world, w2c, intrinsic in zip(
        world_points, history_w2c, history_k
    ):
        points_history = points_world @ w2c.transpose(-1, -2)
        z = points_history[:, 2]
        projected = points_history[:, :3] @ intrinsic.transpose(-1, -2)
        denom = projected[:, 2]
        u = projected[:, 0] / denom.clamp_min(1e-8)
        v = projected[:, 1] / denom.clamp_min(1e-8)
        valid = (z >= near) & (z <= far)
        valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
        scores.append(valid.float().mean())
    return torch.stack(scores).mean()


def frustum_overlap(
    current_w2c,
    history_w2c,
    current_k,
    history_k,
    height,
    width,
    near,
    far,
    samples=4096,
):
    """Fraction of the current finite frustum also inside the history frustum."""
    points_current = _camera_points(
        samples,
        near,
        far,
        current_k.to(current_w2c.dtype),
        height,
        width,
    )
    points_world = (
        points_current @ torch.linalg.inv(current_w2c).transpose(-1, -2)
    )
    points_history = points_world @ history_w2c.transpose(-1, -2)
    z = points_history[:, 2]
    projected = (
        points_history[:, :3]
        @ history_k.to(points_history.dtype).transpose(-1, -2)
    )
    denom = projected[:, 2]
    u = projected[:, 0] / denom.clamp_min(1e-8)
    v = projected[:, 1] / denom.clamp_min(1e-8)
    valid = (z >= near) & (z <= far)
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return valid.float().mean()


def _block_overlap(
    w2c,
    intrinsics,
    current,
    history,
    chunk_size,
    height,
    width,
    near,
    far,
    samples,
    world_points=None,
):
    if world_points is not None:
        history_start = int(history) * int(chunk_size)
        history_stop = history_start + int(chunk_size)
        return _overlap_from_world_points(
            world_points,
            w2c[history_start:history_stop],
            intrinsics[history_start:history_stop],
            height,
            width,
            near,
            far,
        )
    scores = []
    for offset in range(chunk_size):
        ci = current * chunk_size + offset
        hi = history * chunk_size + offset
        scores.append(
            frustum_overlap(
                w2c[ci],
                w2c[hi],
                intrinsics[ci],
                intrinsics[hi],
                height,
                width,
                near,
                far,
                samples,
            )
        )
    return torch.stack(scores).mean()


def _block_pose_distance(w2c, current, history, chunk_size, far):
    """Dimensionless SE(3) distance used only to break overlap near-ties."""
    current_pose = w2c[current * chunk_size : (current + 1) * chunk_size]
    history_pose = w2c[history * chunk_size : (history + 1) * chunk_size]
    current_center = torch.linalg.inv(current_pose)[:, :3, 3]
    history_center = torch.linalg.inv(history_pose)[:, :3, 3]
    translation = torch.linalg.vector_norm(
        current_center - history_center, dim=-1
    )
    relative_rotation = (
        current_pose[:, :3, :3]
        @ history_pose[:, :3, :3].transpose(-1, -2)
    )
    cosine = (
        (relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
    ).clamp(-1, 1)
    angle = torch.acos(cosine)
    return (
        translation / max(float(far), 1e-6) + angle / math.pi
    ).mean()


def select_related_blocks(
    target_w2c,
    intrinsics,
    block_index,
    chunk_size,
    image_height,
    image_width,
    min_overlap=0.5,
    near=0.1,
    far=8.0,
    samples=4096,
    overlap_tie_tolerance=0.01,
    strategy="legacy",
    diagnostics=False,
):
    """Select one block from ``[0, i-2]`` for every batch item.

    Frustum overlap is the primary score. Camera-pose distance only chooses
    among candidates whose overlap is within ``overlap_tie_tolerance`` of the
    maximum, and therefore cannot rescue a candidate below ``min_overlap``.
    """
    if strategy in ("frame_greedy_1p5", "frame_greedy_1p2"):
        from .related_frame_selector import select_related_frames
        return select_related_frames(target_w2c, intrinsics, block_index, chunk_size,
            image_height, image_width, near=near, far=far, samples=samples,
            diagnostics=diagnostics, budget=2 if strategy == "frame_greedy_1p2" else 5)
    if strategy in ("union_coverage", "union_coverage_no_threshold"):
        from .related_block_union import select_union_blocks
        return select_union_blocks(
            target_w2c, intrinsics, block_index, chunk_size, image_height,
            image_width, 0.0 if strategy == "union_coverage_no_threshold" else min_overlap,
            near, far, samples, overlap_tie_tolerance,
            diagnostics=diagnostics,
            legacy_zero_gain_fallback=(strategy != "union_coverage_no_threshold"),
            legacy_min_overlap=min_overlap,
        )
    if strategy != "legacy":
        raise ValueError(f"Unknown retrieval strategy: {strategy}")
    if float(near) <= 0 or float(far) <= float(near):
        raise ValueError(f"invalid frustum depth range near={near}, far={far}")
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    batch = target_w2c.shape[0]
    indices = torch.full(
        (batch,), -1, device=target_w2c.device, dtype=torch.long
    )
    scores = torch.zeros(
        batch, device=target_w2c.device, dtype=torch.float32
    )
    if int(block_index) < 2:
        return RelatedBlockSelection(indices, scores, scores.bool())
    for batch_index in range(batch):
        world_points = _current_frustum_points_world(
            target_w2c[batch_index],
            intrinsics[batch_index],
            int(block_index),
            int(chunk_size),
            int(image_height),
            int(image_width),
            float(near),
            float(far),
            int(samples),
        )
        candidates = torch.stack(
            [
                _block_overlap(
                    target_w2c[batch_index],
                    intrinsics[batch_index],
                    int(block_index),
                    candidate,
                    int(chunk_size),
                    int(image_height),
                    int(image_width),
                    float(near),
                    float(far),
                    int(samples),
                    world_points=world_points,
                )
                for candidate in range(int(block_index) - 1)
            ]
        )
        best_score = candidates.max()
        scores[batch_index] = best_score
        if best_score <= float(min_overlap):
            continue
        tie_floor = torch.maximum(
            best_score - float(overlap_tie_tolerance),
            best_score.new_tensor(float(min_overlap)),
        )
        tie_indices = torch.nonzero(
            (candidates >= tie_floor) & (candidates > float(min_overlap)), as_tuple=False
        ).flatten()
        if tie_indices.numel() == 1:
            best_index = tie_indices[0]
        else:
            pose_distances = torch.stack(
                [
                    _block_pose_distance(
                        target_w2c[batch_index],
                        int(block_index),
                        int(candidate),
                        int(chunk_size),
                        float(far),
                    )
                    for candidate in tie_indices.tolist()
                ]
            )
            best_index = tie_indices[pose_distances.argmin()]
        indices[batch_index] = best_index
        scores[batch_index] = candidates[best_index]
    return RelatedBlockSelection(indices, scores, indices >= 0)


def clear_related_cache(cache):
    """Clear the replaceable related slot before selecting the next block."""
    for block_cache in cache:
        block_cache.pop("related_k", None)
        block_cache.pop("related_v", None)
        block_cache.pop("related_camera", None)
        block_cache.pop("ttt_related_k_raw", None)
        block_cache.pop("ttt_related_spatial_tokens", None)


def gather_blocks(video, indices, chunk_size):
    """Gather per-sample blocks; invalid indices produce zeros."""
    if indices.ndim == 2:
        from .related_frame_selector import gather_frames
        return gather_frames(video, indices)
    blocks = []
    for batch_index, index in enumerate(indices.tolist()):
        if index < 0:
            blocks.append(
                torch.zeros_like(video[batch_index : batch_index + 1, :, :chunk_size])
            )
        else:
            start = index * int(chunk_size)
            blocks.append(
                video[
                    batch_index : batch_index + 1,
                    :,
                    start : start + int(chunk_size),
                ]
            )
    return torch.cat(blocks, dim=0)


def gather_history_camera(camera, indices, chunk_size):
    """Gather packed per-latent poses using exactly the history feature indices."""
    if camera is None:
        return None
    if camera.ndim != 3 or camera.shape[-1] != 48:
        raise ValueError("Expected packed history cameras [B,F,48]")
    # Reuse the feature gather for both per-frame and legacy per-block selections.
    return gather_blocks(camera.transpose(1, 2)[..., None, None], indices,
                         chunk_size).squeeze(-1).squeeze(-1).transpose(1, 2).contiguous()
