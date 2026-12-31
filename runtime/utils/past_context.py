from typing import Optional

import torch


def _as_batched_depths(depths: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if depths is None:
        return None
    if depths.ndim == 4:
        depths = depths.unsqueeze(0)
    if depths.ndim != 5:
        return None
    # Accept [B, C, T, H, W] and [B, T, C, H, W].
    if depths.shape[1] in (1, 3) and depths.shape[2] not in (1, 3):
        depths = depths.permute(0, 2, 1, 3, 4)
    return depths


def _as_batched_camera(camera: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if camera is None:
        return None
    if camera.ndim == 3:
        camera = camera.unsqueeze(0)
    if camera.ndim != 4:
        return None
    return camera


def get_batch_geometry(batch: dict):
    depths = batch.get("depths")
    if depths is None:
        depths = batch.get("depth")
    intrinsics = batch.get("intrinsics")
    extrinsics = batch.get("target_extrinsics")
    if extrinsics is None:
        extrinsics = batch.get("extrinsics")
    return depths, intrinsics, extrinsics


def _geometry_descriptor_for_frame(
    depths: torch.Tensor,
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
    frame_index: int,
    grid_size: int,
    device,
) -> Optional[torch.Tensor]:
    depths = _as_batched_depths(depths)
    intrinsics = _as_batched_camera(intrinsics)
    extrinsics = _as_batched_camera(extrinsics)
    if depths is None or intrinsics is None or extrinsics is None:
        return None

    depths = depths.to(device=device, dtype=torch.float32)
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    extrinsics = extrinsics.to(device=device, dtype=torch.float32)

    batch_size = max(depths.shape[0], intrinsics.shape[0], extrinsics.shape[0])
    if depths.shape[0] == 1 and batch_size > 1:
        depths = depths.expand(batch_size, -1, -1, -1, -1)
    if intrinsics.shape[0] == 1 and batch_size > 1:
        intrinsics = intrinsics.expand(batch_size, -1, -1, -1)
    if extrinsics.shape[0] == 1 and batch_size > 1:
        extrinsics = extrinsics.expand(batch_size, -1, -1, -1)
    if depths.shape[0] != batch_size or intrinsics.shape[0] != batch_size or extrinsics.shape[0] != batch_size:
        return None

    num_frames = min(depths.shape[1], intrinsics.shape[1], extrinsics.shape[1])
    if num_frames <= 0:
        return None
    frame_index = min(max(int(frame_index), 0), num_frames - 1)

    depth = depths[:, frame_index]
    if depth.ndim == 4:
        depth = depth[:, 0]
    elif depth.ndim != 3:
        return None

    k = intrinsics[:, frame_index]
    tcw = extrinsics[:, frame_index]
    h, w = depth.shape[-2:]
    grid = max(2, int(grid_size))
    ys = torch.linspace(0, h - 1, grid, device=device).round().long()
    xs = torch.linspace(0, w - 1, grid, device=device).round().long()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    x_flat = xx.reshape(-1)
    y_flat = yy.reshape(-1)
    z = depth[:, y_flat, x_flat].clamp(1e-4, 10000.0)

    fx = k[:, 0, 0].clamp_min(1e-6).unsqueeze(-1)
    fy = k[:, 1, 1].clamp_min(1e-6).unsqueeze(-1)
    cx = k[:, 0, 2].unsqueeze(-1)
    cy = k[:, 1, 2].unsqueeze(-1)
    x_cam = (x_flat.float().unsqueeze(0) - cx) / fx * z
    y_cam = (y_flat.float().unsqueeze(0) - cy) / fy * z
    points_cam = torch.stack([x_cam, y_cam, z], dim=-1)

    rot = tcw[:, :3, :3]
    trans = tcw[:, :3, 3]
    points_world = torch.matmul(
        rot.transpose(1, 2).unsqueeze(1),
        (points_cam - trans.unsqueeze(1)).unsqueeze(-1),
    ).squeeze(-1)
    return torch.nan_to_num(points_world).flatten(1)


def build_block_geometry_descriptors(
    batch: Optional[dict],
    *,
    device,
    num_frame_per_block: int,
    total_target_latent_blocks: int,
    grid_size: int = 8,
) -> Optional[torch.Tensor]:
    if batch is None:
        return None
    depths, intrinsics, extrinsics = get_batch_geometry(batch)
    if depths is None or intrinsics is None or extrinsics is None:
        return None

    descriptors = []
    burnin_blocks = int(batch.get("burnin_blocks", 0) or 0)
    if burnin_blocks > 0:
        burnin_depths = batch.get("burnin_depths")
        burnin_intrinsics = batch.get("burnin_intrinsics")
        burnin_extrinsics = batch.get("burnin_target_extrinsics", batch.get("burnin_extrinsics"))
        if burnin_depths is not None and burnin_intrinsics is not None and burnin_extrinsics is not None:
            for block_index in range(burnin_blocks):
                mid_latent = block_index * num_frame_per_block + num_frame_per_block // 2
                mid_frame = mid_latent * 4
                desc = _geometry_descriptor_for_frame(
                    burnin_depths,
                    burnin_intrinsics,
                    burnin_extrinsics,
                    mid_frame,
                    grid_size,
                    device,
                )
                descriptors.append(desc)

    for block_index in range(total_target_latent_blocks):
        mid_latent = block_index * num_frame_per_block + num_frame_per_block // 2
        mid_frame = mid_latent * 4
        desc = _geometry_descriptor_for_frame(depths, intrinsics, extrinsics, mid_frame, grid_size, device)
        descriptors.append(desc)

    if not descriptors or any(desc is None for desc in descriptors):
        return None
    return torch.stack(descriptors, dim=1)


def select_nearest_past_block(descriptors: Optional[torch.Tensor], current_global_block: int) -> Optional[torch.Tensor]:
    if descriptors is None or current_global_block <= 0:
        return None
    current = descriptors[:, current_global_block:current_global_block + 1]
    past = descriptors[:, :current_global_block]
    if current.shape[1] == 0 or past.shape[1] == 0:
        return None
    dist = ((past - current) ** 2).mean(dim=-1)
    return dist.argmin(dim=1)


def select_spatial_topk_temporal_farthest_past_block(
    descriptors: Optional[torch.Tensor],
    current_global_block: int,
    *,
    top_k: int = 5,
):
    if descriptors is None or current_global_block <= 0:
        return None, None, None, None
    current = descriptors[:, current_global_block:current_global_block + 1]
    past = descriptors[:, :current_global_block]
    if current.shape[1] == 0 or past.shape[1] == 0:
        return None, None, None, None

    dist = ((past - current) ** 2).mean(dim=-1)
    k = min(max(int(top_k), 1), dist.shape[1])
    topk_distances, topk_indices = torch.topk(dist, k=k, dim=1, largest=False)
    temporal_distance = current_global_block - topk_indices
    choice_in_topk = temporal_distance.argmax(dim=1)
    selected = topk_indices.gather(1, choice_in_topk.view(-1, 1)).squeeze(1)
    selected_distance = topk_distances.gather(1, choice_in_topk.view(-1, 1)).squeeze(1)
    selected_temporal_distance = temporal_distance.gather(1, choice_in_topk.view(-1, 1)).squeeze(1)
    return selected, selected_distance, topk_indices, selected_temporal_distance


def gather_blocks_by_index(blocks: Optional[torch.Tensor], indices: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if blocks is None or indices is None:
        return None
    indices = indices.to(device=blocks.device, dtype=torch.long)
    if indices.shape[0] == 1 and blocks.shape[0] > 1:
        indices = indices.expand(blocks.shape[0])
    if indices.shape[0] != blocks.shape[0]:
        return None
    gathered = []
    for batch_index in range(blocks.shape[0]):
        block_index = int(indices[batch_index].item())
        if block_index < 0 or block_index >= blocks.shape[1]:
            return None
        gathered.append(blocks[batch_index, block_index])
    return torch.stack(gathered, dim=0)
