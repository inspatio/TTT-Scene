"""Whole-block retrieval using coverage complementary to the previous block.

All masks use the original per-frame intrinsics, finite depth grid and w2c
convention. This module only chooses indices; it never encodes history.
"""
import torch

from .related_block_selector import (
    RelatedBlockSelection, _block_pose_distance, _current_frustum_points_world,
    select_related_blocks,
)


def block_visibility(world_points, history_w2c, history_k, height, width, near, far):
    """Return [source-frame, target-frame, point] visibility (all cross-pairs)."""
    sources = []
    for pose, intrinsic in zip(history_w2c, history_k):
        targets = []
        for points in world_points:
            camera = points @ pose.transpose(-1, -2)
            projected = camera[:, :3] @ intrinsic.transpose(-1, -2)
            u = projected[:, 0] / projected[:, 2].clamp_min(1e-8)
            v = projected[:, 1] / projected[:, 2].clamp_min(1e-8)
            targets.append((camera[:, 2] >= near) & (camera[:, 2] <= far)
                           & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        sources.append(torch.stack(targets))
    return torch.stack(sources)


def rank_candidates(baseline, masks, paired_scores, pose_distances, min_overlap, tie_tolerance,
                    legacy_zero_gain_fallback=True):
    """Pure ranking on [candidate,target,point] masks, separated for validation.

Return None for no eligible candidate, -1 for exact legacy fallback, or an
index. Integer coverage counts avoid float rounding in lexicographic ties.
"""
    coverage = masks.float().mean(dim=2)
    eligible = coverage.mean(dim=1) > float(min_overlap)
    if not bool(eligible.any()):
        return None, 'no_union_candidate_above_threshold'
    novel = masks & ~baseline.unsqueeze(0)
    if not bool(novel[eligible].any()):
        if legacy_zero_gain_fallback:
            return -1, 'zero_gain_legacy_fallback'
        standalone = coverage.mean(dim=1)
        best = float(standalone[eligible].max())
        finalists = torch.nonzero(eligible & (standalone >= best-float(tie_tolerance)),
                                  as_tuple=False).flatten().tolist()
        return min(finalists, key=lambda j: (float(pose_distances[j]),j)), 'zero_gain_overlap_fallback'
    final_counts = (masks | baseline.unsqueeze(0)).sum(dim=2)
    fairness = final_counts.sort(dim=1).values
    finalists = torch.nonzero(eligible, as_tuple=False).flatten().tolist()
    keys = fairness.detach().cpu().tolist()
    best_key = max(tuple(keys[j]) for j in finalists)
    finalists = [j for j in finalists if tuple(keys[j]) == best_key]
    best_paired = max(float(paired_scores[j]) for j in finalists)
    finalists = [j for j in finalists if float(paired_scores[j]) >= best_paired - float(tie_tolerance)]
    chosen = min(finalists, key=lambda j: (float(pose_distances[j]), j))
    return chosen, 'union_coverage'


@torch.no_grad()
def select_union_blocks(target_w2c, intrinsics, block_index, chunk_size,
                        image_height, image_width, min_overlap=0.5, near=0.1,
                        far=8.0, samples=4096, overlap_tie_tolerance=0.01,
                        diagnostics=False, legacy_zero_gain_fallback=True,
                        legacy_min_overlap=None):
    if not 0 < float(near) < float(far):
        raise ValueError('Expected 0 < near < far')
    if int(chunk_size) <= 0:
        raise ValueError('chunk_size must be positive')
    batch, current, chunk = target_w2c.shape[0], int(block_index), int(chunk_size)
    legacy_min_overlap = min_overlap if legacy_min_overlap is None else legacy_min_overlap
    indices = torch.full((batch,), -1, device=target_w2c.device, dtype=torch.long)
    scores = torch.zeros(batch, device=target_w2c.device, dtype=torch.float32)
    reports = []
    if current < 2:
        result = RelatedBlockSelection(indices, scores, indices >= 0)
        if diagnostics:
            result.diagnostics = [{'reason': 'insufficient_history', 'candidates': []} for _ in range(batch)]
        return result
    for b in range(batch):
        poses, ks = target_w2c[b], intrinsics[b]
        # Geometry must not inherit the model forward's BF16 autocast.
        with torch.autocast(device_type=target_w2c.device.type, enabled=False):
            points = _current_frustum_points_world(poses, ks, current, chunk,
                        image_height, image_width, near, far, samples)
            visibility = []
            for history in range(current):
                start = history * chunk
                visibility.append(block_visibility(points, poses[start:start+chunk],
                    ks[start:start+chunk], image_height, image_width, near, far))
            # The previous block is context, never a retrieval candidate.
            baseline = visibility[-1].any(dim=0)
            masks = torch.stack([v.any(dim=0) for v in visibility[:-1]])
            paired = torch.stack([torch.stack([v[k, k].float().mean() for k in range(chunk)]).mean()
                                  for v in visibility[:-1]])
            distances = torch.stack([_block_pose_distance(poses, current, j, chunk, far)
                                     for j in range(current-1)])
        chosen, reason = rank_candidates(baseline, masks, paired, distances,
                                          min_overlap, overlap_tie_tolerance,
                                          legacy_zero_gain_fallback)
        coverage = masks.float().mean(dim=2)
        union_scores = coverage.mean(dim=1)
        scores[b] = union_scores.max()
        legacy = None
        if reason == 'zero_gain_legacy_fallback' or diagnostics:
            legacy = select_related_blocks(target_w2c[b:b+1], intrinsics[b:b+1],
                current, chunk, image_height, image_width, legacy_min_overlap, near,
                far, samples, overlap_tie_tolerance, strategy='legacy')
        if reason == 'zero_gain_legacy_fallback':
            # Exact old decision, including its original strict paired threshold.
            indices[b], scores[b] = legacy.index[0], legacy.score[0]
        elif chosen is not None:
            indices[b], scores[b] = chosen, union_scores[chosen]
        if diagnostics:
            final = masks | baseline.unsqueeze(0)
            novel = masks & ~baseline.unsqueeze(0)
            selected = int(indices[b])
            old_index = int(legacy.index[0])
            def grid(mask):
                side = round(mask.shape[-1] ** (1/3))
                return mask.float().reshape(chunk, side, side, side).mean(dim=1).cpu().tolist()
            reports.append(dict(
                reason=reason, score_kind='legacy_paired' if reason == 'zero_gain_legacy_fallback' else 'candidate_union',
                minimum_union_overlap=float(min_overlap),
                previous_block=current-1, selected=selected, legacy_selected=old_index,
                legacy_score=float(legacy.score[0]), baseline=baseline.float().mean(dim=1).cpu().tolist(),
                selected_final=(final[selected] if selected >= 0 else baseline).float().mean(dim=1).cpu().tolist(),
                candidates=[dict(index=j, paired=float(paired[j]), union=float(union_scores[j]),
                    eligible=bool(union_scores[j] > min_overlap), coverage=coverage[j].cpu().tolist(),
                    final=final[j].float().mean(dim=1).cpu().tolist(),
                    new=novel[j].float().mean(dim=1).cpu().tolist(), pose_distance=float(distances[j]))
                    for j in range(current-1)],
                grids=dict(baseline=grid(baseline),
                    old_new=grid(novel[old_index]) if old_index >= 0 else grid(torch.zeros_like(baseline)),
                    new_new=grid(novel[selected]) if selected >= 0 else grid(torch.zeros_like(baseline))),
            ))
    result = RelatedBlockSelection(indices, scores, indices >= 0)
    if diagnostics:
        result.diagnostics = reports
    return result
