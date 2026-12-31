"""WorldCrafter ranking with native intrinsics/depth and a recent1 + retrieved5 budget.

Indices are latent-frame indices, sorted chronologically AFTER greedy selection. Geometry never
reads target RGB. Related encoding remains an independent exact-K/V pass.
"""
import torch
from .related_block_selector import RelatedBlockSelection, _current_frustum_points_world
from .related_block_union import block_visibility


def frontier_ratio(mask, frontier):
    cells = frontier.sum(dim=1).float()
    covered = (mask & frontier).sum(dim=-1).float()
    return torch.where(cells > 0, covered / cells.clamp_min(1), torch.ones_like(cells))


def greedy_select_masks(anchor, candidates, frontier, frame_ids, budget=5, diagnostics=True):
    """Match WorldCrafter's ranking, bridge gate, fill and recency tie-break."""
    if candidates.ndim != 3 or candidates.shape[1:] != anchor.shape:
        raise ValueError('Expected candidate x target x cell masks')
    if len(frame_ids) != candidates.shape[0] or len(set(frame_ids)) != len(frame_ids):
        raise ValueError('Candidate frame IDs must be unique and match masks')
    available = torch.ones(len(frame_ids), device=anchor.device, dtype=torch.bool)
    covered = anchor.clone()
    selected, steps = [], []
    for slot in range(min(int(budget), len(frame_ids))):
        resulting = covered.unsqueeze(0) | candidates
        full_ratio = resulting.float().mean(dim=2)
        front_ratio = frontier_ratio(resulting, frontier)
        bridge_cells = (candidates & covered.unsqueeze(0)).sum(dim=(1, 2)).float()
        candidate_cells = candidates.sum(dim=(1, 2)).float()
        bridge_fraction = bridge_cells / candidate_cells.clamp_min(1)
        new_fov = candidates & ~covered.unsqueeze(0)
        new_fov_per_target = new_fov.sum(dim=2).float()
        new_frontier_per_target = (new_fov & frontier.unsqueeze(0)).sum(dim=2).float()
        rows = torch.cat((full_ratio.sort(dim=1).values, front_ratio[:, -1:],
            front_ratio.sort(dim=1).values, new_fov_per_target.sum(1, keepdim=True),
            new_frontier_per_target.sum(1, keepdim=True)), dim=1)
        eligible = available & (bridge_cells > 0)
        disconnected = not bool(eligible.any())
        if disconnected:
            eligible = available
        keys = rows.detach().cpu().double().tolist()
        choices = torch.nonzero(eligible, as_tuple=False).flatten().tolist()
        chosen = max(choices, key=lambda j: (*keys[j], int(frame_ids[j])))
        covered = resulting[chosen]
        available[chosen] = False
        selected.append(int(frame_ids[chosen]))
        if diagnostics:
            if disconnected:
                kind = 'disconnected_fill'
            elif int(new_frontier_per_target[chosen].sum()) > 0:
                kind = 'connected_frontier_advance'
            elif int(new_fov_per_target[chosen].sum()) > 0:
                kind = 'connected_coverage_refinement'
            else:
                kind = 'connected_saturated_fill'
            steps.append(dict(slot=slot, latent=int(frame_ids[chosen]), kind=kind,
                bridge_fraction=float(bridge_fraction[chosen]),
                raw_new_fov_cells_per_target=new_fov_per_target[chosen].int().cpu().tolist(),
                raw_new_frontier_cells_per_target=new_frontier_per_target[chosen].int().cpu().tolist(),
                absolute_fov_coverage_per_target=full_ratio[chosen].cpu().tolist(),
                frontier_coverage_per_target=front_ratio[chosen].cpu().tolist()))
    return selected, covered, steps


@torch.no_grad()
def select_related_frames(target_w2c, intrinsics, block_index, chunk_size,
                          image_height, image_width, near=.1, far=8., samples=4096,
                          diagnostics=False, budget=5):
    if int(chunk_size) != 3:
        raise ValueError('The recent1 + related5 layout requires three-frame chunks')
    if not 0 < float(near) < float(far):
        raise ValueError('Expected 0 < near < far')
    start = int(block_index) * int(chunk_size)
    if start < 0 or start+chunk_size > target_w2c.shape[1]:
        raise ValueError('Target chunk is outside camera history')
    if target_w2c.shape[:2] != intrinsics.shape[:2]:
        raise ValueError('Each latent frame must have its own pose and intrinsics')
    batch = target_w2c.shape[0]
    if budget not in (2, 5):
        raise ValueError("Retrieved frame budget must be 2 or 5")
    count = min(budget, max(0, start-1))
    indices = torch.empty((batch, count), device=target_w2c.device, dtype=torch.long)
    scores = torch.zeros(batch, device=target_w2c.device, dtype=torch.float32)
    reports = []
    if not start:
        result = RelatedBlockSelection(indices, scores, torch.zeros_like(scores, dtype=torch.bool))
        if diagnostics:
            result.diagnostics = [dict(anchor=None, selected=[], greedy_selected=[], history_bank_order=[], reason='no_history', steps=[]) for _ in range(batch)]
        return result
    for b in range(batch):
        # Model BF16 autocast must never lower camera geometry precision.
        with torch.autocast(device_type=target_w2c.device.type, enabled=False):
            poses, ks = target_w2c[b].float(), intrinsics[b].float()
            points = _current_frustum_points_world(poses, ks, block_index, chunk_size,
                image_height, image_width, near, far, samples)
            visibility = block_visibility(points, poses[:start], ks[:start],
                image_height, image_width, near, far)
            anchor, candidates = visibility[-1], visibility[:-1]
            # Each target's frontier excludes the anchor and earlier TARGET
            # frusta. This uses known camera trajectory only, never future RGB.
            earlier_targets = block_visibility(points, poses[start:start+chunk_size-1],
                ks[start:start+chunk_size-1], image_height, image_width, near, far)
            prior = torch.cat((anchor.unsqueeze(0), earlier_targets), dim=0)
            chronological = torch.arange(chunk_size, device=poses.device)[:, None] <= torch.arange(chunk_size, device=poses.device)[None, :]
            frontier = ~(prior & chronological.unsqueeze(-1)).any(dim=0)
            chosen, covered, steps = greedy_select_masks(anchor, candidates, frontier,
                list(range(start-1)), budget=count, diagnostics=diagnostics)
        # Selection remains greedy; only the encoding/role-slot order changes.
        # The recent anchor is already the next bank entry, at Softmax slot 8.
        encoding_order = sorted(chosen)
        indices[b] = torch.tensor(encoding_order, device=indices.device)
        scores[b] = covered.float().mean()
        if diagnostics:
            side = round(anchor.shape[-1] ** (1/3))
            def grid(mask):
                return mask.float().reshape(chunk_size, side, side, side).mean(1).cpu().tolist()
            reports.append(dict(anchor=start-1, selected=encoding_order,
                greedy_selected=chosen, history_bank_order=encoding_order+[start-1],
                candidate_count=start-1,
                reason=f'frame_greedy_1p{budget}', baseline=anchor.float().mean(-1).cpu().tolist(),
                selected_final=covered.float().mean(-1).cpu().tolist(),
                frontier_cells_per_target=frontier.sum(-1).cpu().tolist(), steps=steps,
                disconnected_fill_count=sum(s['kind']=='disconnected_fill' for s in steps),
                grids=dict(baseline=grid(anchor), final=grid(covered), frontier=grid(frontier)),
                candidates=[dict(index=j, coverage=candidates[j].float().mean(-1).cpu().tolist())
                            for j in range(start-1)]))
    result = RelatedBlockSelection(indices, scores, torch.full_like(scores, count>0, dtype=torch.bool))
    if diagnostics:
        result.diagnostics = reports
    return result


def gather_frames(video, indices):
    """Gather [B,C,T,H,W] by per-example latent indices; never duplicate/fill."""
    if video.ndim != 5 or indices.ndim != 2 or video.shape[0] != indices.shape[0]:
        raise ValueError('Expected video BCTHW and indices BS')
    if bool((indices < 0).any()) or bool((indices >= video.shape[2]).any()):
        raise ValueError('Invalid history frame index')
    return torch.stack([video[b].index_select(1, row.to(video.device))
                        for b, row in enumerate(indices)], dim=0)
