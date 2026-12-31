"""Missing-render augmentation before the video VAE; masks use [-1,1]."""
import math
import torch


def apply_render_dropout(render, mask, config=None):
    """Return copies of [B,C,T,H,W] render and [B,T,1,H,W] signed mask.

    Mutually exclusive modes per sample; probabilities are unconditional.
    Black RGB and invalid signed mask are both -1. Source/RT/targets are
    untouched. The caller encodes the resulting video through the usual VAE.
    """
    config = config or {}
    if not config.get("enabled", False):
        return render, mask, ["none"] * render.shape[0]
    probs = [float(config.get(key, default)) for key, default in (
        ("full_prob", 0.10), ("temporal_prob", 0.25), ("spatial_prob", 0.15))]
    if any(p < 0 for p in probs) or sum(probs) > 1:
        raise ValueError("Render dropout probabilities must be nonnegative and sum <= 1")
    if render.ndim != 5 or mask.shape != (render.shape[0], render.shape[2], 1,
                                         render.shape[3], render.shape[4]):
        raise ValueError("Expected render BCTHW and signed mask BT1HW")
    out, out_mask = render.clone(), mask.clone()
    modes = []
    def span(size, fractions):
        lo, hi = map(float, fractions)
        if not 0 < lo <= hi <= 1:
            raise ValueError("Dropout fraction range must be within (0,1]")
        length = max(1, min(size, round(size * (lo + (hi - lo) * torch.rand(()).item()))))
        start = int(torch.randint(size - length + 1, ()).item())
        return slice(start, start + length)
    for b in range(render.shape[0]):
        draw = torch.rand(()).item()
        if draw < probs[0]:
            out[b] = -1
            out_mask[b] = -1
            modes.append("full")
        elif draw < probs[0] + probs[1]:
            temporal = span(render.shape[2], config.get("temporal_fraction", (0.25, 0.75)))
            out[b, :, temporal] = -1
            out_mask[b, temporal] = -1
            modes.append("temporal")
        elif draw < sum(probs):
            # Persistent rectangular hole, independently placed per sample.
            area = config.get("spatial_area_fraction", (0.25, 0.75))
            side = tuple(math.sqrt(float(x)) for x in area)
            ys, xs = span(render.shape[3], side), span(render.shape[4], side)
            out[b, :, :, ys, xs] = -1
            out_mask[b, :, :, ys, xs] = -1
            modes.append("spatial")
        else:
            modes.append("none")
    return out, out_mask, modes
