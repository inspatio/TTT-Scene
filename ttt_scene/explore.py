"""Generate three routes from a single reference and a shared scene memory."""
import argparse
import json
from pathlib import Path

from .bootstrap import ROOT, setup
setup()


def main():
    import numpy as np
    import torch
    from .geometry import read_rgb, trajectory
    from .video import prepare
    from .engine import Engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', required=True, choices=['live324_wide', 'orbit15301', 'workshop_left', 'garage_right'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--save-latents', action='store_true', help='Keep generated latents for comparison')
    args = parser.parse_args()
    routes = ROOT / 'examples/routes' / args.example
    meta = json.loads((routes / 'scene.json').read_text())
    scene = ROOT / 'examples' / meta['source']
    source = scene / ('ref.png' if (scene / 'ref.png').exists() else 'ref.mp4')
    caption = (scene / 'caption.txt').read_text().strip()
    out = args.output or ROOT / 'outputs/shared' / args.example
    torch.set_num_threads(4)
    reconstruction = read_rgb(source), None
    inputs = {}
    for role in 'ABC':
        path = routes / f'{role}.npz'
        ids = trajectory(path, len(reconstruction[0]))[2]
        if role == 'A':
            clock = ids
        elif not np.array_equal(clock, ids):
            raise ValueError('Shared routes must use the same reference timeline')
        warp = routes / f'{role}.mkv'
        inputs[role] = prepare(source, caption, path, reconstruction=reconstruction, shared=inputs.get('A'), warp=warp)
    del reconstruction
    torch.cuda.empty_cache()
    engine = Engine('14B', decoder='wan', noise_source='cuda')
    try:
        for role in 'ABC':
            print('Route', role, flush=True)
            engine.run(inputs[role], out / role, seed=meta['seeds'][role], video_only=not args.save_latents,
                       scene_save=out / 'memory_A' if role == 'A' else None,
                       scene_load=out / 'memory_A' if role != 'A' else None,
                       prefer_exact_revisit=meta['prefer_exact_revisit'],
                       initial_budget=meta['initial_budget'], native_donor=meta.get('native_donor', False))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
