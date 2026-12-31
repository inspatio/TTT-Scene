"""Edit retrieved history, then continue from the original scene state."""
import argparse
import json
from pathlib import Path
from .bootstrap import ROOT, setup
setup()


def apply_patches(scene, history, destination):
    import re
    from zipfile import ZipFile
    import numpy as np
    from PIL import Image
    from .edit import import_edit

    original = np.load(history / 'original_rgb.npy')
    edited = original.copy()
    masks = np.zeros(original.shape[:-1], dtype=bool)
    archive = scene / 'patches.zip'
    with ZipFile(archive) as patches:
        seen = set()
        for item in patches.infolist():
            match = re.fullmatch(r'F([0-9]{4})\.png', item.filename)
            if not match or int(match[1]) >= len(original) or item.filename in seen:
                raise ValueError(f'Invalid history frame: {item.filename}')
            seen.add(item.filename)
            i = int(match[1])
            with patches.open(item) as stream, Image.open(stream) as image:
                if image.size != (original.shape[2], original.shape[1]) or image.mode != 'RGBA':
                    raise ValueError(f'Expected a full-frame RGBA patch: {item.filename}')
                patch = np.asarray(image)
            masks[i] = patch[..., 3] != 0
            edited[i, masks[i]] = patch[..., :3][masks[i]]
    if not masks.any():
        raise ValueError(f'No edit regions found in {scene}')
    import_edit(history, destination, edited=edited, masks=masks)


def main():
    import torch
    from .edit import export, import_edit
    from .engine import Engine
    from .video import prepare
    root = ROOT / 'examples/edits'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', required=True, choices=sorted(p.parent.name for p in root.glob('*/scene.json')))
    parser.add_argument('--stage', choices=['demo', 'export', 'resume'], default='demo')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--save-latents', action='store_true', help='Keep generated latents for comparison')
    args = parser.parse_args()
    scene = root / args.example
    config = json.loads((scene / 'scene.json').read_text())
    out = args.output or ROOT / 'outputs/edit' / args.example
    from tempfile import TemporaryDirectory
    scratch = TemporaryDirectory() if args.stage == 'demo' else None
    state = {} if scratch else out / 'snapshot'
    history = Path(scratch.name) if scratch else out / 'history'
    delta = history / 'edit.pt'
    plan = scene / 'retrieval.json'
    options = dict(seed=config['seed'], stop_block=config.get('stop_block'), video_only=not args.save_latents)
    if args.stage == 'resume':
        if (out / 'example.txt').read_text().strip() != args.example:
            parser.error('The exported history belongs to another example')
        data = torch.load(out / 'input.pt', map_location='cpu', weights_only=True)
    else:
        if (history / 'edited').exists():
            parser.error('Edited frames already exist. Use --stage resume or choose a new --output.')
        source = scene / ('ref.png' if (scene / 'ref.png').exists() else 'ref.mp4')
        warp = scene / 'warp.mkv' if config.get('has_warp') else None
        if 'warp_segments' in config:
            warp = [(scene / f'warp-{i:02d}.mkv', n) for i, n in enumerate(config['warp_segments'])]
        data = prepare(source, (scene / 'caption.txt').read_text().strip(), scene / 'trajectory.npz', warp=warp)
    torch.cuda.empty_cache()
    engine = Engine('14B', decoder='wan', noise_source='cuda')
    try:
        if args.stage != 'resume':
            engine.run(data, out / 'control', snapshot=state, snapshot_block=config['snapshot_block'], **options)
            export(state, history, 'wan', write_frames=args.stage == 'export')
            if args.stage == 'export':
                torch.save(data, out / 'input.pt')
                (out / 'example.txt').write_text(args.example)
                print('Edit PNG files in:', history / 'edited')
                return
            apply_patches(scene, history, delta)
        else:
            import_edit(history, delta)
        engine.run(data, out / 'edited', resume=state, input_includes_prefix=True,
                   edit_delta=delta, retrieval_plan=plan if plan.exists() else None, **options)
        print('Compare:', out / 'control/generated.mp4', out / 'edited/generated.mp4')
    finally:
        engine.close()
        if scratch:
            scratch.cleanup()


if __name__ == '__main__':
    main()
