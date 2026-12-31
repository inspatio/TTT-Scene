"""Build the interactive scenes from the same RGB inputs as offline generation."""
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .bootstrap import ROOT, setup
setup()

SOURCE = ROOT / 'examples/live'


def build(name, out):
    import numpy as np
    import torch
    from PIL import Image
    from .geometry import align_reference, backproject, read_rgb, reconstruct
    from .taehv import TAEHV
    from pipeline_utils import causal_chunks
    from utils.wan_wrapper import WanTextEncoder

    scene = SOURCE / 'scenes' / name
    media = ROOT / 'examples' / name
    info = json.loads((scene / 'scene.json').read_text())
    with np.load(scene / 'timing.npz') as timing:
        clock = timing['source_ids']
        K = timing['intrinsics'].reshape(3, 3)
    if info.get('use_source_depth'):
        rgb = align_reference(read_rgb(media / 'ref.mp4'))
        with np.load(scene / 'depth.npz', allow_pickle=False) as src:
            # Restore repeated rows and columns from the original nearest-neighbor resize.
            depth = src['depth'][:, src['rows']][:, :, src['cols']]
            ks, poses = src['intrinsics'], src['poses']
        if depth.shape != rgb.shape[:3] or len(ks) != len(rgb) or len(poses) != len(rgb):
            raise ValueError(f'Source geometry does not match reference: {name}')
    else:
        rgb, (depth, ks, poses) = reconstruct(media / 'ref.mp4')
    if len(clock) != info['frames'] or clock.min() < 0 or clock.max() >= len(rgb):
        raise ValueError(f'Invalid source clock: {name}')
    geo = out / 'geometry'
    geo.mkdir()
    y, x = np.mgrid[:480, :832]
    grid = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3).astype(np.float32)
    points = np.lib.format.open_memmap(geo / 'points.npy', mode='w+', dtype=np.float32,
                                       shape=(len(rgb), len(grid), 3))
    for i in range(len(rgb)):
        points[i] = backproject(grid, depth[i], ks[i], poses[i])
    points.flush()
    np.save(geo / 'rgb.npy', rgb)
    np.save(geo / 'k.npy', K)
    (geo / 'order.json').write_text(json.dumps(list(range(len(rgb)))))
    (out / 'source_clock.json').write_text(json.dumps(clock.tolist()))
    np.savetxt(out / 'intrinsic.txt', K)
    anchor = poses[clock[0]] if info.get('use_source_depth') else np.eye(4)
    np.savetxt(out / 'extrinsic.txt', anchor[:3])
    Image.fromarray(rgb[clock[0]]).save(out / 'thumb.jpg')
    for filename in ('scene_config.yaml', 'scene.json'):
        shutil.copyfile(scene / filename, out / filename)
    with torch.no_grad():
        text = WanTextEncoder().eval().to('cuda', torch.bfloat16)
        prompt = text([(media / 'caption.txt').read_text().strip()])['prompt_embeds'].cpu()
        del text
        torch.cuda.empty_cache()
        sequence = torch.from_numpy(rgb[clock])
        if info.get('reference_encoder', 'tae') == 'wan':
            from utils.wan_wrapper import WanVAEWrapper
            with torch.autocast('cuda', dtype=torch.bfloat16):
                vae = WanVAEWrapper().eval().to('cuda', torch.bfloat16)
                video = sequence.permute(3, 0, 1, 2)[None].to('cuda', torch.bfloat16) / 127.5 - 1
                latent = vae.encode_to_latent(video).bfloat16().cpu()
        else:
            tae = TAEHV(checkpoint_path=str(ROOT / 'checkpoints/taehv/taew2_1.pth')).cuda().half().eval()
            video = sequence.permute(0, 3, 1, 2)[None].to('cuda', torch.float16).div_(255)
            latent = causal_chunks(tae, video, True, 16).to(torch.bfloat16).cpu()
        if latent.shape[1] * 4 - 3 != len(clock) or latent.shape[1] % 3:
            raise ValueError(f'Unexpected reference length: {latent.shape}')
        chunks = list(latent.split(3, dim=1))
        torch.save(dict(video_latents=chunks, num_segments=len(chunks),
                        text_embeddings={'prompt_embeds': prompt}), out / 'preprocessed.pt')


def prepare():
    import fcntl
    import torch
    torch.set_num_threads(4)
    route = SOURCE / 'recorded_route.json'
    names = list(json.loads(route.read_text()))
    key = hashlib.sha256(route.read_bytes())
    for name in names:
        scene = SOURCE / 'scenes' / name
        if json.loads((scene / 'scene.json').read_text()).get('use_source_depth'):
            key.update((scene / 'depth.npz').read_bytes())
        for path in (ROOT / 'examples' / name / 'ref.mp4', ROOT / 'examples' / name / 'caption.txt',
                     *(SOURCE / 'scenes' / name / f for f in ('timing.npz', 'scene.json', 'scene_config.yaml'))):
            key.update(path.read_bytes())
    for path in (Path(__file__), ROOT / 'ttt_scene/geometry.py'):
        key.update(path.read_bytes())
    cache = ROOT / 'outputs/live/cache' / key.hexdigest()[:16]
    scenes = cache / 'scenes'
    scenes.mkdir(parents=True, exist_ok=True)
    with (cache / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shutil.copyfile(route, cache / route.name)
        for name in names:
            if (scenes / name / 'preprocessed.pt').is_file():
                continue
            print('Building live scene:', name, flush=True)
            with TemporaryDirectory(dir=cache) as work:
                build(name, Path(work))
                Path(work).rename(scenes / name)
            torch.cuda.empty_cache()
    return scenes


if __name__ == '__main__':
    print(prepare())
