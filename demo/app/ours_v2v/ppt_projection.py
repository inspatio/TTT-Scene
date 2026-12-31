"""PPT projection for user-controlled target poses, using only source geometry."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

H, W = 480, 832


def prepare(scene, output):
    rec = json.loads((scene / 'conversion.json').read_text())
    cache = Path(rec['reference_cache'])
    inp = cache.parents[1] / 'inputs' / cache.stem
    audit = json.loads((inp / 'input_audit.json').read_text())
    seq = np.asarray(audit['source_frame_map'])
    output.mkdir(parents=True, exist_ok=True)
    with np.load(rec['npz'], allow_pickle=False) as data:
        ids = data['ids'][seq]
        rgbs, depths = data['rgbs'], data['depths']
        ks, es = data['intrinsics'], data['source_w2c']
        rows, order = np.unique(ids, return_inverse=True)
        xyz = np.lib.format.open_memmap(output / 'points.npy', mode='w+', dtype=np.float32,
                                       shape=(len(rows), H*W, 3))
        y, x = np.mgrid[:H, :W]
        grid = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3).astype(np.float32)
        for i, sid in enumerate(rows):
            p = (grid @ np.linalg.inv(ks[sid]).T) * depths[sid].reshape(-1, 1)
            c = np.linalg.inv(es[sid])
            xyz[i] = p @ c[:3, :3].T + c[:3, 3]
        xyz.flush()
        np.save(output / 'rgb.npy', rgbs[rows])
        np.save(output / 'k.npy', np.load(inp / 'intrinsics.npy')[0])
    tmp = output / 'order.pending'
    tmp.write_text(json.dumps(order.tolist()))
    tmp.replace(output / 'order.json')


class Projection:
    def __init__(self, directory, device):
        self.order = json.loads((directory / 'order.json').read_text())
        self.points = np.load(directory / 'points.npy', mmap_mode='r')
        self.rgb = np.load(directory / 'rgb.npy', mmap_mode='r')
        self.k = torch.from_numpy(np.load(directory / 'k.npy')).to(device=device,dtype=torch.float32)
        self.device = device
        self.kernel = torch.tensor([[1,2,1],[2,4,2],[1,2,1]], device=device,
                                   dtype=torch.float32)[None,None].repeat(4,1,1,1) / 16
        self.last = None
        self.resident = None
        if os.environ.get('LIVE_RESIDENT_GEOMETRY') == '1':
            points=torch.from_numpy(np.array(self.points)).to(device)
            rgb=torch.from_numpy(np.array(self.rgb)).to(device)
            cols=rgb.reshape(len(rgb),-1,3).float()/127.5-1
            self.resident=(points,rgb,cols)
            print('RESIDENT_GEOMETRY',directory.name,sum(v.numel()*v.element_size() for v in self.resident),flush=True)

    def frame(self, source, e, k=None, initial=False):
        row = self.order[source]
        if self.last is None or self.last[0] != row:
            if self.resident is None:
                points = torch.from_numpy(self.points[row].copy()).to(self.device)
                rgb = torch.from_numpy(self.rgb[row].copy()).to(self.device)
                cols = rgb.reshape(-1, 3).float() / 127.5 - 1
            else:
                points,rgb,cols=(x[row] for x in self.resident)
            self.last = (row, points, rgb, cols)
        _, pts, original, cols = self.last
        if initial:
            return original, torch.full_like(original[..., 0], 255)
        k = self.k if k is None else k
        if os.environ.get('LIVE_FAST_PROJECTION') == '1':
            return self.graph_frame(pts, cols, e, k)
        xyz = pts @ e[:3,:3].T + e[:3,3]
        z = xyz[:,2]
        uv = (xyz @ k.T)[:,:2] / z[:,None].clamp_min(1e-6)
        valid = (z>1e-5) & torch.isfinite(uv).all(1) & (uv[:,0]>-1) & (uv[:,0]<W) & (uv[:,1]>-1) & (uv[:,1]<H)
        uv, z, color = uv[valid], z[valid], cols[valid]
        flat = torch.zeros((H*W,4), device=pts.device, dtype=torch.float32)
        if z.numel():
            logz = torch.log1p(z.clamp(0,1000))
            dw = torch.exp(-50*logz/logz.max().clamp_min(1e-5))
            base = torch.floor(uv).long()
            frac = uv-base
            for dx, dy in ((0,0),(0,1),(1,0),(1,1)):
                x, y = base[:,0]+dx, base[:,1]+dy
                good = (x>=0)&(x<W)&(y>=0)&(y<H)
                w = dw * (frac[:,0] if dx else 1-frac[:,0]) * (frac[:,1] if dy else 1-frac[:,1])
                flat.index_add_(0, y[good]*W+x[good], torch.cat([color*w[:,None],w[:,None]],1)[good])
        flat = F.conv2d(flat.reshape(H,W,4).permute(2,0,1)[None], self.kernel, padding=1, groups=4)[0].permute(1,2,0)
        known = flat[...,3] > 0
        rgb = torch.where(known[...,None], flat[...,:3]/flat[...,3:].clamp_min(1e-30), -1.)
        return ((rgb.clamp(-1,1)+1)*127.5).round().byte(), known.byte()*255


    def graph_frame(self, pts, cols, e, k):
        if not hasattr(self, '_graph'):
            self._graph_inputs = [torch.empty_like(x) for x in (pts, cols, e, k)]
            for dst, src in zip(self._graph_inputs, (pts, cols, e, k)):
                dst.copy_(src)
            stream = torch.cuda.Stream(device=pts.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._static_project(*self._graph_inputs)
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._graph_output = self._static_project(*self._graph_inputs)
            print('FAST_PROJECTION_GRAPH_READY', flush=True)
        for dst, src in zip(self._graph_inputs, (pts, cols, e, k)):
            dst.copy_(src)
        self._graph.replay()
        # The next frame reuses graph buffers; each caller retains its own image.
        return tuple(x.clone() for x in self._graph_output)

    def _static_project(self, pts, cols, e, k):
        xyz = pts @ e[:3,:3].T + e[:3,3]
        z = xyz[:,2]
        uv = (xyz @ k.T)[:,:2] / z[:,None].clamp_min(1e-6)
        valid = ((z>1e-5) & torch.isfinite(uv).all(1) &
                 (uv[:,0]>-1) & (uv[:,0]<W) & (uv[:,1]>-1) & (uv[:,1]<H))
        uv = torch.where(valid[:,None], uv, 0.)
        logz = torch.log1p(z.clamp(0,1000))
        normalizer = torch.where(valid, logz, 0.).max().clamp_min(1e-5)
        dw = torch.where(valid, torch.exp(-50*logz/normalizer), 0.)
        base = torch.floor(uv).long()
        frac = uv-base
        flat = torch.zeros((H*W+pts.shape[0],4), device=pts.device, dtype=torch.float32)
        for dx, dy in ((0,0),(0,1),(1,0),(1,1)):
            x, y = base[:,0]+dx, base[:,1]+dy
            good = valid & (x>=0)&(x<W)&(y>=0)&(y<H)
            weight = dw*(frac[:,0] if dx else 1-frac[:,0])*(frac[:,1] if dy else 1-frac[:,1])
            weight = torch.where(good,weight,0.)
            index = (y.clamp(0,H-1)*W+x.clamp(0,W-1))
            # Invalid zero-weight contributions get distinct scratch slots.
            # This avoids a large repeated-index group without affecting pixels.
            index = torch.where(good, index, H*W+torch.arange(pts.shape[0],device=pts.device))
            deterministic = torch.are_deterministic_algorithms_enabled()
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                flat.index_add_(0,index,torch.cat([cols*weight[:,None],weight[:,None]],1))
            finally:
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        flat = F.conv2d(flat[:H*W].reshape(H,W,4).permute(2,0,1)[None], self.kernel,
                        padding=1,groups=4)[0].permute(1,2,0)
        known = flat[...,3]>0
        rgb = torch.where(known[...,None],flat[...,:3]/flat[...,3:].clamp_min(1e-30),-1.)
        return ((rgb.clamp(-1,1)+1)*127.5).round().byte(),known.byte()*255


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1])
    for name in sys.argv[2:]:
        out = root / 'ppt_geometry' / name
        if not (out / 'order.json').is_file():
            prepare(root / 'ppt_scenes_pingpong_1209' / name, out)
        print(name, 'ready', flush=True)
