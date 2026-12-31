"""Parallel target rendering, preserving original batch-eight depth normalizers."""
import math
import torch
import torch.distributed as dist
from render_native_preserve8 import PreserveBatch8Normalization

def render_distributed(raw):
    rank=dist.get_rank();world=dist.get_world_size()
    frames=raw['w2c'].shape[1];chunk=math.ceil(frames/(8*world))*8
    start=rank*chunk;stop=min(start+chunk,frames);n=max(0,stop-start)
    rgb=torch.empty((chunk,3,480,832),device='cuda',dtype=torch.float16)
    masks=torch.empty((chunk,1,480,832),device='cuda',dtype=torch.float32)
    if n:
        frame=raw['rgb'].cuda().float()*2-1;depth=raw['depth'].cuda().float()
        rt=raw['w2c'][0,start:stop].cuda();kt=raw['intrinsics'][0,start:stop].cuda()
        source_k=raw['intrinsics'][0,:1].cuda();eye=torch.eye(4,device='cuda')[None]
        out=PreserveBatch8Normalization().forward_warp(frame.expand(n,-1,-1,-1),None,
             depth.expand(n,-1,-1,-1),eye.expand(n,-1,-1),rt,source_k.expand(n,-1,-1),kt)
        rgb[:n]=((out[0]+1)/2).half();masks[:n]=out[1]*2-1
    gathered_rgb=[torch.empty_like(rgb) for _ in range(world)] if rank==0 else None
    gathered_masks=[torch.empty_like(masks) for _ in range(world)] if rank==0 else None
    dist.gather(rgb,gathered_rgb,dst=0);dist.gather(masks,gathered_masks,dst=0)
    if rank==0:
        return torch.cat(gathered_rgb)[:frames][None],torch.cat(gathered_masks)[:frames].permute(1,0,2,3)[None]
    return None,None
