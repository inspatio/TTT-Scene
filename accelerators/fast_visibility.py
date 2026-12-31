"""Batch camera visibility; retain original FP32 arithmetic and selection policy."""
import torch

def block_visibility_batched(world_points, history_w2c, history_k, height, width, near, far):
    points=torch.stack(world_points)
    camera=torch.matmul(points.unsqueeze(0),history_w2c[:,None].transpose(-1,-2))
    projected=torch.matmul(camera[...,:3],history_k[:,None].transpose(-1,-2))
    denom=projected[...,2].clamp_min(1e-8)
    u=projected[...,0]/denom;v=projected[...,1]/denom
    return ((camera[...,2]>=near)&(camera[...,2]<=far)&(u>=0)&(u<width)&(v>=0)&(v<height))

def install():
    import utils.related_frame_selector as frame
    frame.block_visibility=block_visibility_batched
