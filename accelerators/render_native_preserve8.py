"""Standalone candidate renderer tested in the 1008 audit.

Use with the same utils.render_warper.Warper implementation as the archived
source. Full-batch projection uses more temporary VRAM. Original batch-of-eight
log-depth normalizers are retained. No production code is modified by this file.
"""
import torch
from utils.render_warper import Warper as Native

class PreserveBatch8Normalization(Native):
    """Larger execution batch; retain the previous groups-of-eight depth weights."""
    def bilinear_splatting(self,frame1,mask1,depth1,flow12,flow12_mask,is_image=False,depth_weight_normalizer=None):
        b=depth1.shape[0]
        log_depth=torch.log(1+depth1.clamp(0,1000))
        scalars=[log_depth[st:st+8].max().expand(min(8,b-st)) for st in range(0,b,8)]
        normalizer=torch.cat(scalars).view(b,*([1]*(depth1.ndim-1)))
        return super().bilinear_splatting(frame1,mask1,depth1,flow12,flow12_mask,
                                         is_image=is_image,depth_weight_normalizer=normalizer)

def wrapper(data,backend,chunk):
    frame=data['rgb'].cuda().float()*2-1
    depth=data['depth'].cuda().float()
    rt=data['w2c'][0].cuda();kt=data['intrinsics'][0].cuda()
    eye=torch.eye(4,device='cuda')[None]
    frames=rt.shape[0]
    render=torch.empty((1,frames,3,480,832),device='cuda',dtype=torch.float16)
    masks=torch.empty((1,1,frames,480,832),device='cuda',dtype=torch.float32)
    for st in range(0,frames,chunk):
        n=min(chunk,frames-st)
        out=backend.forward_warp(frame.expand(n,-1,-1,-1),None,depth.expand(n,-1,-1,-1),
              eye.expand(n,-1,-1),rt[st:st+n],kt[:1].expand(n,-1,-1),kt[st:st+n])
        r,m=out[:2]
        render[0,st:st+n]=((r+1)/2).half()
        masks[0,:,st:st+n]=m.permute(1,0,2,3)*2-1
    return render,masks

def render_native_preserve8(raw):
    """B=1, 480x832; same output layout/dtype as the previous render_native."""
    return wrapper(raw, PreserveBatch8Normalization(), raw['w2c'].shape[1])
