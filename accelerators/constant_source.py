"""Encode stationary repeated input; preserve the original final microbatch shape."""
import torch
from pipeline_utils import causal_chunks

def encode_constant_source(tae,rgb,frames):
    padded=((frames+3)//4)*4
    tail=padded%16
    short_frames=min(padded,48+tail)
    source=rgb.cuda().half()[:,None].expand(-1,short_frames,-1,-1,-1)
    encoded=causal_chunks(tae,source,True,16)
    if padded<=short_frames:return encoded
    prefix=encoded[:,:12]
    tail_latents=tail//4
    repeat_count=padded//4-prefix.shape[1]-tail_latents
    pieces=[prefix,prefix[:,-1:].expand(-1,repeat_count,-1,-1,-1)]
    if tail_latents:pieces.append(encoded[:,-tail_latents:])
    return torch.cat(pieces,1)
