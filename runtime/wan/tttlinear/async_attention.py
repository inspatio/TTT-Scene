"""Graph-compatible FA3/TTT overlap with explicit input lifetimes and join."""
import torch
import flash_attn_interface
_streams={}
def _stream(device):
    if device not in _streams:_streams[device]=torch.cuda.Stream(device=device)
    return _streams[device]

@torch.library.custom_op('linear_speed::launch_fa3',mutates_args=())
def launch_fa3(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,sm_margin:int=0)->torch.Tensor:
    aux=_stream(q.device);main=torch.cuda.current_stream(q.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        out=flash_attn_interface.flash_attn_func(q.to(torch.bfloat16),k.to(torch.bfloat16),v.to(torch.bfloat16),sm_margin=sm_margin).to(q.dtype)
    for x in (q,k,v):x.record_stream(aux)
    out.record_stream(main)
    return out
@launch_fa3.register_fake
def _(q,k,v,sm_margin=0):return torch.empty_like(q)

@torch.library.custom_op('linear_speed::join_fa3',mutates_args=())
def join_fa3(out:torch.Tensor,hist:torch.Tensor,rev:torch.Tensor,q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->torch.Tensor:
    # q/k/v are explicit live inputs here: Inductor cannot reuse their storage
    # before the auxiliary attention stream has consumed them.
    torch.cuda.current_stream(out.device).wait_stream(_stream(out.device))
    return torch.cat((out.to(hist.dtype),hist,rev),dim=-1)
@join_fa3.register_fake
def _(out,hist,rev,q,k,v):
    return torch.empty((*out.shape[:-1],out.shape[-1]+hist.shape[-1]+rev.shape[-1]),device=out.device,dtype=hist.dtype)
