"""Inference temporal convolution preserving each BF16 convolution boundary."""
import torch
import triton
import triton.language as tl

@triton.jit
def _short(K,P,W,O,S:tl.constexpr,T:tl.constexpr,C:tl.constexpr,B:tl.constexpr,
           K0:tl.constexpr,K1:tl.constexpr,K2:tl.constexpr,
           P0:tl.constexpr,P1:tl.constexpr,P2:tl.constexpr,PL:tl.constexpr,
           HAS_PREFIX:tl.constexpr,BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    mask=x<B*T*S*C
    c=x%C;sp=(x//C)%S;t=(x//(C*S))%T;b=x//(C*S*T)
    f=tl.full((BLOCK,),0,tl.float32);r=tl.full((BLOCK,),0,tl.float32)
    for i in tl.static_range(4):
        w=tl.load(W+c*4+i,mask=mask,other=0).to(tl.float32)
        ft=t+i-3;rt=t+3-i
        fk=tl.load(K+b*K0+(ft*S+sp)*K1+c*K2,mask=mask&(ft>=0),other=0).to(tl.float32)
        if HAS_PREFIX:
            pk=tl.load(P+b*P0+(PL-S+sp)*P1+c*P2,mask=mask&(ft==-1),other=0).to(tl.float32)
            fk=tl.where(ft==-1,pk,fk)
        rk=tl.load(K+b*K0+(rt*S+sp)*K1+c*K2,mask=mask&(rt<T),other=0).to(tl.float32)
        f=tl.fma(fk,w,f);r=tl.fma(rk,w,r)
    w3=tl.load(W+c*4+3,mask=mask,other=0).to(tl.float32)
    cur=tl.load(K+b*K0+(t*S+sp)*K1+c*K2,mask=mask,other=0).to(tl.float32)
    f=f.to(tl.bfloat16).to(tl.float32);r=r.to(tl.bfloat16).to(tl.float32)
    result=(f+r)-cur*w3
    tl.store(O+x,result,mask=mask)

def short_conv(current,prefix,weight,spatial):
    assert current.dtype==weight.dtype==torch.bfloat16
    b,length,c=current.shape;assert length%spatial==0
    out=torch.empty_like(current,memory_format=torch.contiguous_format)
    has=prefix is not None
    p=current if prefix is None else prefix
    _short[(triton.cdiv(current.numel(),256),)](current,p,weight,out,spatial,length//spatial,c,b,*current.stride(),*p.stride(),p.shape[1],has,256,num_warps=4,enable_fp_fusion=False)
    return out
