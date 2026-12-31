"""Inference-only FP32 batched GEMM using three BF16 products with high/low FP32 decomposition.

FP32 inputs, accumulation, outputs, biases, normalization and fast weights are
preserved. This changes floating-point reduction and must pass numerical tests.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _fused(A,B,C,X,D,NW,NB,EPS:tl.constexpr,MODE:tl.constexpr,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,H:tl.constexpr,
         A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
         B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,
         D0:tl.constexpr,D1:tl.constexpr,D2:tl.constexpr,D3:tl.constexpr,
         BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,A_BF16_EXACT:tl.constexpr=False, SPLIT:tl.constexpr=1):
    p=tl.program_id(0);bh=tl.program_id(1)
    m=p//tl.cdiv(N,BN)*BM+tl.arange(0,BM)
    n=p%tl.cdiv(N,BN)*BN+tl.arange(0,BN)
    split=tl.program_id(2)
    chunk=tl.cdiv(K,BK*SPLIT)*BK
    k=split*chunk+tl.arange(0,BK)
    ap=A+(bh//H)*A0+(bh%H)*A1+m[:,None]*A2+k[None,:]*A3
    bp=B+(bh//H)*B0+(bh%H)*B1+k[:,None]*B2+n[None,:]*B3
    acc=tl.full((BM,BN),0,tl.float32)
    for i in range(tl.cdiv(K,BK*SPLIT)):
        av=tl.load(ap,mask=(m[:,None]<M)&(k[None,:]+i*BK<K),other=0)
        bv=tl.load(bp,mask=(k[:,None]+i*BK<K)&(n[None,:]<N),other=0)
        ah=av.to(tl.bfloat16);bhh=bv.to(tl.bfloat16)
        bl=(bv-bhh.to(tl.float32)).to(tl.bfloat16)
        acc=tl.dot(ah,bl,acc)
        if not A_BF16_EXACT:
            al=(av-ah.to(tl.float32)).to(tl.bfloat16)
            acc=tl.dot(al,bhh,acc)
        acc=tl.dot(ah,bhh,acc)
        ap+=BK*A3;bp+=BK*B2
    dv=tl.load(D+(bh//H)*D0+(bh%H)*D1+tl.where(MODE==3,m[:,None]*D2,0)+n[None,:]*D3,mask=(m[:,None]<M)&(n[None,:]<N),other=0)
    if MODE==1 or MODE==2:
        z=acc+dv
        if MODE==2:
            tl.store(X+bh*M*N+m[:,None]*N+n[None,:],z,mask=(m[:,None]<M)&(n[None,:]<N))
        t=tl.extra.cuda.libdevice.tanh(0.7978845608028654*(z+0.044715*z*z*z))
        acc=0.5*z*(1.0+t)
    elif MODE==3:
        z=dv
        t=tl.extra.cuda.libdevice.tanh(0.7978845608028654*(z+0.044715*z*z*z))
        grad=0.5*(1.0+t)+0.5*z*(1.0-t*t)*0.7978845608028654*(1.0+3.0*0.044715*z*z)
        acc=acc*grad
    elif MODE==4:
        z=acc+dv
        mean=tl.sum(z,1)/N
        centered=z-mean[:,None]
        var=tl.sum(centered*centered,1)/N
        nw=tl.load(NW+(bh%H)*N+n,mask=n<N,other=0)
        nb=tl.load(NB+(bh%H)*N+n,mask=n<N,other=0)
        acc=nw[None,:]*(centered*tl.rsqrt(var[:,None]+EPS))+nb[None,:]
    tl.store(C+split*tl.num_programs(1)*M*N+bh*M*N+m[:,None]*N+n[None,:],acc,mask=(m[:,None]<M)&(n[None,:]<N))


def fused_bmm(a,b,d,mode,a_bf16_exact=False,nw=None,nb=None,eps=1e-8):
    assert a.ndim==b.ndim==d.ndim==4 and a.shape[:2]==b.shape[:2]
    assert a.dtype==b.dtype==d.dtype==torch.float32
    batch,h,m,k=a.shape;n=b.shape[-1]
    assert k<1024
    if mode==4:
        assert n==128
        bm,bn,bk,nwarps=(128,128,32,8) if batch==3 else (64,128,32,4)
    elif mode==3:bm,bn,bk,nwarps=32,128,32,4
    else:bm,bn,bk,nwarps=64,64,32,4
    out=torch.empty((batch,h,m,n),device=a.device,dtype=torch.float32)
    pre=torch.empty_like(out) if mode==2 else out
    nw=d if nw is None else nw
    nb=d if nb is None else nb
    _fused[(triton.cdiv(m,bm)*triton.cdiv(n,bn),batch*h,1)](a,b,out,pre,d,nw,nb,eps,mode,m,n,k,h,*a.stride(),*b.stride(),*d.stride(),bm,bn,bk,a_bf16_exact,1,num_warps=nwarps,num_stages=3)
    return (pre,out) if mode==2 else out
