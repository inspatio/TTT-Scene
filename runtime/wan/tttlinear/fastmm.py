"""Inference-only FP32 batched GEMM using three BF16 products with high/low FP32 decomposition.

FP32 inputs, accumulation, outputs, biases, normalization and fast weights are
preserved. This changes floating-point reduction and must pass numerical tests.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _bmm(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,H:tl.constexpr,
         A0:tl.constexpr,A1:tl.constexpr,A2:tl.constexpr,A3:tl.constexpr,
         B0:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B3:tl.constexpr,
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
    tl.store(C+split*tl.num_programs(1)*M*N+bh*M*N+m[:,None]*N+n[None,:],acc,mask=(m[:,None]<M)&(n[None,:]<N))


def fp32_bmm(a:torch.Tensor,b:torch.Tensor,a_bf16_exact:bool=False)->torch.Tensor:
    assert a.ndim==b.ndim==4 and a.shape[:2]==b.shape[:2]
    assert a.dtype==b.dtype==torch.float32 and a.shape[-1]==b.shape[-2]
    batch,h,m,k=a.shape;n=b.shape[-1]
    split = (8 if batch == 1 else 4 if batch == 2 else 1) if k >= 1024 else 1
    if split > 1:
        bm,bn,bk = 128,64,32
    else:
        bm,bn,bk = ((64,64,64) if k>=512 else
                    (128,64,32) if a_bf16_exact else
                    (64,128,32) if b.stride(-1)!=1 else (64,64,32))
    c=torch.empty((split,batch,h,m,n),device=a.device,dtype=torch.float32)
    _bmm[(triton.cdiv(m,bm)*triton.cdiv(n,bn),batch*h,split)](a,b,c,m,n,k,h,*a.stride(),*b.stride(),bm,bn,bk,a_bf16_exact,split,num_warps=4,num_stages=3)
    return c.sum(dim=0) if split>1 else c[0]
