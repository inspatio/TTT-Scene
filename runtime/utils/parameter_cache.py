"""Invalidate gathered parameter copies at explicit diagnostic mutation boundaries.
Uses the installed PyTorch FSDP implementation, verified by the 8-rank toy check.
Does not modify production training configuration or precision.
"""
import json,time
from pathlib import Path
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._runtime_utils import _reshard

def invalidate(module,tag,output=None):
 torch.cuda.synchronize();rows=[]
 for name,m in module.named_modules():
  if not isinstance(m,FSDP) or m._handle is None:continue
  h=m._handle;f=h.flat_param
  if not hasattr(f,'_full_param_padded'):
   rows.append(dict(name=name,initialized=False));continue
  before=f._full_param_padded.untyped_storage().nbytes()
  _reshard(m,h,True)
  after=f._full_param_padded.untyped_storage().nbytes()
  assert after==0 and h.needs_unshard(),(name,after)
  rows.append(dict(name=name,initialized=True,is_root=m._is_root,before_bytes=before,after_bytes=after,needs_unshard=h.needs_unshard()))
 if output:
  p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('a') as fh:fh.write(json.dumps(dict(tag=tag,time=time.time(),handles=rows))+'\n');fh.flush()
 return rows
