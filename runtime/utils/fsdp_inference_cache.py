"""Temporarily cache BF16 FSDP weights on GPU for no-grad inference.

CPU master shards, gradient placement and numerical operations are preserved.
Cache GPU shards to avoid repeated CPU transfers; retain full BF16 buffers up
to the budget to avoid repeated all-gathers. Restore native FSDP methods and
release retained buffers before trainable replay. Uses private FSDP interfaces;
revalidate against the installed PyTorch version after environment upgrades.
"""
from contextlib import contextmanager
import math
from types import MethodType
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._runtime_utils import _lazy_init
from torch.distributed.utils import _alloc_storage


@contextmanager
def inference_shard_cache(module, enabled=False, retain_full_parameters=True, full_budget_gib=16):
    if not enabled:
        yield
        return
    if not math.isfinite(full_budget_gib) or full_budget_gib < 0:
        raise ValueError('Inference full-parameter cache budget must be finite and nonnegative')
    if torch.is_grad_enabled():
        raise RuntimeError('GPU shard cache is restricted to no-grad inference')
    if not isinstance(module, FSDP):
        raise RuntimeError('GPU shard cache requires FSDP')
    _lazy_init(module, module)
    originals = []
    retained_bytes = 0
    reshard_originals = []
    try:
        for unit in FSDP.fsdp_modules(module):
            handle = getattr(unit, '_handle', None)
            if handle is None or not handle._offload_params:
                continue
            if not handle._uses_param_mixed_precision:
                raise RuntimeError('GPU inference shard cache requires mixed precision')
            flat = handle.flat_param
            # Match native conversion: move FP32 master shard to CUDA, then
            # cast on CUDA to the existing mixed-precision shard dtype.
            cached = flat._local_shard.to(handle.device).to(flat._mp_shard.dtype)
            original = handle._use_low_precision_shard

            def use_cached(self, cached=cached):
                if torch.is_grad_enabled():
                    raise RuntimeError('GPU shard cache cannot be used for backward/replay')
                param = self.flat_param
                _alloc_storage(param._mp_shard, param._local_shard.size())
                param._mp_shard.copy_(cached)
                param.data = param._mp_shard

            handle._use_low_precision_shard = MethodType(use_cached, handle)
            originals.append((handle, original))
            full = flat._full_param_padded
            size = full.numel() * full.element_size()
            if retain_full_parameters and retained_bytes + size <= full_budget_gib * 2**30:
                original_reshard = handle.reshard

                def retain(self, free_unsharded_flat_param, original_reshard=original_reshard):
                    if torch.is_grad_enabled():
                        raise RuntimeError('Full parameter retention is restricted to no-grad inference')
                    # Keep the immutable BF16 all-gather result across rollout
                    # forwards, but still restore normal CPU sharded views.
                    return original_reshard(False)

                handle.reshard = MethodType(retain, handle)
                reshard_originals.append((handle, original_reshard))
                retained_bytes += size
        torch.cuda.synchronize()
        yield
    finally:
        torch.cuda.synchronize()
        for handle, original_reshard in reshard_originals:
            handle.reshard = original_reshard
            original_reshard(True)
            handle.post_reshard()
        for handle, original in originals:
            handle._use_low_precision_shard = original
