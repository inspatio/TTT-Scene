"""Release unused CPU allocator caches without moving or changing live tensors."""
import ctypes
import gc

import psutil
import torch


def host_memory_snapshot():
    pinned = torch.cuda.memory.host_memory_stats()
    return dict(rss_gib=psutil.Process().memory_info().rss/2**30,
                pinned_active_gib=pinned.get('active_bytes.current', 0)/2**30,
                pinned_allocated_gib=pinned.get('allocated_bytes.current', 0)/2**30)


def release_unused_host_memory():
    # Wait for offload transfers before freeing unused pinned allocator blocks.
    # Live parameters, gradients, Adam states and caches remain allocated.
    torch.cuda.synchronize()
    gc.collect()
    empty_host_cache = getattr(torch._C, '_host_emptyCache', None)
    if empty_host_cache is not None:
        empty_host_cache()
    libc = ctypes.CDLL(None)
    trim = getattr(libc, 'malloc_trim', None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
