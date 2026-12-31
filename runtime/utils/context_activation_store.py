"""Bounded, lossless snapshots for backward through a mutable context write.

Unlike retaining a detached GPU alias, snapshots remain valid when FSDP reuses
parameter storage or the next context operation mutates a cache. Identical saved
views share a snapshot only while their source storage is alive and unchanged.
"""
import weakref

import torch
from torch.multiprocessing.reductions import StorageWeakRef


class ContextActivationStore:
    def __init__(self, gpu_budget_gib=24, cpu_budget_gib=96, gpu_headroom_gib=40):
        self.gpu_limit = int(float(gpu_budget_gib) * 2**30)
        self.cpu_limit = int(float(cpu_budget_gib) * 2**30)
        self.headroom = int(float(gpu_headroom_gib) * 2**30)
        if min(self.gpu_limit, self.cpu_limit, self.headroom) < 0:
            raise ValueError('Activation budgets must be nonnegative')
        self.live = {'cpu': 0, 'cuda': 0}
        self.peak = dict(self.live)
        self.saved_bytes = 0
        self.reused_bytes = 0
        self.entries = {}
        self.hooks = torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def __enter__(self):
        self.hooks.__enter__()
        return self

    def __exit__(self, *args):
        return self.hooks.__exit__(*args)

    def pack(self, tensor):
        if not tensor.is_cuda or tensor.numel() == 0:
            return tensor.device, tensor.detach()
        size = tensor.numel() * tensor.element_size()
        self.saved_bytes += size
        storage = tensor.untyped_storage()
        # The weak storage handle prevents allocator address reuse from making
        # unrelated tensors look equal, without keeping offloaded CUDA data alive.
        key = (storage._cdata, tensor.storage_offset(), tuple(tensor.shape),
               tuple(tensor.stride()), tensor.dtype, tensor._version,
               tensor.is_conj(), tensor.is_neg())
        prior = self.entries.get(key)
        if prior is not None and not prior[0].expired():
            snapshot = prior[1]()
            if snapshot is not None:
                self.reused_bytes += size
                return tensor.device, snapshot
        free, _ = torch.cuda.mem_get_info(tensor.device)
        reclaimable = torch.cuda.memory_reserved(tensor.device) - torch.cuda.memory_allocated(tensor.device)
        keep_gpu = (self.live['cuda'] + size <= self.gpu_limit
                    and free + reclaimable - size >= self.headroom)
        location = 'cuda' if keep_gpu else 'cpu'
        if location == 'cpu' and self.live['cpu'] + size > self.cpu_limit:
            raise RuntimeError('Context activation CPU budget exceeded; '
                               f'live={self.live["cpu"]/2**30:.2f} GiB, '
                               f'limit={self.cpu_limit/2**30:.2f} GiB; '
                               'reduce saved tensors using safe recomputation, not gradient detachment')
        # Pageable host memory avoids retaining hundreds of GiB in the pinned
        # allocator between contexts. copy_ is synchronous before storage reuse.
        snapshot = torch.empty(tensor.shape, dtype=tensor.dtype,
                               device=tensor.device if keep_gpu else 'cpu')
        snapshot.copy_(tensor)
        self.live[location] += size
        self.peak[location] = max(self.peak[location], self.live[location])
        weakref.finalize(snapshot, self._release, location, size)
        self.entries[key] = (StorageWeakRef(storage), weakref.ref(snapshot))
        return tensor.device, snapshot

    def _release(self, location, size):
        self.live[location] -= size

    @staticmethod
    def unpack(packed):
        device, snapshot = packed
        return snapshot.to(device)

    def stats(self):
        return dict(saved_gib=self.saved_bytes/2**30, reused_gib=self.reused_bytes/2**30,
                    gpu_peak_gib=self.peak['cuda']/2**30, cpu_peak_gib=self.peak['cpu']/2**30)
