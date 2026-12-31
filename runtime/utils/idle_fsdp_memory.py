"""Reclaim idle CPU-offloaded FSDP gradient buffers between complete updates.

Restore real pinned storage before any subsequent forward. Never release a
buffer while parameter gradients or an autograd graph are still needed.
"""
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


class IdleCPUGradBuffers:
    def __init__(self, module):
        self.module = module
        self.suspended = []
        module.register_forward_pre_hook(self._before_forward)

    def _before_forward(self, module, inputs):
        for flat in self.suspended:
            # Allocate zeroed pinned storage directly: avoid allocating and
            # zeroing a pageable buffer, then making a second pinned copy.
            flat._cpu_grad = torch.zeros(flat._local_shard.shape,
                                         dtype=flat._local_shard.dtype,
                                         device='cpu', pin_memory=True)
        self.suspended.clear()

    @torch.no_grad()
    def release(self):
        if self.suspended:
            return 0
        if any(p.grad is not None for p in self.module.parameters()):
            raise RuntimeError('Cannot release FSDP buffers before gradients are consumed and cleared')
        torch.cuda.synchronize()
        released = 0
        for unit in FSDP.fsdp_modules(self.module):
            handle = getattr(unit, '_handle', None)
            if handle is None or not handle._offload_params:
                continue
            flat = handle.flat_param
            grad = getattr(flat, '_cpu_grad', None)
            if grad is None:
                continue  # FSDP lazy initialization has not run yet.
            # use_orig_params may leave the internal flat view after the
            # optimizer cleared all original parameter gradients above.
            flat.grad = None
            if grad.device.type != 'cpu':
                raise RuntimeError('Expected offloaded CPU gradient buffer')
            released += grad.numel() * grad.element_size()
            flat._cpu_grad = torch.zeros((), dtype=grad.dtype).expand(grad.shape)
            self.suspended.append(flat)
        if released:
            torch._C._host_emptyCache()
        return released


def install_idle_cpu_grad_release(module):
    module._idle_cpu_grad_manager = IdleCPUGradBuffers(module)


def release_idle_cpu_grad_buffers(module):
    manager = getattr(module, '_idle_cpu_grad_manager', None)
    return manager.release() if manager is not None else 0
