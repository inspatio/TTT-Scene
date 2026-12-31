"""Drop unused FSDP CPU gradient buffers for permanently frozen teachers.

PyTorch 2.10 FSDP preallocates a pinned CPU gradient shard even for a flat
parameter with requires_grad=False. Teachers never run backward. After lazy
initialization/first forward, those buffers have no consumer. Parameters and
forward tensors remain untouched. This uses a guarded private FSDP attribute.
"""
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def release_frozen_cpu_grad_buffers(module):
    if any(p.requires_grad for p in module.parameters()):
        raise RuntimeError('Only permanently frozen FSDP teachers may drop gradient buffers')
    released = 0
    for unit in FSDP.fsdp_modules(module):
        handle = getattr(unit, '_handle', None)
        if handle is None:
            continue
        flat = handle.flat_param
        grad = getattr(flat, '_cpu_grad', None)
        if grad is None:
            continue
        if flat.requires_grad or flat.grad is not None or grad.device.type != 'cpu':
            raise RuntimeError('Unexpected gradient state in frozen CPU-offloaded teacher')
        released += grad.numel() * grad.element_size()
        # FSDP pre-forward accesses this field and re-allocates when None.
        # Preserve its shape for FSDP's sharded-view checks, backed by a single
        # zero scalar. Frozen parameters never read or write gradient elements.
        flat._cpu_grad = torch.zeros((), dtype=grad.dtype, device='cpu').expand(grad.shape)
    return released


def install_frozen_cpu_grad_release(module):
    if any(p.requires_grad for p in module.parameters()):
        raise RuntimeError('Frozen CPU gradient release cannot wrap a trainable model')
    hook = None

    def require_frozen_no_grad(root, inputs):
        if torch.is_grad_enabled() or any(p.requires_grad for p in root.parameters()):
            raise RuntimeError('Teacher gradient-buffer release requires permanent no-grad inference')

    module.register_forward_pre_hook(require_frozen_no_grad)

    def after_first_forward(root, inputs, output):
        nonlocal hook
        # Offload may be asynchronous; wait before releasing allocator storage.
        torch.cuda.synchronize()
        released = release_frozen_cpu_grad_buffers(root)
        hook.remove()
        torch._C._host_emptyCache()
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(f'[frozen teacher memory] released unused CPU gradients {released/2**30:.3f} GiB/rank', flush=True)

    hook = module.register_forward_hook(after_first_forward)
    return module
