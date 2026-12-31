"""Accumulate already reduced FSDP CPU gradient shards across block backwards.

FSDP CPU offload does not support its usual gradient accumulation outside
no_sync(). Using no_sync() would retain full unsharded gradients on GPU. Save
and sum each reduced CPU shard explicitly, clearing module grads between blocks,
then restore their sum before the original global clipping and optimizer step.
"""
import torch


class CPUGradAccumulator:
    def __init__(self, module):
        self.module = module
        self.sums = {}

    @torch.no_grad()
    def collect(self):
        for parameter in self.module.parameters():
            grad = parameter.grad
            if grad is None:
                continue
            if grad.device.type != 'cpu':
                raise RuntimeError('CPUGradAccumulator requires FSDP CPU gradient offload')
            if parameter in self.sums:
                self.sums[parameter].add_(grad)
            else:
                # FSDP reuses its CPU gradient buffer on the next backward.
                self.sums[parameter] = grad.detach().clone()
        self.module.zero_grad(set_to_none=True)

    @torch.no_grad()
    def restore(self):
        for parameter, grad in self.sums.items():
            parameter.grad = grad
        self.sums.clear()
