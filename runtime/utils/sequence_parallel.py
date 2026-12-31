"""Round-robin row SP and ragged Ulysses transport, adapted from H3 a05f8cc.

The H3 boundary gradient convention is preserved: partial row/head gradients
are summed across SP and averaged across DP by the existing FSDP average.
Unlike unordered softmax attention, TTT requires original temporal row order;
rows_to_heads explicitly restores it after the source-rank-ordered all-to-all.
"""
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn


@dataclass(frozen=True)
class SPContext:
    size: int = 1
    rank: int = 0
    group: object = None
    dp_size: int = 1
    dp_rank: int = 0
    leader: int = 0

    def rows(self, total, device=None):
        return torch.arange(self.rank, total, self.size, device=device)

    def counts(self, total):
        return [max(0, (total - rank + self.size - 1) // self.size)
                for rank in range(self.size)]

    def head_slice(self, heads):
        counts = head_counts(heads, self.size)
        return slice(sum(counts[:self.rank]), sum(counts[:self.rank + 1]))


_TOTAL_HEADS = None

def head_counts(heads, size):
    assert heads >= size, (heads, size)
    return [heads // size + int(rank < heads % size) for rank in range(size)]

def configure_total_heads(heads):
    global _TOTAL_HEADS
    _TOTAL_HEADS = int(heads)

def total_heads():
    assert _TOTAL_HEADS is not None
    return _TOTAL_HEADS

_CONTEXT = SPContext()


def get_sp():
    return _CONTEXT


def initialize_sp(size):
    global _CONTEXT
    size = int(size)
    if not dist.is_initialized():
        if size != 1:
            raise RuntimeError("Initialize distributed training before SP")
        _CONTEXT = SPContext()
        return _CONTEXT
    world, rank = dist.get_world_size(), dist.get_rank()
    if size < 1 or world % size:
        raise ValueError(f"world_size={world} cannot divide SP={size}")
    group = None
    # Every rank creates groups in the same order; SP peers are adjacent GPUs.
    for start in range(0, world, size):
        candidate = dist.new_group(list(range(start, start + size)),
                                   timeout=timedelta(minutes=30))
        if start <= rank < start + size:
            group = candidate
    _CONTEXT = SPContext(size, rank % size, group, world // size,
                         rank // size, rank - rank % size)
    return _CONTEXT


class _ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, factor):
        ctx.factor = factor
        return value

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.factor, None


def scale_gradient(value, factor):
    return value if factor == 1 else _ScaleGradient.apply(value, factor)


def _gather_rows(local, total, context):
    counts = context.counts(total)
    padded = local.new_zeros((local.shape[0], max(counts), *local.shape[2:]))
    padded[:, :local.shape[1]] = local
    shards = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(shards, padded.contiguous(), group=context.group)
    full = local.new_empty((local.shape[0], total, *local.shape[2:]))
    for rank, count in enumerate(counts):
        full[:, rank::context.size] = shards[rank][:, :count]
    return full


class _ShardRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, context):
        ctx.context, ctx.total = context, value.shape[1]
        return value[:, context.rank::context.size].contiguous()

    @staticmethod
    def backward(ctx, grad):
        return _gather_rows(grad, ctx.total, ctx.context), None


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, total, context):
        ctx.context = context
        return _gather_rows(value, total, context)

    @staticmethod
    def backward(ctx, grad):
        # Replicated full-sequence loss already gives the full gradient.
        return grad[:, ctx.context.rank::ctx.context.size].contiguous(), None, None


def shard_rows(value, context=None):
    context = context or get_sp()
    return value if context.size == 1 else _ShardRows.apply(value, context)


def gather_rows(value, total, context=None):
    context = context or get_sp()
    return value if context.size == 1 else _GatherRows.apply(value, total, context)


def enter_sp(value, context=None):
    context = context or get_sp()
    return scale_gradient(shard_rows(value, context), 1.0 / context.size)


def leave_sp(value, total, context=None):
    context = context or get_sp()
    return gather_rows(scale_gradient(value, context.size), total, context)


def _exchange(value, send_counts, receive_counts, context):
    result = value.new_empty((sum(receive_counts), *value.shape[1:]))
    # Differentiable all-to-all sums nothing: backward reverses the transport.
    return dist_nn.all_to_all_single(
        result, value.contiguous(), output_split_sizes=receive_counts,
        input_split_sizes=send_counts, group=context.group)


def _source_order(total, context, device):
    # Ranks beyond the last row contribute an empty range, including total < SP.
    return torch.cat([torch.arange(min(rank, total), total, context.size, device=device)
                      for rank in range(context.size)])


def rows_to_heads(local, total, context=None):
    """[B, local rows, all heads, D] -> [B, chronological rows, local heads, D]."""
    context = context or get_sp()
    if context.size == 1:
        return local
    batch, rows, heads, width = local.shape
    counts = context.counts(total)
    context.head_slice(heads)
    if rows != counts[context.rank]:
        raise ValueError(f"Local rows {rows} differ from SP plan {counts}")
    if heads % context.size:
        hc = head_counts(heads, context.size)
        offsets = [sum(hc[:i]) for i in range(context.size + 1)]
        send = torch.cat([local[:, :, offsets[i]:offsets[i+1]].permute(1,0,2,3).reshape(-1)
                          for i in range(context.size)])
        received = _exchange(send, [rows*batch*h*width for h in hc],
                             [c*batch*hc[context.rank]*width for c in counts], context)
        received = received.view(total, batch, hc[context.rank], width).permute(1,0,2,3)
        order = _source_order(total, context, local.device)
        return received.index_select(1, torch.argsort(order)).contiguous()
    h = heads // context.size
    send = local.reshape(batch, rows, context.size, h, width).permute(2, 1, 0, 3, 4)
    received = _exchange(send.reshape(context.size * rows, batch, h, width),
                         [rows] * context.size, counts, context)
    received = received.permute(1, 0, 2, 3)
    # Divisible round-robin layout is an exact reshape/transpose, no GPU sort.
    if total % context.size == 0:
        return received.reshape(batch, context.size, rows, h, width).transpose(1, 2).reshape(batch, total, h, width).contiguous()
    order = _source_order(total, context, local.device)
    return received.index_select(1, torch.argsort(order)).contiguous()


def heads_to_rows(full, context=None):
    """Inverse of rows_to_heads, including the chronological order restoration."""
    context = context or get_sp()
    if context.size == 1:
        return full
    batch, total, heads, width = full.shape
    counts = context.counts(total)
    rows = counts[context.rank]
    if total % context.size == 0:
        send = full.reshape(batch, rows, context.size, heads, width).permute(2, 1, 0, 3, 4).reshape(total, batch, heads, width).contiguous()
    else:
        order = _source_order(total, context, full.device)
        send = full.index_select(1, order).permute(1, 0, 2, 3).contiguous()
    if total_heads() % context.size:
        hc = head_counts(total_heads(), context.size)
        assert heads == hc[context.rank]
        received = _exchange(send.reshape(-1), [c*batch*heads*width for c in counts],
                             [rows*batch*h*width for h in hc], context)
        chunks = received.split([rows*batch*h*width for h in hc])
        return torch.cat([x.reshape(rows,batch,h,width).permute(1,0,2,3)
                          for x,h in zip(chunks,hc)],dim=2).contiguous()
    received = _exchange(send, counts, [rows] * context.size, context)
    return (received.reshape(context.size, rows, batch, heads, width)
            .permute(2, 1, 0, 3, 4)
            .reshape(batch, rows, context.size * heads, width).contiguous())


def broadcast_tree(value, context=None):
    """Copy the SP leader's nested batch without pickling bulk tensor storage.

    CPU tensors use bounded 8 MiB staging buffers with NCCL. Metadata and tensor
    dtype/device are retained; no CPU parameter/activation offload is installed.
    """
    from torch.utils._pytree import tree_flatten, tree_unflatten
    context = context or get_sp()
    if context.size == 1:
        return value
    nccl = dist.get_backend(context.group) == "nccl"
    device = torch.device("cuda", torch.cuda.current_device()) if nccl else torch.device("cpu")
    leaves, structure = tree_flatten(value)
    leader = context.rank == 0
    descriptions = [("tensor", tuple(v.shape), v.dtype, v.device.type)
                    if torch.is_tensor(v) else ("value", v) for v in leaves] if leader else None
    envelope = [(structure, descriptions) if leader else None]
    dist.broadcast_object_list(envelope, src=context.leader, group=context.group, device=device)
    structure, descriptions = envelope[0]
    if not leader:
        leaves = []
    output = []
    for index, description in enumerate(descriptions):
        if description[0] == "value":
            output.append(description[1])
            continue
        _, shape, dtype, kind = description
        target_device = device if kind == "cuda" else torch.device("cpu")
        tensor = leaves[index].contiguous() if leader else torch.empty(shape, dtype=dtype, device=target_device)
        flat = tensor.reshape(-1)
        chunk = max(1, (8 * 1024 * 1024) // tensor.element_size())
        for start in range(0, flat.numel(), chunk):
            part = flat[start:start + chunk]
            transfer = part.to(device) if leader else torch.empty(part.shape, dtype=dtype, device=device)
            dist.broadcast(transfer, src=context.leader, group=context.group)
            if not leader:
                part.copy_(transfer)
        output.append(tensor)
    return tree_unflatten(output, structure)


def synchronize_rng(generators=(), context=None):
    """Align SP peer randomness while preserving distinct DP sample streams."""
    import random
    import numpy as np
    context = context or get_sp()
    if context.size == 1:
        return
    state = dict(cpu=torch.get_rng_state(), python=random.getstate(), numpy=np.random.get_state(),
                 generators=[g.get_state() for g in generators])
    if torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state()
    state = broadcast_tree(state, context)
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    for generator, value in zip(generators, state["generators"]):
        generator.set_state(value)
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])
