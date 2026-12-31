"""Per-layer checkpoint inputs on CPU, with replay-safe KV/history transitions.

Called INSIDE an FSDP block: recomputation must not replay FSDP.forward.
All cache/argument tensor leaves are explicit checkpoint inputs; the closure
contains only metadata and the block callable, never activation tensors.
"""
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils._pytree import tree_flatten, tree_unflatten

from .cache_utils import FSDPOpaqueCache


def checkpoint_offloaded_block(block, hidden, encoder, temb, rotary, cache,
                               *block_args, write_cache=False, **block_kwargs):
    cache_values = dict(cache) if cache is not None else None
    leaves, structure = tree_flatten(
        (hidden, encoder, temb, rotary, cache_values, block_args, block_kwargs))
    positions = tuple(i for i, value in enumerate(leaves) if torch.is_tensor(value))
    inputs = tuple(leaves[i] for i in positions)
    metadata = [None if torch.is_tensor(value) else value for value in leaves]

    def run(*tensor_inputs):
        values = list(metadata)
        for index, tensor in zip(positions, tensor_inputs):
            values[index] = tensor
        h, enc, t, r, state, args, kwargs = tree_unflatten(values, structure)
        if state is not None:
            # Context uses indexed writes; isolate both original forward and
            # every recomputation from the live state. Prediction only reads it.
            if write_cache:
                state_leaves, state_structure = tree_flatten(state)
                state = tree_unflatten(
                    [v.clone() if torch.is_tensor(v) else v for v in state_leaves],
                    state_structure)
            state = FSDPOpaqueCache(state)
        result = block(h, enc, t, r, state, *args, **kwargs)
        # A plain dict exposes cache outputs to FSDP pre-backward hooks while
        # the input opaque cache protects FP32 recurrent states from casting.
        return (result, dict(state)) if write_cache else result

    # Offload checkpoint inputs, rather than every intermediate in a complete
    # context forward. Checkpoint recomputes layer-internal activations.
    with torch.autograd.graph.save_on_cpu():
        return checkpoint(run, *inputs, use_reentrant=False)
