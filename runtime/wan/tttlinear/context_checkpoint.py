"""Checkpoint a context transition without replaying mutations of its live cache."""
import torch
from torch.utils.checkpoint import checkpoint

from .cache_utils import FSDPOpaqueCache


def checkpoint_context_block(block, hidden, encoder, temb, rotary, cache, *block_args, **block_kwargs):
    tensor_names = tuple(k for k, v in cache.items() if torch.is_tensor(v))
    metadata = {k: v for k, v in cache.items() if not torch.is_tensor(v)}
    # Only string names/scalars are captured here, never source cache tensors:
    # checkpoint must control their lifetime/offload through explicit inputs.
    output_spec = {}

    def transition(hidden, encoder, temb, rotary, *state):
        private = FSDPOpaqueCache(dict(metadata))
        # Cache writes use indexed assignments. Clone the input tensors on every
        # invocation so recomputation starts from exactly the same old state.
        private.update({k: value.clone() for k, value in zip(tensor_names, state)})
        result = block(hidden, encoder, temb, rotary, private, *block_args, **block_kwargs)
        names = tuple(k for k, v in private.items() if torch.is_tensor(v))
        output_spec['names'] = names
        output_spec['metadata'] = {k: v for k, v in private.items() if not torch.is_tensor(v)}
        # All differentiable TTT/KV outputs are checkpoint outputs, not hidden
        # side effects; upstream history gradients therefore remain connected.
        return result, tuple(private[k] for k in names)

    result, new_state = checkpoint(transition, hidden, encoder, temb, rotary,
                                   *(cache[k] for k in tensor_names), use_reentrant=False)
    # Return cache tensors through FSDP's normal output traversal so every
    # cache-gradient path receives the block's pre-backward unshard hook.
    updated = dict(output_spec['metadata'])
    updated.update(zip(output_spec['names'], new_state))
    return result, updated
