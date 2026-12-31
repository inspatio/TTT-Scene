"""FSDP optimizer checkpoints that can be resharded on a new world size."""
import json
import os
import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_optimizer_state_dict, set_optimizer_state_dict,
    set_model_state_dict,
)


_checkpoint_group = None


def checkpoint_group():
    """DCP exchanges CPU metadata/state through Gloo, never CUDA object collectives.

    Called by every rank in the same order. FSDP tensor collectives still use
    the model's NCCL group; only checkpoint coordination uses this CPU group.
    """
    global _checkpoint_group
    if _checkpoint_group is None:
        _checkpoint_group = dist.new_group(backend='gloo', timeout=timedelta(minutes=30))
    return _checkpoint_group


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def save_optimizer(model, optimizer, path):
    path = Path(path)
    group = checkpoint_group()
    initialized = [None] * dist.get_world_size()
    dist.all_gather_object(initialized, bool(optimizer.state), group=group)
    if not any(initialized):
        # DCP's get_optimizer_state_dict otherwise calls Adam.step(), making
        # an unused critic's first real update start at step 2 after resume.
        if dist.get_rank() == 0:
            path.mkdir(parents=True, exist_ok=True)
            torch.save([{k:v for k,v in group.items() if k != 'params'}
                        for group in optimizer.param_groups], path/'empty-groups.pt')
            atomic_json(path/'optimizer.json', dict(empty=True))
        dist.barrier(group=group)
        return
    state = get_optimizer_state_dict(model, optimizer,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dcp.save({'optimizer': state}, checkpoint_id=str(path), process_group=group)
    if dist.get_rank() == 0:
        atomic_json(path/'optimizer.json', dict(empty=False, state_keys=sorted(state['state'])))
    del state
    dist.barrier(group=group)


def load_optimizer(model, optimizer, path):
    path = Path(path)
    group = checkpoint_group()
    metadata = json.loads((path/'optimizer.json').read_text()) if (path/'optimizer.json').exists() else None
    if metadata and metadata['empty']:
        groups = torch.load(path/'empty-groups.pt', map_location='cpu', weights_only=True)
        if len(groups) != len(optimizer.param_groups):
            raise ValueError('Optimizer parameter groups changed')
        optimizer.state.clear()
        for group, saved in zip(optimizer.param_groups, groups):
            group.update(saved)
        return
    state = get_optimizer_state_dict(model, optimizer,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True))
    if metadata:
        # Some trainable parameters have not received a gradient yet. Restore
        # exactly the saved subset, rather than keeping dummy Adam moments.
        required = set(metadata['state_keys'])
        if required - state['state'].keys():
            raise ValueError('Optimizer state schema changed')
        state['state'] = {k:v for k,v in state['state'].items() if k in required}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # These FSDP optimizer states contain single-level ShardedTensors, not
    # nested shards. Keep even tensors with no local shard in the load schema.
    # DefaultLoadPlanner's nested-shard flattening drops those entries, which
    # can trigger its pre-2.4 format heuristic and incorrectly turn param_groups
    # into one leaf ("Missing key ... optimizer.param_groups").
    # Preserve strict loading: missing checkpoint data must still fail.
    planner = dcp.DefaultLoadPlanner(flatten_sharded_tensors=False)
    dcp.load({'optimizer': state}, checkpoint_id=str(path),
             process_group=group, planner=planner)
    set_optimizer_state_dict(model, optimizer, optim_state_dict=state,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True, strict=False))


def load_export(model, path, required_keys=None):
    from safetensors.torch import load_file
    state = load_file(str(path)) if dist.get_rank() == 0 else {}
    error = None
    if dist.get_rank() == 0 and required_keys is not None:
        missing = set(required_keys) - state.keys()
        if missing:
            error = f'Missing trainable export keys: {sorted(missing)[:12]}'
    errors = [error]
    dist.broadcast_object_list(errors, src=0)
    if errors[0]:
        raise ValueError(errors[0])
    return set_model_state_dict(model, model_state_dict=state,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True,
                                broadcast_from_rank0=True, strict=False))


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def reseed(seed, step, rank):
    seed = (int(seed) + int(step) * 100003 + int(rank)) % (2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def read_manifest(path):
    path = Path(path)
    if not (path/'complete').is_file():
        raise ValueError(f'Checkpoint is incomplete: {path}')
    manifest = json.loads((path/'portable.json').read_text())
    if manifest['format'] != 1:
        raise ValueError('Unsupported portable checkpoint format')
    return manifest
