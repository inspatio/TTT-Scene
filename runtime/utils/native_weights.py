"""Strict loading of native Wan checkpoints and indexed DiT shards."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def load_native_weights(path):
    path = Path(path)
    if path.is_dir():
        index = path / "diffusion_pytorch_model.safetensors.index.json"
        path = index if index.is_file() else path / "diffusion_pytorch_model.safetensors"
    if str(path).endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map: {path}")
        shards = {}
        for key, shard in weight_map.items():
            if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name: {shard}")
            shards.setdefault(shard, set()).add(key)
        state = {}
        for shard, expected in sorted(shards.items()):
            with safe_open(str(path.parent / shard), framework="pt", device="cpu") as f:
                if set(f.keys()) != expected:
                    raise ValueError(f"Shard/index key mismatch: {path.parent / shard}")
                for key in sorted(expected):
                    state[key] = f.get_tensor(key)
        return state
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    # mmap avoids another full checkpoint-sized allocation during 14B startup.
    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error):
            raise
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "module"):
            if isinstance(state.get(key), dict):
                state = state[key]
                break
    if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"Expected a nonempty tensor state dict: {path}")
    return state


def expand_patch_embedding(state, expected):
    """Only the agreed native 16 -> conditioned 36 channel expansion is allowed."""
    key = "patch_embedding.weight"
    source, target = state.get(key), expected.get(key)
    if source is None or target is None or source.shape == target.shape:
        return state
    if not (source.ndim == target.ndim == 5 and source.shape[1] == 16
            and target.shape[1] == 36 and source.shape[0] == target.shape[0]
            and source.shape[2:] == target.shape[2:]):
        raise ValueError(f"Unsupported patch embedding shapes: {source.shape} -> {target.shape}")
    expanded = source.new_zeros(target.shape)
    expanded[:, :16].copy_(source)
    state = dict(state)
    state[key] = expanded
    print(f"[14B init] patch embedding {tuple(source.shape)} -> {tuple(target.shape)}; new 20 channels zero", flush=True)
    return state
