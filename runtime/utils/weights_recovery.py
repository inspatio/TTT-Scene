"""Explicit recovery of model weights when optimizer checkpointing failed.

This manifest never replaces the full-checkpoint `complete` marker.
"""
import hashlib
import json
import struct
from pathlib import Path


ROLES = ('generator', 'critic', 'critic_t2v')


def weight_record(path, role, step):
    path = Path(path)
    with path.open('rb') as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f'Truncated safetensors: {path}')
        length = struct.unpack('<Q', prefix)[0]
        if not 0 < length <= 32 * 1024 * 1024:
            raise ValueError(f'Invalid safetensors header: {path}')
        header = handle.read(length)
    data = json.loads(header)
    metadata = data.pop('__metadata__', {})
    if metadata.get('model') != role or metadata.get('step') != str(step):
        raise ValueError(f'Model/step mismatch in {path}: {metadata}')
    end = max(value['data_offsets'][1] for value in data.values())
    size = path.stat().st_size
    if size != 8 + length + end:
        raise ValueError(f'Incomplete safetensors payload: {path}')
    return dict(bytes=size, tensors=len(data), header_sha256=hashlib.sha256(header).hexdigest())


def read_weights_manifest(directory, base_checkpoint=None, teacher=None):
    path = Path(directory)
    manifest = json.loads((path / 'weights_only.json').read_text())
    if manifest.get('format') != 1 or manifest.get('mode') != 'weights_only':
        raise ValueError('Not an explicit weights-only recovery manifest')
    step = manifest['step']
    if not isinstance(step, int) or step <= 0 or path.name != f'checkpoint_model_{step:06d}':
        raise ValueError('Recovery checkpoint step/path mismatch')
    for key, expected in [('base_checkpoint', base_checkpoint), ('teacher', teacher)]:
        if expected is not None and Path(manifest[key]).resolve() != Path(expected).resolve():
            raise ValueError(f'Recovery {key} mismatch')
    for role in ROLES:
        actual = weight_record(path / role / 'model.safetensors', role, step)
        if actual != manifest['models'][role]:
            raise ValueError(f'Recovery weights changed: {role}')
    return manifest
