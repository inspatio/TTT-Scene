"""Cache exact RoPE tables for fixed AR integer positions and spatial shapes.

Positions depend only on frame indices/configuration, never camera values or
video content. First reuse is checked against the unmodified implementation.
"""
import torch


def install_indexed_rope_cache(model):
    old_positions = model._ar_attention_position_ids
    old_indexed = model.indexed_rope
    cache, verified = {}, set()
    stats = {'hits': 0, 'misses': 0, 'exact_checks': 0, 'bytes': 0}

    def positions(frames, phase, offset, device):
        return old_positions(frames, phase, offset, torch.device('cpu'))

    def indexed(hidden, indices):
        if indices.device.type != 'cpu':
            return old_indexed(hidden, indices)
        key = (tuple(hidden.shape), str(hidden.device), str(hidden.dtype),
               tuple(indices.tolist()), model.rope.max_seq_len,
               tuple(model.rope.patch_size), model.rope.attention_head_dim,
               model.rope.theta)
        if key not in cache:
            cache[key] = old_indexed(hidden, indices)
            stats['misses'] += 1
            stats['bytes'] += sum(t.numel()*t.element_size() for t in cache[key])
        else:
            if key not in verified:
                reference = old_indexed(hidden, indices)
                assert all(torch.equal(a,b) for a,b in zip(reference, cache[key]))
                verified.add(key); stats['exact_checks'] += 1
            stats['hits'] += 1
        return cache[key]

    model._ar_attention_position_ids = positions
    model.indexed_rope = indexed
    model._indexed_rope_cache_stats = stats
