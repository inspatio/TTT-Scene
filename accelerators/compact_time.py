"""Verify identical full-shape timestep rows before broadcasting one row."""
import torch

def install_compact_time(model):
    original = model.condition_embedder.forward
    seen = {}
    stats = {'verified_uniform': 0, 'nonuniform': 0, 'calls': 0}
    def forward(*args, **kwargs):
        result = original(*args, **kwargs)
        # Cached tensors remain alive, so their identities cannot be recycled.
        key = (id(result[0]), id(result[1]))
        if key not in seen:
            uniform = all(torch.equal(x, x[:1].expand_as(x)) for x in result[:2])
            seen[key] = (uniform, result[:2])
            stats['verified_uniform' if uniform else 'nonuniform'] += 1
        model._compact_time_active = seen[key][0]
        stats['calls'] += 1
        return result
    model.condition_embedder.forward = forward
    model._compact_time_stats = stats
