"""Cache exact full-shape timestep embedding results for frozen inference.

Keys include every original per-frame timestep, shape, dtype, and device. Text
conditioning is recomputed normally. Values are from the existing FP32 GEMMs,
not a smaller GEMM or a rounded timestep. Installed only in eval/no-grad runs.
"""
import types
import torch


def install_time_cache(model):
    emb = model.condition_embedder
    model_forward = model.forward
    embed_forward = emb.forward
    cache = {}
    stats = {'hits': 0, 'misses': 0, 'bytes': 0, 'exact_checked_keys': 0, 'host_key_calls': 0, 'host_key_checks': 0, 'device_key_calls': 0}
    checked = set()
    current = [None]
    host_checked = set()
    model._supports_host_timestep_cache = True

    def forward(*args, **kwargs):
        assert not torch.is_grad_enabled() and not model.training
        timestep = kwargs.get('timestep', args[1] if len(args)>1 else None)
        hidden = kwargs.get('hidden_states', args[0] if args else None)
        reference = kwargs.get('reference_hidden_states')
        host_value = kwargs.pop('inference_timestep_value', None)
        if host_value is None:
            values = tuple(timestep.detach().cpu().flatten().tolist())
            stats['device_key_calls'] += 1
        else:
            assert isinstance(host_value, int) and timestep.dtype == torch.long
            values = (host_value,) * timestep.numel()
            check_key = (tuple(timestep.shape), host_value, kwargs.get('cache_phase'))
            if check_key not in host_checked:
                assert values == tuple(timestep.detach().cpu().flatten().tolist())
                host_checked.add(check_key); stats['host_key_checks'] += 1
            stats['host_key_calls'] += 1
        current[0] = (tuple(timestep.shape), str(timestep.dtype), str(timestep.device),
                      values,
                      tuple(hidden.shape), None if reference is None else tuple(reference.shape))
        try:
            return model_forward(*args, **kwargs)
        finally:
            current[0] = None

    def embedding(self, timestep, encoder_hidden_states, encoder_hidden_states_image=None,
                  timestep_seq_len=None):
        key = current[0]
        if key is None:
            return embed_forward(timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len)
        if key not in cache:
            result = embed_forward(timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len)
            cache[key] = (result[0].detach(), result[1].detach())
            stats['misses'] += 1
            stats['bytes'] += sum(v.numel()*v.element_size() for v in cache[key])
            return result
        if key not in checked:
            reference = embed_forward(timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len)
            assert torch.equal(cache[key][0], reference[0]) and torch.equal(cache[key][1], reference[1])
            checked.add(key);stats['exact_checked_keys'] += 1
        stats['hits'] += 1
        temb, timestep_proj = cache[key]
        text = self.text_embedder(encoder_hidden_states)
        image = (self.image_embedder(encoder_hidden_states_image)
                 if encoder_hidden_states_image is not None else None)
        return temb, timestep_proj, text, image

    model.forward = forward
    emb.forward = types.MethodType(embedding, emb)
    model._time_cache_stats = stats
    return cache
