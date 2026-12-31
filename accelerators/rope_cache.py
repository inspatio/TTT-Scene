"""Cache immutable base RoPE tables across frozen inference calls."""
import torch

def install_rope_cache(rope):
    original=rope.init_freqs;cache={};checked=set();stats={'hits':0,'misses':0,'exact_checks':0}
    def init(device='cpu'):
        assert not torch.is_grad_enabled()
        key=(str(device),rope.attention_head_dim,rope.max_seq_len,rope.theta)
        if key not in cache:
            original(device=device);cache[key]=(rope.freqs_cos,rope.freqs_sin);stats['misses']+=1
        else:
            if key not in checked:
                original(device=device)
                assert torch.equal(rope.freqs_cos,cache[key][0]) and torch.equal(rope.freqs_sin,cache[key][1])
                checked.add(key);stats['exact_checks']+=1
            rope.freqs_cos,rope.freqs_sin=cache[key];stats['hits']+=1
    rope.init_freqs=init;rope._inference_cache_stats=stats
