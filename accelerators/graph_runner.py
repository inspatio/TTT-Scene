"""Inference-only graph replay; all live prediction inputs copied each call.

No fast weights or KV writes are committed by prediction. Separate graph pools
allow arbitrary replay order; context writes continue through the native path.
"""
from collections.abc import Mapping
import time
import torch
import torch.distributed as dist


def signature(x):
    if isinstance(x, torch.Tensor):
        return ('tensor', tuple(x.shape), str(x.dtype), str(x.device))
    if isinstance(x, Mapping):
        return (type(x).__name__, tuple((k, signature(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(signature(v) for v in x))
    return x


def clone_tree(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone(memory_format=torch.contiguous_format)
    if isinstance(x, Mapping):
        return type(x)({k: clone_tree(v) for k, v in x.items()})
    if isinstance(x, (tuple, list)):
        return type(x)(clone_tree(v) for v in x)
    return x


def copy_tree(dst, src):
    if isinstance(src, torch.Tensor):
        dst.copy_(src)
    elif isinstance(src, Mapping):
        for k, v in src.items():
            copy_tree(dst[k], v)
    elif isinstance(src, (tuple, list)):
        for d, s in zip(dst, src):
            copy_tree(d, s)


class PredictionGraphs:
    def __init__(self, blocks):
        self.blocks = blocks
        self.entries = {}
        self.stats = {'captures': [], 'replays': 0}

    def forward(self, hidden, encoder, temb, rope, caches, *args):
        for block, cache in zip(self.blocks, caches):
            hidden = block(hidden, encoder, temb, rope, cache, *args)
        return hidden

    def __call__(self, *args):
        assert not torch.is_grad_enabled()
        assert args[-1]['phase'] == 'predict' and args[-4] is False
        key = signature(args)
        if key not in self.entries:
            started = time.perf_counter()
            static = clone_tree(args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    out = self.forward(*static)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.forward(*static)
            self.entries[key] = (static, graph, out)
            rec = {'index': len(self.entries), 'seconds': time.perf_counter()-started,
                   'allocated_bytes': torch.cuda.memory_allocated(),
                   'reserved_bytes': torch.cuda.memory_reserved()}
            self.stats['captures'].append(rec)
            print(f'GRAPH_CAPTURE {dist.get_rank()} {rec}\n', end='', flush=True)
        static, graph, out = self.entries[key]
        copy_tree(static, args)
        graph.replay()
        self.stats['replays'] += 1
        return out
