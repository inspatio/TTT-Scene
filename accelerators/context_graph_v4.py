"""Inference graphs with explicit context-cache inputs and committed outputs."""
import time
import torch
import torch.distributed as dist
from graph_runner import signature, clone_tree, copy_tree


class PredictionGraphs:
    def __init__(self, blocks):
        self.blocks = blocks
        self.entries = {}
        self.stats = {'captures': [], 'replays': 0, 'cache_copy_skips': 0}
        self.cache_epoch = 0
        self.entry_epochs = {}
        self.skip_verified = set()
        self.stats["cache_skip_exact_checks"] = 0

    def forward(self, hidden, encoder, temb, rope, caches, *args):
        # Dict updates are private; indexed tensor writes stay in static input
        # buffers, which are restored from live inputs before every execution.
        new = []
        for block, cache in zip(self.blocks, caches):
            private = type(cache)(dict(cache))
            hidden = block(hidden, encoder, temb, rope, private, *args)
            new.append(private)
        return hidden, new

    def __call__(self, *args):
        assert not torch.is_grad_enabled()
        phase = args[-1]['phase']
        writing = phase != 'predict'
        assert args[-4] == writing
        key = signature(args)
        new_capture = key not in self.entries
        if key not in self.entries:
            started = time.perf_counter()
            static = clone_tree(args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    copy_tree(static, args)
                    out = self.forward(*static)
                # Capture always starts from the original incoming state.
                copy_tree(static, args)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize(); dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.forward(*static)
            self.entries[key] = (static, graph, out)
            rec = {'index': len(self.entries), 'phase': phase,
                   'seconds': time.perf_counter()-started,
                   'allocated_bytes': torch.cuda.memory_allocated(),
                   'reserved_bytes': torch.cuda.memory_reserved()}
            self.stats['captures'].append(rec)
            print(f'GRAPH_CAPTURE {dist.get_rank()} {rec}\n', end='', flush=True)
        static, graph, (hidden, updated) = self.entries[key]
        skipping = not writing and self.entry_epochs.get(key) == self.cache_epoch
        if skipping:
            for index, (destination, source) in enumerate(zip(static, args)):
                if index != 4:
                    copy_tree(destination, source)
            self.stats['cache_copy_skips'] += 1
        else:
            copy_tree(static, args)
        graph.replay()
        self.entry_epochs[key] = self.cache_epoch
        if new_capture or (skipping and key not in self.skip_verified):
            reference_args = clone_tree(args)
            expected, expected_caches = self.forward(*reference_args)
            assert torch.equal(hidden, expected), ('graph output mismatch', phase)
            if writing:
                for expected_cache, actual_cache in zip(expected_caches, updated):
                    assert set(expected_cache) == set(actual_cache)
                    for name, value in expected_cache.items():
                        if torch.is_tensor(value):
                            assert torch.equal(value, actual_cache[name]), ('graph state mismatch', phase, name)
                        else:
                            assert value == actual_cache[name]
            if new_capture:
                self.stats['captures'][-1]['exact_output_and_state_verified'] = True
            if skipping:
                self.skip_verified.add(key)
                self.stats['cache_skip_exact_checks'] += 1
            del reference_args, expected, expected_caches
        if writing:
            self.cache_epoch += 1
            for live, result in zip(args[4], updated):
                live.clear(); live.update(result)
        self.stats['replays'] += 1
        return hidden
