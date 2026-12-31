"""Overlap independent clean-context and retrieved-context graph execution.

Retrieval uses a separate NCCL process group and private per-layer caches.
Only related_k/related_v are merged into the live cache. The main stream waits
for both branches before prediction. Warmup runs the same graphs serially.
"""
from dataclasses import replace
from datetime import timedelta
import torch
import torch.distributed as dist
import utils.sequence_parallel as sp
from wan.tttlinear.cache_utils import FSDPOpaqueCache


class ContextOverlap:
    def __init__(self, generator, pipeline):
        self.original_forward = generator.forward
        self.original_prepare = pipeline._prepare_block
        self.clean_stream = torch.cuda.Stream()
        self.related_stream = torch.cuda.Stream()
        self.base = sp.get_sp()
        self.group = dist.new_group(list(range(dist.get_world_size())),
                                    timeout=timedelta(minutes=30))
        self.related_context = replace(self.base, group=self.group)
        self.enabled = False
        self.stats = {'clean_calls': 0, 'related_calls': 0, 'parallel_preparations': 0,
                      'separate_nccl_group': True, 'merge_keys': ['related_k', 'related_v']}
        generator.forward = self.forward
        pipeline._prepare_block = self.prepare

    def forward(self, *args, **kwargs):
        phase = kwargs.get('cache_phase', 'predict')
        if phase == 'predict':
            return self.original_forward(*args, **kwargs)
        related = phase == 'context_related'
        stream = self.related_stream if related else self.clean_stream
        stream.wait_stream(torch.cuda.current_stream())
        if related and not self.enabled:
            stream.wait_stream(self.clean_stream)
        live = kwargs.get('cache')
        if related:
            kwargs['cache'] = [FSDPOpaqueCache({}) for _ in live]
        previous = sp._CONTEXT
        try:
            sp._CONTEXT = self.related_context if related else self.base
            with torch.cuda.stream(stream):
                result = self.original_forward(*args, **kwargs)
        finally:
            sp._CONTEXT = previous
        if related:
            for destination, source in zip(live, kwargs['cache']):
                assert set(source) == {'related_k', 'related_v'}
                destination.update(source)
        self.stats['related_calls' if related else 'clean_calls'] += 1
        return result

    def prepare(self, *args, **kwargs):
        result = self.original_prepare(*args, **kwargs)
        current = torch.cuda.current_stream()
        current.wait_stream(self.clean_stream)
        current.wait_stream(self.related_stream)
        if self.enabled:
            self.stats['parallel_preparations'] += 1
        return result
