"""Prompt embedding and text KV once per clip, charged to generation time.

All buffers retain their addresses for CUDA Graph replay; a new clip always
recomputes and overwrites every buffer, including on repeated prompts.
"""
import torch


class TextCache:
    def __init__(self, model):
        self.model = model
        emb = model.condition_embedder
        self.original = emb.text_embedder.forward
        self.text = None
        self.stats = {'prepares': 0, 'projection_calls': 0, 'cache_calls': 0}
        # Shapes here are fixed to this benchmark's 512-token prompt.
        for block in model.blocks:
            block.attn2._inference_text_kv = (
                torch.empty(1, 512, block.attn2.to_k.out_features, device='cuda', dtype=torch.bfloat16),
                torch.empty(1, 512, block.attn2.to_k.out_features, device='cuda', dtype=torch.bfloat16))

        def forward(x):
            assert self.text is not None and x.shape[:2] == self.text.shape[:2]
            self.stats['cache_calls'] += 1
            return self.text
        emb.text_embedder.forward = forward

    def prepare(self, prompt):
        assert not torch.is_grad_enabled()
        text = self.original(prompt)
        if self.text is None:
            self.text = text.detach().clone()
        else:
            assert text.shape == self.text.shape
            self.text.copy_(text)
        for block in self.model.blocks:
            attn = block.attn2
            key = attn.norm_k(attn.to_k(self.text))
            value = attn.to_v(self.text)
            dstk, dstv = attn._inference_text_kv
            assert key.shape == dstk.shape and value.shape == dstv.shape
            dstk.copy_(key); dstv.copy_(value)
            self.stats['projection_calls'] += 1
        self.stats['prepares'] += 1
