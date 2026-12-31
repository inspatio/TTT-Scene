"""Fallback FSDP unit; parameter names match the original transformer block."""
from .wanvideo_module import WanTransformerBlock as BaseWanTransformerBlock
from .checkpoint_offload import checkpoint_offloaded_block


class WanTransformerBlock(BaseWanTransformerBlock):
    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb,
                kv_cache=None, *args, functional_context=False,
                checkpoint_prediction=False, **kwargs):
        if functional_context or checkpoint_prediction:
            return checkpoint_offloaded_block(
                self._forward_impl, hidden_states, encoder_hidden_states, temb,
                rotary_emb, kv_cache, *args, write_cache=functional_context, **kwargs)
        return self._forward_impl(hidden_states, encoder_hidden_states, temb,
                                  rotary_emb, kv_cache, *args, **kwargs)
