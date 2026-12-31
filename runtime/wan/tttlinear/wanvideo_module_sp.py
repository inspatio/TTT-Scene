"""Baseline Generator block with local row execution and head-sharded attention."""
from types import MethodType
from utils.sequence_parallel import get_sp
from .wanvideo_module import WanTransformerBlock as BaseBlock
from .sp_attention import sp_serial_attention


class WanTransformerBlock(BaseBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.temporal_ffn_enabled:
            raise ValueError("The baseline disables temporal FFN; this SP adapter requires that setting")
        self.attn1.forward = MethodType(sp_serial_attention, self.attn1)

    def _forward_impl(self, hidden_states, encoder_hidden_states, temb, rotary_emb,
                      kv_cache=None, kv_size=0, cam_emb=None, freqs_cam=None,
                      target_token_length=None, camera_target_start_token=0,
                      chunk_attention_layout=None, cache_write=True,
                      cache_target_tokens=None, chunk_cache_mode=False,
                      chunk_cache_layout=None):
        context = get_sp()
        local_target = (None if target_token_length is None else
                        context.counts(target_token_length)[context.rank])
        return super()._forward_impl(
            hidden_states, encoder_hidden_states, temb, rotary_emb, kv_cache,
            kv_size, cam_emb, freqs_cam, local_target, camera_target_start_token,
            chunk_attention_layout, cache_write, cache_target_tokens,
            chunk_cache_mode, chunk_cache_layout)
