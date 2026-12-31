# Third-party notices

The inference code adapts components from InSpatio-World, Wan2.1, FlashAttention and TAEHV. The source distribution includes upstream license texts in `provenance/legal/`. Auxiliary models are distributed separately under their respective terms.

VGGT-Omega is installed separately. See its [FAIR Noncommercial Research License](https://github.com/facebookresearch/vggt-omega/blob/39a0cb8af88554f15ddcb5354cd52bde588fa014/LICENSE) and [gated model card](https://huggingface.co/facebook/VGGT-Omega) (CC BY-NC 4.0). The project license does not override upstream terms.

The gated delta rule kernels in `runtime/wan/modules/gated_delta_rule_ops/chunk.py` and `wy_fast_fla.py` adapt [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) ([MIT license](provenance/legal/Flash-Linear-Attention.txt)). The test-time training kernels in `runtime/wan/tttlinear/ttt_kernels/` adapt [TTT-Video-DiT](https://github.com/test-time-training/ttt-video-dit) ([MIT license](provenance/legal/TTT-Video-DiT.txt)).

Third-party images and videos in the examples and paper figures retain their original rights. The Apache-2.0 license for TTT-Scene code and contributor-owned generator weights does not grant rights to these materials.

Press Start 2P font: bundled locally under SIL Open Font License 1.1; see third_party/licenses/Press-Start-2P-OFL.txt and provenance/legal/press_start_2p.json.
