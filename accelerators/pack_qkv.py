"""Pack six same-input projections after strict checkpoint loading."""
import torch

def install_packed_projections(model, *, share_storage=False):
    for block in model.blocks:
        attn = block.attn1
        modules = [attn.to_q, attn.to_k, attn.to_v, attn.ttt_to_q, attn.ttt_to_k, attn.ttt_to_v]
        assert all(m.bias is not None for m in modules)
        attn._packed_qkv_weight = torch.cat([m.weight for m in modules],dim=0).contiguous()
        attn._packed_qkv_bias = torch.cat([m.bias for m in modules],dim=0).contiguous()
        if share_storage:
            # Context still needs each projection separately. Reuse its rows of
            # the packed tensor instead of keeping a second 14B-sized QKV bank.
            sizes = [m.out_features for m in modules]
            weights = attn._packed_qkv_weight.split(sizes)
            biases = attn._packed_qkv_bias.split(sizes)
            for module, weight, bias in zip(modules, weights, biases):
                if module.weight.requires_grad or module.bias.requires_grad:
                    raise ValueError('Packed storage sharing requires frozen inference weights')
                module.weight = torch.nn.Parameter(weight, requires_grad=False)
                module.bias = torch.nn.Parameter(bias, requires_grad=False)
