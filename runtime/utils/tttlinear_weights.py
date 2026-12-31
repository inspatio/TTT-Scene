"""Checkpoint naming conversion copied from the 8500 model training source."""

def convert_base_keys(state_dict):
    new_state_dict = {}
    for key, v in state_dict.items(): 
        key = key.replace(".cross_attn_cam.", ".__cross_attn_cam__.")
        if ".self_attn." in key:
            key = key.replace(".self_attn.", ".attn1.")
        if ".cross_attn." in key:
            key = key.replace(".cross_attn.", ".attn2.")
        key = key.replace(".__cross_attn_cam__.", ".cross_attn_cam.")
        if ".q." in key:
            key = key.replace(".q.", ".to_q.")
        if ".k." in key:
            key = key.replace(".k.", ".to_k.")
        if ".v." in key:
            key = key.replace(".v.", ".to_v.")
        if ".o." in key:
            key = key.replace(".o.", ".to_out.0.")
        if ".ffn.0." in key:
            key = key.replace(".ffn.0.", ".ffn.net.0.proj.")
        if ".ffn.2." in key:
            key = key.replace(".ffn.2.", ".ffn.net.2.")
        if "norm3" in key:
            key = key.replace(".norm3.", ".norm2.")
        if "head.modulation" in key:
            key = key.replace("head.modulation", "scale_shift_table")
        if "modulation" in key:
            key = key.replace(".modulation", ".scale_shift_table")
        if "head.head" in key:
            key = key.replace("head.head", "proj_out")
        if "time_projection.1." in key:
            key = key.replace("time_projection.1.", "condition_embedder.time_proj.")
        if "time_embedding.0." in key:
            key = key.replace("time_embedding.0.", "condition_embedder.time_embedder.linear_1.")
        if "time_embedding.2." in key:
            key = key.replace("time_embedding.2.", "condition_embedder.time_embedder.linear_2.")
        if "text_embedding.0." in key:
            key = key.replace("text_embedding.0.", "condition_embedder.text_embedder.linear_1.")
        if "text_embedding.2." in key:
            key = key.replace("text_embedding.2.", "condition_embedder.text_embedder.linear_2.")
        new_state_dict[key] = v 
    return new_state_dict
