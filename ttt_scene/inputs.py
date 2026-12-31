"""Adapters for released prepared examples and native research caches."""
def normalize(data):
    result=dict(data)
    for canonical,original in [('ref','ref_latent'),('render','render_latent'),('prompt','prompt_embeds')]:
        if canonical not in result and original in result:result[canonical]=result[original]
    if 'padded_frames' in result:
        result['display_frames']=int(result.get('frames',result['padded_frames']))
        result['frames']=int(result['padded_frames'])
    required=['prompt','w2c','intrinsics']
    required+=['ref','render'] if 'rgb' not in result else ['frames']
    missing=[key for key in required if key not in result]
    if missing:raise ValueError(f'Missing inference conditions: {missing}')
    return result
