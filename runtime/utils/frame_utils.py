def training_latent_frames(num_pixel_frames, num_frame_per_block):
    num_pixel_frames = int(num_pixel_frames)
    num_frame_per_block = int(num_frame_per_block)
    if num_pixel_frames <= 0:
        raise ValueError(f"num_pixel_frames must be positive, got {num_pixel_frames}")
    if num_frame_per_block <= 0:
        raise ValueError(f"num_frame_per_block must be positive, got {num_frame_per_block}")

    num_latent_frames = (num_pixel_frames - 1) // 4 + 1
    if num_latent_frames % num_frame_per_block != 0:
        raise ValueError(
            f"{num_pixel_frames} pixel frames map to {num_latent_frames} latent frames, "
            f"which is not divisible by num_frame_per_block={num_frame_per_block}"
        )
    return num_latent_frames
