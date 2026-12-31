"""Seeded Gaussian initialization and per-step re-noising."""
import torch

FRAME = (16, 60, 104)


class Noise:
    """Index innovations by absolute block, including on snapshot resume."""
    def __init__(self, source, seed, frames, *, mode='native', device='cuda'):
        if frames <= 0 or frames % 3:
            raise ValueError('Noise must cover complete 3-latent blocks')
        self.info = {'source': source, 'seed': seed, 'frames': frames, 'mode': mode}
        shape = (1, frames, *FRAME)
        if source == 'cuda':
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            self.initial = torch.randn(shape, device=device, dtype=torch.bfloat16)
            self.increments = None
            return
        if source == 'cpu':
            generator = torch.Generator(device='cpu').manual_seed(seed)
            initial = torch.randn(shape, device='cpu', dtype=torch.bfloat16, generator=generator)
            increments = torch.randn((frames, 3, *FRAME), device='cpu', dtype=torch.bfloat16,
                                     generator=generator)
        else:
            raise ValueError(f'Unknown noise source: {source}')
        if initial.shape != shape or increments.shape != (frames, 3, *FRAME):
            raise ValueError('Invalid noise dimensions')
        self.initial = initial.to(device)
        self.increments = increments.to(device)

    def step(self, block, step, like):
        if self.increments is None:
            return torch.randn_like(like)
        if not 0 <= step < 3 or not 0 <= block < self.info['frames'] // 3:
            raise ValueError('Noise replay requires four sampling steps per block')
        value = self.increments[3 * block + step]
        if value.shape != like.shape:
            raise ValueError('Re-noising shape differs from prediction')
        return value.to(like)
