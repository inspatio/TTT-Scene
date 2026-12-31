"""Runtime-only memory/compute choices. No parameters or training rules change."""


def configure_checkpointing(config, generator, critic, critic_t2v=None):
    legacy = bool(getattr(config, 'gradient_checkpointing', False))
    settings = {}
    for role, modules in [('generator', [generator]), ('critic', [critic, critic_t2v])]:
        enabled = bool(getattr(config, role + '_gradient_checkpointing', legacy))
        every = int(getattr(config, role + '_checkpoint_every_n', 1))
        if every < 1:
            raise ValueError(role + '_checkpoint_every_n must be >= 1')
        settings[role + '_gradient_checkpointing'] = enabled
        settings[role + '_checkpoint_every_n'] = every
        for wrapper in modules:
            if wrapper is None:
                continue
            if enabled:
                wrapper.enable_gradient_checkpointing()
            wrapper.model.gradient_checkpointing_every_n = every
    enabled = bool(getattr(config, 'ttt_gradient_checkpointing', True))
    for block in generator.model.blocks:
        block.attn1.ttt_gradient_checkpointing = enabled
    settings['ttt_gradient_checkpointing'] = enabled
    return settings
