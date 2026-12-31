"""Exact-topology continuation of both streams and the legacy G-first 5F/1G schedule."""
import os
from omegaconf import OmegaConf
from pathlib import Path
import torch
import torch.distributed as dist
from .portable_checkpoint import (atomic_json, save_optimizer, load_optimizer,
    rng_state, restore_rng, reseed, read_manifest)


def modules(trainer):
    entries=[('generator',trainer.model.generator,trainer.generator_optimizer),
             ('critic',trainer.model.fake_score,trainer.critic_optimizer)]
    if trainer.model.fake_score_t2v is not None:
        entries.append(('critic_t2v',trainer.model.fake_score_t2v,trainer.critic_t2v_optimizer))
    return entries


def save_training(trainer, directory):
    path=Path(directory)
    for name,model,optimizer in modules(trainer):
        trainer.main_print(f'[checkpoint step={trainer.step}] saving {name} optimizer via CPU/Gloo')
        save_optimizer(model,optimizer,path/(name+'-optimizer'))
        trainer.main_print(f'[checkpoint step={trainer.step}] saved {name} optimizer')
    cursors={name:dict(epoch=it.epoch,batch_index=it.batch_index,
                      batches_per_epoch=it.batches_per_epoch)
             for name,it in [('video',trainer.dataloader),('t2v',trainer.t2v_dataloader)]
             if it is not None}
    state=dict(gt_auxiliary=trainer.gt_auxiliary.state_dict(),rng=rng_state(),cursors=cursors,schedule=trainer.schedule.state_dict(),
        loader_rng={name:it.dataloader.generator.get_state() for name,it in [('video',trainer.dataloader),('t2v',trainer.t2v_dataloader)]},
        render=trainer.random_render_generator.get_state(),choice=trainer.random_choice_generator.get_state())
    target=path/f'rank-{trainer.rank:05d}.pt'
    torch.save(state,str(target)+'.tmp');os.replace(str(target)+'.tmp',target)
    dist.barrier()
    if trainer.is_main_process:
        atomic_json(path/'portable.json',dict(format=1,step=trainer.step,world_size=trainer.world_size,
            teacher=trainer.config.real_score.ckpt_path,
            fake_initialization=trainer.config.fake_score.ckpt_path,
            base_checkpoint=trainer.config.generator.base_checkpoint,
            schedule=trainer.schedule.state_dict(), run_protocol=trainer.config.run_protocol,
            source_identity=trainer.config.source_identity,
            data_protocol_sha256=trainer.config.data_protocol_sha256,
            t2v_real=OmegaConf.to_container(trainer.config.real_score_t2v),t2v_fake=OmegaConf.to_container(trainer.config.fake_score_t2v),variant=trainer.config.run_variant,gt_auxiliary=trainer.gt_auxiliary.metadata(),initialization=trainer.config.generator.init_checkpoint,
            recovery_source=trainer.resume_checkpoint_dir if getattr(trainer.config,'resume_weights_only',False) else None,
            data_error_recovery=OmegaConf.to_container(trainer.config.data_error_recovery)
                if getattr(trainer.config,'data_error_recovery',None) else None))
        (path/'complete').write_text(f'step={trainer.step}\n')
        trainer.main_print(f'[checkpoint step={trainer.step}] complete: {path}')
    dist.barrier()


def restore_training(trainer):
    path=Path(trainer.resume_checkpoint_dir); manifest=read_manifest(path)
    from utils.update_schedule import UpdateSchedule, manifest_step
    trainer.step = manifest_step(manifest)
    trainer.schedule = UpdateSchedule.restore(manifest['schedule'], trainer.step)
    for key in ('run_protocol', 'data_protocol_sha256','source_identity'):
        if manifest.get(key) != trainer.config[key]:
            raise ValueError('Full resume protocol mismatch: ' + key)
    current_policy = (OmegaConf.to_container(trainer.config.data_error_recovery)
                      if getattr(trainer.config, 'data_error_recovery', None) else None)
    previous_policy = manifest.get('data_error_recovery')
    if previous_policy is not None and previous_policy != current_policy:
        raise ValueError('Full resume data recovery policy mismatch')
    if previous_policy is None and current_policy is not None:
        trainer.main_print('[resume] legacy checkpoint: enabling recorded UE missing-depth '
                           'global-batch recovery; original data manifests remain unchanged')
    if manifest.get('variant') != trainer.config.run_variant:
        raise ValueError('Cannot resume another LR variant')
    if manifest['world_size'] != trainer.world_size or trainer.world_size != 24:
        raise ValueError('Exact full resume requires the original 24 ranks')
    if manifest.get('fake_initialization')!=trainer.config.fake_score.ckpt_path:
        raise ValueError('Resume fake initialization mismatch')
    if manifest['teacher']!=trainer.config.real_score.ckpt_path:
        raise ValueError('DMD resume requires the original teacher checkpoint')
    if manifest['base_checkpoint']!=trainer.config.generator.base_checkpoint:
        raise ValueError('DMD frozen base mismatch')
    for role in ('real','fake'):
        if manifest.get('t2v_'+role) != OmegaConf.to_container(trainer.config[role+'_score_t2v']):
            raise ValueError('T2V initialization changed on resume')
    for name,model,optimizer in modules(trainer):
        trainer.main_print(f'[resume step={trainer.step}] restoring {name} optimizer via CPU/Gloo')
        load_optimizer(model,optimizer,path/(name+'-optimizer'))
        trainer.main_print(f'[resume step={trainer.step}] restored {name} optimizer')
    same=manifest['world_size']==trainer.world_size
    state=torch.load(path/f'rank-{trainer.rank if same else 0:05d}.pt',map_location='cpu',weights_only=False)
    if state['schedule'] != trainer.schedule.state_dict():
        raise ValueError('Rank/manifest schedule mismatch')
    trainer.gt_auxiliary.load_state_dict(state['gt_auxiliary'], trainer.schedule.generator_updates)
    if manifest.get('initialization') != trainer.config.generator.init_checkpoint:
        raise ValueError('Initialization identity changed across resume')
    for name,it in [('video',trainer.dataloader),('t2v',trainer.t2v_dataloader)]:
        if it is None:continue
        it.dataloader.generator.set_state(state['loader_rng'][name])
        cursor=state['cursors'][name]
        if cursor['batches_per_epoch'] != it.batches_per_epoch:
            raise ValueError('Dataset/sampler length changed on resume: '+name)
        consumed=cursor['epoch']*cursor['batches_per_epoch']+cursor['batch_index']
        if not same:consumed=consumed*manifest['world_size']//trainer.world_size
        it._shutdown_iterator()
        it.epoch,it.batch_index=divmod(consumed,it.batches_per_epoch)
    if same:
        restore_rng(state['rng'])
        trainer.random_render_generator.set_state(state['render'])
        trainer.random_choice_generator.set_state(state['choice'])
    else:
        reseed(trainer.config.seed,trainer.step,trainer.rank)
        trainer.random_render_generator.manual_seed(trainer.config.seed+trainer.step*100003+trainer.rank)
        trainer.random_choice_generator.manual_seed(trainer.config.seed+trainer.step*100003+trainer.rank+7919)
    trainer.main_print(f'Restored all optimizers; world_size {manifest["world_size"]} -> {trainer.world_size}')
