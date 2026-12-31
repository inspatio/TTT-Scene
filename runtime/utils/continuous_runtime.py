"""Small auditable records for the continuous, single-pool conditional run."""
import datetime, json, os, shutil, time
from pathlib import Path
import torch
import torch.distributed as dist
from .portable_checkpoint import atomic_json


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def audit_start(t):
    c=t.config
    if t.world_size != 24 or int(c.dfake_gen_update_ratio)!=5 or c.max_steps!=-1:
        raise ValueError('Expected 24 ranks, legacy G-first 5:1 and unlimited steps')
    if t.model.fake_score_t2v is None or t.t2v_dataloader is None or t.t2v_ratio!=0.25:
        raise ValueError('Expected native Wan T2V at 25% independently per update')
    if c.resume_weights_only or c.generator_inference_gpu_cache:
        raise ValueError('Weights-only resume / stale inference parameter cache is forbidden')
    t.schedule.validate(t.step)
    rows={}
    for name,m,opt,lr in [('generator',t.model.generator,t.generator_optimizer,float(c.lr)),
                           ('critic',t.model.fake_score,t.critic_optimizer,float(c.lr_critic)),
                           ('critic_t2v',t.model.fake_score_t2v,t.critic_t2v_optimizer,float(c.lr_critic))]:
        # Set actual LR only AFTER optimizer restoration.
        for group in opt.param_groups:group['lr']=lr
        steps=[int(s['step'].item()) for s in opt.state.values() if 'step' in s]
        if not t.resume_checkpoint_dir and steps:
            raise ValueError('Fresh ViGen initialization must have fresh Adam states')
        rows[name]=dict(param_groups=[{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups],
             parameter_dtypes=sorted({str(p.dtype) for p in m.parameters()}),
             moment_dtypes=sorted({str(s[k].dtype) for s in opt.state.values() for k in ('exp_avg','exp_avg_sq') if k in s}),
             adam_step_range=[min(steps),max(steps)] if steps else None)
    record=dict(rank=t.rank,world_size=t.world_size,step=t.step,schedule=t.schedule.state_dict(),
                optimizers=rows,gt_auxiliary=t.gt_auxiliary.metadata(),initialization=c.generator.init_checkpoint,teacher=c.real_score.ckpt_path,fake_initialization=c.fake_score.ckpt_path,checkpoint_interval=c.checkpoint_interval,run_protocol=c.run_protocol,data_protocol_sha256=c.data_protocol_sha256,
                actual_data_protocol=t.dataloader.dataloader.dataset.identity,
                effective_global_batch=t.world_size*int(c.batch_size),
                actual_pool_size=len(t.dataloader.dataloader.dataset),resume=t.resume_checkpoint_dir,time=now())
    atomic_json(Path(t.output_path)/f'start_audit_rank{t.rank:02d}.json',record)
    dist.barrier()
    if t.is_main_process:
        atomic_json(Path(t.output_path)/'progress.json',dict(phase='initialized',**record))
        t.main_print('[continuous] initialized '+json.dumps(record))
        render_progress(t, dict(phase='initialized',**record))


def plain(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def record_update(t,batch,is_g,logs,start,fetch,optimizer):
    key='generator_loss' if is_g else 'critic_loss'
    row=dict(rank=t.rank,step=t.step,kind='G' if is_g else 'F',schedule=t.schedule.state_dict(),
             loss=float(logs[key].mean()),grad_norm=float(logs['grad_norm']),
             g_lr=t.generator_optimizer.param_groups[0]['lr'],cycle_branch=batch['cycle_branch'],sampling_branch=plain(batch.get('sampling_branch','t2v')),
             fake_lr=(t.critic_t2v_optimizer if batch['cycle_branch']=='t2v' else t.critic_optimizer).param_groups[0]['lr'],
             auxiliary={k:plain(v) for k,v in batch.items() if k in ('gt_stage_k','gt_aux_ratio','use_gt_burnin','gt_fm_active','burnin_blocks','burnin_prefix_source')},
             fm={k:plain(v) for k,v in logs.items() if k.startswith(('fm_', 'dmd_grad_', 'gt_fm_'))},
             elapsed_seconds=time.monotonic()-start,fetch_seconds=fetch,optimizer_seconds=optimizer,
             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
             data={k:plain(v) for k,v in batch.items() if k.startswith(('data_', 'h3_')) or k in ('has_target_gt','target_is_pseudo_gt','target_rgb_status','augmentation_kind','revisit_augmented')},time=now())
    rows=[None]*t.world_size;dist.all_gather_object(rows,row)
    if any(r['schedule']!=row['schedule'] or r['step']!=t.step for r in rows):
        raise RuntimeError('Ranks disagree on committed optimizer updates')
    if t.is_main_process:
        path=Path(t.output_path)
        with (path/'updates.jsonl').open('a') as f:f.write(json.dumps(rows)+'\n');f.flush()
        evidence='G'+str(t.schedule.generator_updates) if is_g else 'F'+str(t.schedule.fake_updates)
        status=dict(phase='training',step=t.step,**t.schedule.state_dict(),last_success_time=now(),
                    last_update=evidence,last_cycle_branch=batch['cycle_branch'],elapsed_seconds_max=max(r['elapsed_seconds'] for r in rows),
                    data_protocol_sha256=t.config.data_protocol_sha256)
        atomic_json(path/'progress.json',status)
        t.main_print(f'[committed] public_step={t.step} {evidence} fake={t.schedule.fake_updates} G={t.schedule.generator_updates} since_G={t.schedule.fake_updates_since_last_g}')
        if t.step==6:
            atomic_json(path/'first_cycle_complete.json',dict(sequence=['G1']+[f'F{i}' for i in range(1,6)],
                        actual_counter_evidence='updates.jsonl public steps 1..6',**status))
        render_progress(t,status)


def render_progress(t,status):
    import html
    root=Path(t.output_path)
    links='<a href="fixed_trajectory_probe/index.html">原失败场景：gen / real / fake 可视化（step0 / 每50步 / G17、20、40）</a>'
    text=html.escape(json.dumps(status,ensure_ascii=False,indent=2))
    document=f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>MixedA G → 5F 训练进度</title><style>body{{font:17px/1.7 system-ui;max-width:1100px;margin:35px auto;padding:20px}}pre{{background:#eef3f6;padding:20px;white-space:pre-wrap}}</style><h1>MixedA 1 G → 5 fake（每步独立选分支） · {html.escape(str(t.config.run_variant))}</h1><p>ViGen4000 · 条件teacher/fake step2000 · mixedA 75% / T2V 25% · 81帧零burn-in · 三机24卡。页面每60秒刷新。</p>{links}<pre>{text}</pre><p><a href="updates.jsonl">实际更新记录</a> · <a href="progress.json">最新状态</a> · <a href="data_protocol.json">固定数据协议</a></p>'
    temp=root/'index.html.tmp';temp.write_text(document);os.replace(temp,root/'index.html')


def retain_checkpoints(output,keep,current):
    """Retain every checkpoint; legacy finite keep values are rejected."""
    if int(keep) != -1 or Path(current).resolve().parent != Path(output).resolve():
        raise ValueError('This experiment requires checkpoint_keep_last=-1 (retain all)')
