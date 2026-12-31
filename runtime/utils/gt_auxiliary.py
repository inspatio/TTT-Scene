"""Early paired-GT auxiliaries; optimizer ownership stays with the trainer.

FM gets an independent RNG and a freshly rebuilt cache. GT prefix mode still
executes the ordinary prefix predictions (discarded) to preserve native main
noise draws / dtypes and FSDP forward counts. Only committed history changes.
"""
import math
import torch
import torch.distributed as dist
from .cpu_grad_accumulator import CPUGradAccumulator

MODES = ('baseline', 'gt_flow', 'gt_burnin')

def stage_ratio(k):
    if type(k) is not int or k < 1:
        raise ValueError('k is the next successful G update, starting at one')
    return 1.0 if k <= 20 else max(0.0, (40-k)/20.0)

class GTAuxiliary:
    def __init__(self, config, device, rank):
        self.options = dict(config.gt_auxiliary)
        self.mode = self.options['mode']
        if self.mode not in MODES:
            raise ValueError('Unknown GT auxiliary')
        self.device = device
        self.choice_rng = torch.Generator(device).manual_seed(int(config.seed)+914873)
        self.fm_rng = torch.Generator(device).manual_seed(int(config.seed)+172801+rank)
        self.lambda_base = self.options.get('lambda_base')
        if self.lambda_base is not None and (not math.isfinite(self.lambda_base) or self.lambda_base <= 0):
            raise ValueError('lambda_base must be positive or null for gradient calibration')
        self.calibration = None

    def prepare_policy(self, batch, completed_g, train_generator):
        k = completed_g+1
        r = stage_ratio(k)
        use_gt = False
        if self.mode == 'gt_burnin' and r > 0:
            draw = torch.zeros((), device=self.device)
            if not dist.is_initialized() or dist.get_rank() == 0:
                draw.uniform_(generator=self.choice_rng)
            if dist.is_initialized():
                dist.broadcast(draw, 0)
            use_gt = bool(draw.item() < r)
        active = bool(self.mode == 'gt_flow' and train_generator and r > 0)
        batch.update(gt_stage_k=k, gt_aux_ratio=r, use_gt_burnin=use_gt,
                     gt_fm_active=active, gt_encode_required=active or use_gt)

    def metadata(self):
        return dict(mode=self.mode, lambda_base=self.lambda_base, calibration=self.calibration,
                    protocol='G1-20 full; G21-40 linear; G41+ off',
                    calibration_global_batches=1, calibration_before_optimizer=True)

    def state_dict(self):
        return dict(mode=self.mode, options=self.options, lambda_base=self.lambda_base,
                    calibration=self.calibration, choice_rng=self.choice_rng.get_state(),
                    fm_rng=self.fm_rng.get_state())

    def load_state_dict(self, state, completed_g):
        if state['mode'] != self.mode or state['options'] != self.options:
            raise ValueError('GT auxiliary protocol changed on resume')
        self.lambda_base = state['lambda_base']; self.calibration = state['calibration']
        if self.mode == 'gt_flow' and completed_g > 0 and self.lambda_base is None:
            raise ValueError('Missing fixed lambda after G updates')
        self.choice_rng.set_state(state['choice_rng']); self.fm_rng.set_state(state['fm_rng'])

    @staticmethod
    def shard_statistics(parameters, saved, device):
        # FULL_SHARD parameters: each element counted on exactly one rank.
        sums = torch.zeros(3, dtype=torch.float64)
        for p in parameters:
            a, b = saved.get(p), p.grad
            n = p.numel()
            for start in range(0,n,1048576):
                av = a.reshape(-1)[start:start+1048576].double() if a is not None else None
                bv = b.detach().reshape(-1)[start:start+1048576].double() if b is not None else None
                if av is not None:sums[0] += av.square().sum().cpu()
                if bv is not None:sums[1] += bv.square().sum().cpu()
                if av is not None and bv is not None:sums[2] += (av*bv).sum().cpu()
        sums = sums.to(device)
        if dist.is_initialized():dist.all_reduce(sums)
        if not torch.isfinite(sums).all() or sums[0] <= 0 or sums[1] <= 0:
            raise FloatingPointError('Missing or nonfinite DMD/FM gradient')
        return sums[0].sqrt().item(), sums[1].sqrt().item(), sums[2].item()

    def combine_fm_gradient(self, trainer, batch, conditional):
        if self.mode != 'gt_flow' or batch['use_gt_burnin'] or not batch['gt_fm_active']:
            raise ValueError('FM must use the baseline generated history only')
        model = trainer.model
        if not trainer.config.generator_cpu_offload or trainer.config.generator_sharding_strategy != 'full':
            raise ValueError('This gradient merge is validated for the shared FULL_SHARD CPU-offload configuration')
        params = list(model.generator.parameters())
        saved = {p:p.grad.detach().clone() for p in params if p.grad is not None}
        model.generator.zero_grad(set_to_none=True)
        pipeline = model.inference_pipeline
        history = batch['pastaug_history']
        target = batch['gt_fm_target'].detach()
        if target.shape != batch['output'].shape or history.shape[1] != 42 or target.shape[1] != 21:
            raise ValueError('FM target is not the continuously encoded target suffix')
        pipeline.clear_kv_cache()
        pipeline._initialize_kv_cache(history.shape[0], history.dtype, history.device)
        pipeline.apply_burnin_from_batch(batch, **conditional)
        accumulator = CPUGradAccumulator(model.generator)
        total_loss = torch.zeros((),device=trainer.device)
        timesteps=[]
        for block in range(7):
            index = block+7
            kwargs = pipeline._prepare_block(index, batch, history,
                batch['pastaug_selections'][index], conditional, track_grad=block>0)
            clean = target[:,block*3:(block+1)*3]
            # Exact source AR-FM formula from vigen/rcm_pipeline_kvcache.py:
            # continuous uniform raw in [.005,.995], shift5; BF16 subtraction
            # followed by float MSE. Keep native x_t FP32 boundary before FSDP.
            noise = torch.randn(clean.shape,device=clean.device,dtype=clean.dtype,generator=self.fm_rng)
            raw = torch.rand(clean.shape[0],device=trainer.device,generator=self.fm_rng).clamp(.005,.995)
            sigma_flat = 5*raw/(1+4*raw)
            sigma = sigma_flat[:,None,None,None,None]
            noisy = (1-sigma)*clean+sigma*noise
            times = (sigma_flat*model.scheduler.num_train_timesteps)[:,None].expand(clean.shape[0],3)
            native_target = (noise-clean).float()
            flow,_ = model.generator(noisy_image_or_video=noisy,conditional_dict=conditional,timestep=times,**kwargs)
            loss = (flow.float()-native_target.float()).square().mean()/7
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GT FM loss')
            loss.backward();accumulator.collect();pipeline.detach_kv_cache()
            total_loss += loss.detach();timesteps.append(float(times[0,0]))
        accumulator.restore();pipeline.clear_kv_cache()
        dn,fn,dot = self.shard_statistics(params,saved,trainer.device)
        if self.lambda_base is None:
            self.lambda_base = float(self.options['target_gradient_ratio'])*dn/fn
            self.calibration = dict(k=batch['gt_stage_k'],dmd_grad_norm=dn,fm_grad_norm=fn,
                lambda_base=self.lambda_base,global_samples=trainer.world_size*trainer.config.batch_size,
                optimizer_steps_during_calibration=0,source='first actual G batch, before its only optimizer.step')
            if trainer.is_main_process:
                from .portable_checkpoint import atomic_json
                from pathlib import Path
                atomic_json(Path(trainer.output_path)/'fm_calibration.json',self.calibration)
        weight = self.lambda_base*batch['gt_aux_ratio']
        for p in params:
            g = p.grad
            if p in saved:
                merged = saved.pop(p)
                if g is not None:merged.add_(g,alpha=weight)
                p.grad = merged
            elif g is not None:g.mul_(weight)
        return dict(gt_fm_loss=total_loss.detach(),fm_weight=weight,fm_lambda_base=self.lambda_base,
                    dmd_grad_norm=dn,fm_grad_norm=fn,fm_scaled_grad_ratio=weight*fn/dn,
                    fm_gradient_cosine=dot/(dn*fn),fm_timesteps=timesteps,
                    fm_history_source='same detached G rollout; separately rebuilt cache')
