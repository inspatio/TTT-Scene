"""Single-video persistent TTT inference with optional sequence parallelism.

Loads complete released generator weights, never training teachers or overlays.
"""
from .bootstrap import setup,ROOT
setup()
from pathlib import Path
import json,os,time,gc,hashlib
from collections.abc import Mapping
from datetime import timedelta
import torch
import torch.distributed as dist
import torch._inductor.config
from safetensors import safe_open
from .noise import Noise

def tree(value,device):
    if torch.is_tensor(value):return value.detach().to(device).clone()
    if isinstance(value,Mapping):return {k:tree(v,device) for k,v in value.items()}
    if isinstance(value,list):return [tree(v,device) for v in value]
    if isinstance(value,tuple):return tuple(tree(v,device) for v in value)
    return value

class Engine:
    def __init__(self,model='14B',weights=None,*,accelerate=False,graphs=False,tae=None,decoder="tae",noise_source=None,share_qkv_storage=False):
        if model != '14B':raise ValueError('Only TTT-Scene 14B is supported')
        self.noise_source=noise_source or ('cuda' if accelerate else 'cpu')
        self.rank=int(os.environ.get('RANK',0));self.world=int(os.environ.get('WORLD_SIZE',1));self.local=int(os.environ.get('LOCAL_RANK',0))
        if self.world not in (1,8):raise ValueError('Validated launch sizes are one or eight GPUs')
        torch.cuda.set_device(self.local);torch.set_num_threads(4);torch.set_grad_enabled(False)
        # Native TTT also compiles its scan groups; bound workers on every rank.
        torch._inductor.config.compile_threads=int(os.environ.get('TORCHINDUCTOR_COMPILE_THREADS','2'))
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        self.decoder_type=decoder;self.wan_vae=None
        self.model_size=model;self.checkpoint_id=json.loads((ROOT/'checkpoints'/model/'identity.json').read_text())['sha256'] if (ROOT/'checkpoints'/model/'identity.json').exists() and weights is None else None;self.weights=Path(weights or ROOT/'checkpoints'/model/'model.safetensors').resolve()
        if self.checkpoint_id is None:
            info=self.weights.stat();self.checkpoint_id=f'custom:{self.weights}:{info.st_size}:{info.st_mtime_ns}'
        self.config=json.loads((ROOT/'configs/14b.json').read_text())
        self.numerics='accelerated' if accelerate else 'reference'
        if not accelerate:
            import wan.tttlinear.ttt_mlp as ttt
            import wan.tttlinear.ttt_mlp_reference as reference_ttt
            ttt._run_group=reference_ttt._run_group
            ttt._read_delta_group=reference_ttt._read_delta_group
            ttt._compiled_group.cache_clear()
        self.native=self.world==1 and not accelerate
        if self.native:import utils.tttlinear_wrapper as wrapper
        else:import utils.tttlinear_wrapper_sp as wrapper
        load_started=time.perf_counter()
        if self.rank==0:print('TTT_SCENE_LOAD',self.model_size,'strict checkpoint read',flush=True)
        def load_final(module,*args,**kw):
            expected=module.state_dict();state={}
            # Followers receive every tensor from rank zero after NCCL starts.
            # Keep construction outside dist: the original wrapper has a barrier.
            if self.world>1 and self.rank!=0:
                state={k:torch.empty_like(v,device='cuda',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in expected.items()}
                module.load_state_dict(state,strict=True,assign=True)
                return {'transport':'awaiting_rank0_nccl_broadcast'}
            with safe_open(str(self.weights),framework='pt',device='cpu') as f:
                keys={k.removeprefix('model.'):k for k in f.keys()}
                if keys.keys()!=expected.keys():raise ValueError(f'Checkpoint keys differ: missing={list(expected.keys()-keys.keys())[:8]}, unexpected={list(keys.keys()-expected.keys())[:8]}')
                for k,src in keys.items():
                    value=f.get_tensor(src)
                    if value.shape!=expected[k].shape:raise ValueError(f'Invalid weight shape: {k}')
                    state[k]=value.to(torch.bfloat16) if value.is_floating_point() else value
            module.load_state_dict(state,strict=True,assign=True)
            return {'checkpoint':str(self.weights),'tensors':len(state),'missing':0,'unexpected':0}
        wrapper.assemble_initial_weights=load_final
        cfg=self.config['generator']
        self.gen=wrapper.TTTLinearDiffusionWrapper(**cfg,timestep_shift=self.config['timestep_shift']).eval().requires_grad_(False).to('cuda',torch.bfloat16)
        if self.world>1:
            dist.init_process_group('nccl',timeout=timedelta(minutes=45),device_id=torch.device('cuda',self.local))
            state=self.gen.state_dict()
            schema=[(k,list(v.shape),str(v.dtype)) for k,v in state.items()]
            digest=hashlib.sha256(json.dumps(schema).encode()).hexdigest()
            signatures=[None]*self.world
            dist.all_gather_object(signatures,digest)
            if len(set(signatures))!=1:raise ValueError('Distributed model schemas differ before weight broadcast')
            if self.rank==0:print('TTT_SCENE_LOAD',self.model_size,'broadcasting complete generator to',self.world,'GPUs',flush=True)
            for value in state.values():
                if value.is_contiguous():dist.broadcast(value,src=0)
                else:
                    contiguous=value.contiguous();dist.broadcast(contiguous,src=0);value.copy_(contiguous)
            report=[self.gen.initialization_report if self.rank==0 else None]
            dist.broadcast_object_list(report,src=0)
            self.gen.initialization_report={**report[0],'transport':'rank0_nccl_broadcast','schema_sha256':digest}
            # Release the broadcast views before repacking frozen QKV weights.
            del state
        else:
            rendezvous=ROOT/'tmp'/f'dist_{os.getpid()}'
            dist.init_process_group('gloo',init_method='file://'+str(rendezvous),rank=0,world_size=1)
        if self.rank==0:print('TTT_SCENE_LOAD',self.model_size,'weights ready in',round(time.perf_counter()-load_started,3),'seconds',flush=True)
        from utils.sequence_parallel import initialize_sp,configure_total_heads
        initialize_sp(self.world);configure_total_heads(self.gen.model.config.num_attention_heads)
        if self.native:from trainer.pastaug_self_forcing_pipeline import PastAugSelfForcingPipeline
        else:from trainer.pastaug_self_forcing_pipeline_sp import PastAugSelfForcingPipeline
        self.scheduler=self.gen.get_scheduler();ts=torch.cat([self.scheduler.timesteps.cpu(),torch.tensor([0.])])
        self.steps=ts[1000-torch.tensor(self.config['denoising_step_list'])]
        self.pipe=PastAugSelfForcingPipeline(self.steps,self.scheduler,self.gen,num_frame_per_block=3,same_step_across_blocks=True,last_step_only=True,burnin_shift_target_freqs=False)
        original_steps=self.pipe.generate_step_list
        def inference_steps(num_blocks,num_denoising_steps,device,*,sync):
            if self.noise_source=='cuda':
                return original_steps(num_blocks,num_denoising_steps,device,sync=False)
            # The released sampler always uses the last exit. Paper RNG skips
            # the original unused randint via its recorded innovation offset.
            return [num_denoising_steps-1]*num_blocks
        self.pipe.generate_step_list=inference_steps
        self.accelerated=accelerate;self.graphs=graphs;self.overlap=None
        import wan.tttlinear.attention as attn
        if accelerate:
            import flash_attn_interface
            attn.FLASH_ATTN_3_AVAILABLE=True
            from pack_qkv import install_packed_projections
            install_packed_projections(self.gen.model,share_storage=share_qkv_storage)
            from rope_cache import install_rope_cache
            install_rope_cache(self.gen.model.rope)
            from time_cache_fast import install_time_cache
            self.gen.model._context_cache_only=True;self.gen.model.blocks[-1]._context_cache_only_last=True
            install_time_cache(self.gen.model)
            from compact_time import install_compact_time
            install_compact_time(self.gen.model)
            from indexed_rope_cache import install_indexed_rope_cache
            install_indexed_rope_cache(self.gen.model)
            import utils.related_frame_selector as selector
            from fast_visibility import block_visibility_batched
            selector.block_visibility=block_visibility_batched
            torch._inductor.config.fx_graph_cache=True;torch._inductor.config.compile_threads=2;torch._dynamo.config.cache_size_limit=128
            for block in self.gen.model.blocks:
                block.forward=torch.compile(block.forward,options={'triton.cudagraphs':False,'max_autotune_gemm':False,'max_autotune_gemm_backends':'ATEN,TRITON'},fullgraph=False,dynamic=False,backend='inductor')
            if graphs:
                from context_graph_v4 import PredictionGraphs
                self.gen.model._inference_graph_runner=PredictionGraphs(self.gen.model.blocks)
            from overlap_context import ContextOverlap
            self.overlap=ContextOverlap(self.gen,self.pipe)
        from text_cache import TextCache
        self.text_cache=TextCache(self.gen.model)
        from .taehv import TAEHV
        self.tae=TAEHV(checkpoint_path=str(tae or ROOT/'checkpoints/taehv/taew2_1.pth')).to('cuda',torch.float16).eval() if self.rank==0 else None
        if decoder=='wan' and self.rank==0:
            from utils.wan_wrapper import WanVAEWrapper
            self.wan_vae=WanVAEWrapper(model_name=self.config['model_name']).eval().to('cuda',torch.bfloat16)
        for block in self.gen.model.blocks:block.attn1._reference_numerics=not accelerate
        self.report={'execution':'native' if self.native else 'sequence_parallel','numerics':self.numerics,'decoder':decoder,'model':model,'world_size':self.world,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'accelerate':accelerate,'graphs':graphs,'load':self.gen.initialization_report,'sampling_steps':self.steps.tolist()}

    def barrier(self):
        torch.cuda.synchronize();dist.barrier()

    def prepare(self,data):
        from .inputs import normalize
        data=normalize(data)
        from wan.tttlinear.scope_rt import build_scope_rt_from_batch
        from pipeline_utils import causal_chunks
        from utils.render_warper import Warper,convert_mask_video
        self.barrier();started=time.perf_counter();marks=[started]
        if 'rgb' in data and 'ref' not in data:
            if self.world>1 and self.accelerated:
                from render_distributed import render_distributed
                rendered,masks=render_distributed(data)
            elif self.rank==0:
                from pipeline_utils import render_native
                rendered,masks=render_native(data,Warper())
            self.barrier();marks.append(time.perf_counter())
            frames=int(data['frames']);lf=(frames+3)//4
            if self.rank==0:
                from constant_source import encode_constant_source
                ref=encode_constant_source(self.tae,data['rgb'],frames) if self.accelerated else causal_chunks(self.tae,data['rgb'].cuda().half()[:,None].expand(-1,frames,-1,-1,-1),True,16)
                render=causal_chunks(self.tae,rendered,True,16)
                render=torch.cat([convert_mask_video(masks).to(render.dtype),render],2).to(torch.bfloat16);ref=ref.to(torch.bfloat16)
            else:
                ref=torch.empty((1,lf,16,60,104),device='cuda',dtype=torch.bfloat16);render=torch.empty((1,lf,20,60,104),device='cuda',dtype=torch.bfloat16)
            ref=ref.contiguous();render=render.contiguous()
            if self.world>1:dist.broadcast(ref,0);dist.broadcast(render,0)
        else:
            def latent(name,channels):
                v=data[name]
                if v.shape[2]!=channels and v.shape[1]==channels:v=v.permute(0,2,1,3,4)
                if v.ndim!=5 or v.shape[0]!=1 or v.shape[2]!=channels:raise ValueError(f'Invalid {name} layout')
                return v.cuda().to(torch.bfloat16)
            ref=latent('ref',16);render=latent('render',20);lf=ref.shape[1];frames=int(data.get('frames',lf*4-3));marks.append(started)
        if lf%3:raise ValueError('Frame count must be 12*k-3 (9,21,...249,501)')
        prompt=data['prompt'].cuda().to(torch.bfloat16)
        pack_started=time.perf_counter()
        camera_cpu=build_scope_rt_from_batch({'target_extrinsics_recam':data['w2c']},lf,torch.device('cpu'),torch.float32)
        scope_rt_cpu_seconds=time.perf_counter()-pack_started
        camera=camera_cpu.cuda().to(torch.bfloat16)
        batch={'fullkv_conditions':{'image_latent':torch.cat([ref,torch.zeros_like(render)],2),'render_latent':render,'camera':camera},'fullkv_geometry':{'w2c':data['w2c'][:,::4][:,:lf].cuda(),'intrinsics':data['intrinsics'][:,::4][:,:lf].cuda(),'height':480,'width':832}}
        self.barrier();marks.append(time.perf_counter())
        return batch,prompt,{'render_seconds':marks[1]-marks[0],'encode_and_condition_seconds':marks[2]-marks[1],'scope_rt_cpu_seconds_in_condition_stage':scope_rt_cpu_seconds,'prepared_features':not ('rgb' in data and 'ref' not in data)},frames

    def generate(self,batch,prompt,*,seed=42,resume=None,snapshot=None,snapshot_block=None,input_includes_prefix=False,edit_delta=None,retrieval_plan=None,stop_block=None):
        """Snapshot is taken at a block boundary before committing the last block.
        Each rank stores its own head-sharded state; resumption checks GPU count.
        """
        from wan.tttlinear.cache_utils import FSDPOpaqueCache
        lf=batch['fullkv_conditions']['image_latent'].shape[1];start=0;saved=None
        if resume is not None:
            saved=resume if isinstance(resume,dict) else torch.load(Path(resume)/f'rank{self.rank}.pt',map_location='cpu',weights_only=True)
            if saved.get('checkpoint_id')!=self.checkpoint_id:raise ValueError('Snapshot checkpoint identity differs')
            if saved['model']!=self.model_size or saved['world_size']!=self.world:raise ValueError('Snapshot model and GPU count must match this run')
            start=int(saved['block']);prefix=start*3
            if not input_includes_prefix:
                for group in ['fullkv_conditions','fullkv_geometry']:
                    for key,value in list(batch[group].items()):
                        if torch.is_tensor(value):batch[group][key]=torch.cat([saved['prefix'][group][key].cuda(),value],1)
                lf+=prefix
            else:
                for group in ['fullkv_conditions','fullkv_geometry']:
                    for key,value in batch[group].items():
                        if torch.is_tensor(value) and not torch.equal(value[:,:prefix].cpu(),saved['prefix'][group][key]):raise ValueError(f'Snapshot input prefix differs: {key}')
        self.pipe.total_frames=lf;self.pipe.num_blocks=lf//3;self.pipe.frame_seq_length=1560
        self.text_cache.prepare(prompt)
        draws=Noise(self.noise_source,seed,lf)
        self.noise_info=draws.info
        noise=draws.initial
        if saved:
            previous=saved.get('noise_info')
            if previous is None and self.noise_source!='cuda':
                raise ValueError('Legacy snapshot: use --noise-source cuda or rebuild the snapshot')
            if previous and (previous['source']!=self.noise_source or previous['seed']!=seed):
                raise ValueError('Snapshot noise source or seed differs')
            if input_includes_prefix and previous and previous!=draws.info:
                raise ValueError('Snapshot noise recipe differs')
        if self.world>1:dist.broadcast(noise,0)
        if snapshot is not None and (snapshot_block is None or snapshot_block>=lf//3):raise ValueError('Snapshot block must precede the final generation block')
        if all(x is None for x in (resume,snapshot,edit_delta,retrieval_plan,stop_block)):
            return self.pipe.inference_with_trajectory(noise,batch,burnin_blocks=0,prompt_embeds=prompt,step_noise=draws.step)[0]
        self.pipe._initialize_kv_cache(1,torch.bfloat16,torch.device('cuda',self.local))
        # Preserve the random draw in the historical rollout even with last_step_only.
        self.pipe.generate_step_list(lf//3,len(self.steps),noise.device,sync=False)
        history=torch.zeros_like(noise)
        if saved:
            self.pipe.exact_kv_cache=[FSDPOpaqueCache(tree(c,'cuda')) for c in saved['cache']]
            history[:,:start*3]=saved['history'].cuda()
            if self.noise_source=='cuda':
                if input_includes_prefix:noise=saved['noise'].cuda()
                torch.set_rng_state(saved['rng_cpu']);torch.cuda.set_rng_state(saved['rng_cuda'])
            elif input_includes_prefix and not torch.equal(noise.cpu(),saved['noise']):
                raise ValueError('Snapshot initial noise mismatch')
            runner=getattr(self.gen.model,'_inference_graph_runner',None)
            if runner:runner.cache_epoch+=1
        cond={'prompt_embeds':prompt};active={'indices':[]}
        patch=torch.load(edit_delta,map_location='cpu',weights_only=True) if edit_delta else None
        operation=patch.get('operation','add') if isinstance(patch,dict) else 'add'
        delta=patch['value'].cuda() if isinstance(patch,dict) else patch.cuda() if patch is not None else None
        active_indices=set(patch.get('active_indices',range(delta.shape[1]))) if isinstance(patch,dict) else None
        if operation not in ['add','replace']:raise ValueError('Unknown historical edit operation')
        if delta is not None and (delta.ndim!=5 or delta.shape[0]!=1 or delta.shape[2:]!=history.shape[2:]):raise ValueError('Edit tensor must use B,T,16,60,104 layout')
        plan=json.loads(Path(retrieval_plan).read_text()) if retrieval_plan else {}
        self.retrieval_audit=[]
        def edit_hook(module,args,kw):
            if delta is not None and kw.get('cache_phase')=='context_related':
                x=kw['noisy_image_or_video'].clone()
                for slot,k in enumerate(active['indices']):
                    if 0<=k<delta.shape[1] and (active_indices is None or k in active_indices):
                        if operation=='add':x[:,slot]+=delta[:,k]
                        else:x[:,slot]=delta[:,k]
                kw['noisy_image_or_video']=x
            return args,kw
        hook=self.gen.register_forward_pre_hook(edit_hook,with_kwargs=True) if delta is not None else None
        try:
            stop=lf//3 if stop_block is None else int(stop_block)
            if not start<stop<=lf//3:raise ValueError('stop_block must follow the saved block and fit the input')
            for index in range(start,stop):
                if snapshot is not None and index==snapshot_block:
                    prefix={g:{k:(v[:,:index*3] if torch.is_tensor(v) else v) for k,v in values.items()} for g,values in batch.items() if g in ["fullkv_conditions","fullkv_geometry"]}
                    record={'schema':1,'model':self.model_size,'checkpoint_id':self.checkpoint_id,'world_size':self.world,'block':index,'cache':tree(self.pipe.exact_kv_cache,'cpu'),'history':history[:,:index*3].cpu(),'prefix':tree(prefix,'cpu'),'prompt':prompt.cpu(),'noise':noise.cpu(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state().cpu()}
                    record['noise_info']=draws.info
                    if isinstance(snapshot,dict):
                        snapshot.update(record)
                    else:
                        dest=Path(snapshot);dest.mkdir(parents=True,exist_ok=True)
                        torch.save(record,dest/f'rank{self.rank}.pt')
                        if self.rank==0:(dest/'manifest.json').write_text(json.dumps({'schema':1,'model':self.model_size,'world_size':self.world,'block':index,'rgb_prefix_frames':index*12-3,'seed':seed,'noise':draws.info},indent=2))
                selection=self.pipe._selection(batch,index,lf,noise.device)
                natural=selection.index[0].tolist() if selection is not None else []
                if str(index) in plan:
                    from utils.related_block_selector import RelatedBlockSelection
                    chosen=list(map(int,plan[str(index)]))
                    if len(chosen)>5 or len(set(chosen))!=len(chosen) or any(k<0 or k>=index*3-1 for k in chosen):raise ValueError('Recorded edit retrieval must contain at most five distinct causal historical indices')
                    selection=RelatedBlockSelection(torch.tensor([chosen],device=noise.device),torch.zeros(1,device=noise.device),torch.tensor([bool(chosen)],device=noise.device))
                active['indices']=selection.index[0].tolist() if selection is not None else []
                self.retrieval_audit.append({'block':index,'natural_indices':natural,'indices':active['indices'],'recorded_override':str(index) in plan})
                kw=self.pipe._prepare_block(index,batch,history,selection,cond,track_grad=False)
                noisy=noise[:,index*3:index*3+3]
                for j,step in enumerate(self.steps):
                    times=torch.full((1,3),int(step),device='cuda',dtype=torch.long)
                    _,pred=self.gen(noisy_image_or_video=noisy,conditional_dict=cond,timestep=times,timestep_value=int(step),**kw)
                    if j+1<len(self.steps):
                        rnd=draws.step(index,j,pred.flatten(0,1))
                        noisy=self.scheduler.add_noise(pred.flatten(0,1),rnd,self.steps[j+1]*torch.ones(3,device='cuda',dtype=torch.long)).unflatten(0,(1,3))
                history[:,index*3:index*3+3]=pred
        finally:
            if hook:hook.remove()
        return history[:,:stop*3]

    def run(self,data,output,*,seed=42,save_video=True,save_artifacts=True,video_only=False,**kw):
        from pipeline_utils import causal_chunks,write_video
        from .inputs import normalize
        data=normalize(data)
        self.scene_audit=None;self.retrieval_audit=[]
        runner=getattr(self.gen.model,'_inference_graph_runner',None)
        capture_start=len(runner.stats['captures']) if runner else 0
        output=Path(output)
        if save_artifacts:output.mkdir(parents=True,exist_ok=True)
        self.pipe.clear_kv_cache();gc.collect();torch.cuda.empty_cache()
        batch,prompt,timing,frames=self.prepare(data)
        self.barrier();begin=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if 'scene_save' in kw or 'scene_load' in kw:
                from .scene_state import generate_scene
                pred=generate_scene(self,batch,prompt,seed=seed,save=kw.pop('scene_save',None),load=kw.pop('scene_load',None),prefer_exact_revisit=kw.pop('prefer_exact_revisit',False),initial_budget=kw.pop('initial_budget',5),native_donor=kw.pop('native_donor',False))
            else:pred=self.generate(batch,prompt,seed=seed,**kw)
        self.barrier();timing['compute_seconds']=time.perf_counter()-begin;begin=time.perf_counter()
        if self.rank==0:
            if self.wan_vae is None:pixels=causal_chunks(self.tae,pred.to(torch.float16),False,12)
            else:
                with torch.autocast('cuda',dtype=torch.bfloat16):pixels=(self.wan_vae.decode_to_pixel(pred,use_cache=False).float()+1)/2
        self.barrier();timing['decode_seconds']=time.perf_counter()-begin
        timing['seconds']=sum(timing[k] for k in ['render_seconds','encode_and_condition_seconds','compute_seconds','decode_seconds']);timing['frames']=pred.shape[1]*4-3;timing['display_frames']=min(int(data.get('display_frames',data.get('source_frames',timing['frames']))),timing['frames']);timing['fps']=timing['frames']/timing['seconds']
        captures=runner.stats['captures'][capture_start:] if runner else []
        timing['new_cuda_graph_captures']=len(captures)
        timing['cuda_graph_capture_seconds_in_compute']=sum(x['seconds'] for x in captures)
        timing.update(self.report,seed=seed,scope='CPU-resident input to decoded pixels; excludes input IO, depth/caption/text preprocessing, model loading and video IO. First-use compilation/capture is included when encountered; formal benchmarks use explicit warmup runs before collecting samples.')
        timing['noise']=self.noise_info
        if not pred.isfinite().all():raise FloatingPointError('Nonfinite generated latent')
        if self.rank==0 and save_artifacts and save_video:
            write_video(pixels[:,:timing['display_frames']],output/'generated.mp4',fps=16)
        if self.rank==0 and save_artifacts and not video_only:
            torch.save(pred.cpu(),output/'latents.pt')
            if getattr(self,'retrieval_audit',None):(output/'retrieval.json').write_text(json.dumps(self.retrieval_audit,indent=2))
            if getattr(self,'scene_audit',None):(output/'scene_audit.json').write_text(json.dumps(self.scene_audit,indent=2))
            (output/'timing.json').write_text(json.dumps(timing,indent=2));print('TTT_SCENE_RESULT',json.dumps(timing),flush=True)
        if self.rank==0 and not save_artifacts:print('TTT_SCENE_RESULT',json.dumps(timing),flush=True)
        return timing

    def close(self):
        runner=getattr(self.gen.model,'_inference_graph_runner',None)
        if runner:runner.entries.clear()
        self.pipe.clear_kv_cache();gc.collect();torch.cuda.synchronize()
        if dist.is_initialized():dist.destroy_process_group()
