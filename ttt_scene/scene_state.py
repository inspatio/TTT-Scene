"""Reusable scene memory: TTT state plus a causal RGB-latent/camera bank.

The first frame of B/C reinitializes reference/recent KV and retains TTT and
all A history. B and C load separate copies, then grow independent banks.
"""
from pathlib import Path
import hashlib,json
import torch
from .engine import tree

def state_digest(state):
    h=hashlib.sha256()
    for row in state:
        for key in sorted(row):
            h.update(key.encode());h.update(hashlib.sha256(row[key].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).digest())
    return h.hexdigest()

def generate_scene(engine,batch,prompt,*,seed=42,load=None,save=None,prefer_exact_revisit=False,initial_budget=5,label=None,native_donor=False):
    from utils.related_block_selector import _current_frustum_points_world,clear_related_cache
    from utils.related_block_union import block_visibility
    from utils.related_frame_selector import greedy_select_masks
    label=label or ('branch' if load else 'A')
    pipe=engine.pipe;gen=engine.gen;dev=prompt.device;dt=torch.bfloat16
    conditions=batch['fullkv_conditions'];reference=conditions['image_latent'];render=conditions['render_latent'];camera=conditions['camera'];poses=batch['fullkv_geometry']['w2c'];K=batch['fullkv_geometry']['intrinsics'];lf=reference.shape[1]
    pipe.frame_seq_length=1560;pipe._initialize_kv_cache(1,dt,dev);cache=pipe.exact_kv_cache
    def capture():return [{key:row[key].detach().float().cpu().clone() for key in block.attn1.state_names} for row,block in zip(cache,gen.model.blocks)]
    bank={key:None for key in ['latent','render','w2c','K']};sources=[];base=0;inherited=None
    if load:
        manifest=json.loads((Path(load)/'manifest.json').read_text())
        if manifest.get('checkpoint_id')!=engine.checkpoint_id:raise ValueError('Scene checkpoint identity differs')
        if manifest['model']!=engine.model_size or manifest['world_size']!=engine.world:raise ValueError('Scene memory model/GPU layout mismatch')
        snap=torch.load(Path(load)/f'rank{engine.rank}.pt',map_location='cpu',weights_only=True)
        inherited=state_digest(snap['state'])
        for saved,row,block in zip(snap['state'],cache,gen.model.blocks):
            if set(saved)!=set(block.attn1.state_names):raise ValueError('TTT state schema changed')
            row.update(tree(saved,dev));row['_ttt_initialized']=True
        bank={key:value.to(device=dev,dtype=dt if key in ['latent','render'] else torch.float32) for key,value in snap['bank'].items()};sources=list(snap['sources']);base=bank['latent'].shape[1]
    engine.text_cache.prepare(prompt)
    def select(index):
        start=index*3
        if not sources:return [],0.,[]
        with torch.autocast('cuda',enabled=False):
            points=_current_frustum_points_world(poses[0].float(),K[0].float(),index,3,480,832,.1,8.,4096)
            eligible=list(range(len(sources)-(1 if start else 0)))
            if not eligible:return [],0.,[]
            candidates=block_visibility(points,bank['w2c'][0,eligible].float(),bank['K'][0,eligible].float(),480,832,.1,8.)
            anchor=block_visibility(points,poses[0,start-1:start].float(),K[0,start-1:start].float(),480,832,.1,8.)[0] if start else torch.zeros_like(candidates[0])
            earlier=block_visibility(points,poses[0,start:start+2].float(),K[0,start:start+2].float(),480,832,.1,8.)
            prior=torch.cat([anchor[None],earlier],0);chronological=torch.arange(3,device=dev)[:,None]<=torch.arange(3,device=dev)[None,:];frontier=~(prior&chronological.unsqueeze(-1)).any(0)
            budget=initial_budget if load and not index else 5;exact=[]
            if load and index and prefer_exact_revisit:
                for j in range(start,start+3):
                    if j<base and torch.equal(bank['w2c'][0,j],poses[0,j]) and torch.equal(bank['K'][0,j],K[0,j]):exact.append(j)
            if exact:
                mask=anchor|candidates[exact].any(0);rest=[i for i in eligible if i not in exact]
                chosen,coverage,details=greedy_select_masks(mask,candidates[rest],frontier,rest,budget=max(0,budget-len(exact)));chosen=exact+chosen
            else:chosen,coverage,details=greedy_select_masks(anchor,candidates,frontier,eligible,budget=budget)
        return sorted(chosen),float(coverage.float().mean()),details
    from .noise import Noise
    native_rollout=bool(native_donor and not load)
    draws=Noise(engine.noise_source,seed,lf,mode='native' if native_rollout else 'scene',device=dev)
    engine.noise_info=draws.info
    noise=draws.initial;out=torch.zeros_like(noise);cond={'prompt_embeds':prompt};calls=[]
    if native_rollout:
        out=pipe.inference_with_trajectory(noise,batch,prompt_embeds=prompt,step_noise=draws.step)[0]
        cache=pipe.exact_kv_cache
        bank={'latent':out.detach().clone(),'render':render.clone(),'w2c':poses.clone(),'K':K.clone()}
        sources=[{'exploration':label,'latent':i,'global_latent':i} for i in range(lf)]
        for index,selection in enumerate(batch['pastaug_selections']):
            ids=selection.index[0].tolist() if selection is not None else []
            calls.append({'block':index,'offset':index*3,'bank_size_before':index*3,'bank_size_after':index*3+3,'selected_bank_ids':ids,'selected_sources':[sources[i] for i in ids],'native_training_inference_api':True})
    for index in range(0 if native_rollout else lf//3):
        start=index*3;stop=start+3;offset=base+start;clear_related_cache(cache)
        common=dict(conditional_dict=cond,timestep=torch.zeros((1,3),device=dev,dtype=torch.long),cache=cache,freqs_offset=offset,has_reference=True,cache_tokens=0)
        if index:gen(noisy_image_or_video=out[:,start-3:start].detach().clone(),reference_latent_input=reference[:,start:stop],cam_emb=None,cache_phase='context',**common)
        else:gen(noisy_image_or_video=reference[:,:3],cache_phase='context_ref',**common)
        ids,coverage,details=select(index)
        if ids:
            gen(noisy_image_or_video=bank['latent'][:,ids],conditional_dict=cond,timestep=torch.zeros((1,len(ids)),device=dev,dtype=torch.long),cache=cache,cache_phase='context_related',cache_tokens=0,render_latent_input=bank['render'][:,ids],cam_emb=None,freqs_offset=offset,has_reference=True)
        noisy=noise[:,start:stop]
        for j,step in enumerate(engine.steps):
            _,pred=gen(noisy_image_or_video=noisy,conditional_dict=cond,timestep=torch.full((1,3),int(step),device=dev,dtype=torch.long),cache=cache,cache_phase='predict',cache_tokens=1560*3 if index else 0,render_latent_input=render[:,start:stop],cam_emb=camera[:,start:stop],freqs_offset=offset,has_reference=True,timestep_value=int(step))
            if j+1<len(engine.steps):noisy=engine.scheduler.add_noise(pred.flatten(0,1),draws.step(index,j,pred.flatten(0,1)),engine.steps[j+1]*torch.ones(3,device=dev,dtype=torch.long)).unflatten(0,(1,3))
        out[:,start:stop]=pred
        record={'block':index,'offset':offset,'bank_size_before':len(sources),'selected_bank_ids':ids,'selected_sources':[sources[i] for i in ids],'coverage':coverage}
        for key,value in dict(latent=pred.detach().clone(),render=render[:,start:stop],w2c=poses[:,start:stop],K=K[:,start:stop]).items():bank[key]=value.clone() if bank[key] is None else torch.cat([bank[key],value],1)
        sources.extend({'exploration':label,'latent':i,'global_latent':base+i} for i in range(start,stop));record['bank_size_after']=len(sources);calls.append(record)
    clear_related_cache(cache)
    gen(noisy_image_or_video=out[:,-3:].detach().clone(),reference_latent_input=reference[:,-3:],conditional_dict=cond,timestep=torch.zeros((1,3),device=dev,dtype=torch.long),cache=cache,cache_phase='context',cache_tokens=0,cam_emb=None,freqs_offset=base+lf,has_reference=True,timestep_value=0)
    final=capture();final_hash=state_digest(final)
    if save:
        dest=Path(save);dest.mkdir(parents=True,exist_ok=True);torch.save({'state':final,'bank':tree(bank,'cpu'),'sources':sources},dest/f'rank{engine.rank}.pt')
        if engine.rank==0:(dest/'manifest.json').write_text(json.dumps({'schema':1,'kind':'scene','checkpoint_id':engine.checkpoint_id,'model':engine.model_size,'world_size':engine.world,'latent_positions':base+lf,'after_final_clean_commit':True,'inherit_recent_kv':False,'seed':seed,'state_sha256_rank0':final_hash},indent=2))
    engine.scene_audit={'inherited_state_sha256':inherited,'final_state_sha256':final_hash,'bank_size':len(sources),'independent_copy':True,'inherit_recent_kv':False,'final_clean_commit':True,'prefer_exact_revisit':prefer_exact_revisit,'initial_budget':initial_budget,'native_donor':native_rollout,'calls':calls}
    return out
