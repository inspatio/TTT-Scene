import os,io,time,json
from multiprocessing.connection import Client
import torch

def init_backend(config,device,seed,precomputed_paths):
    sock=Client('\0'+os.environ['LIVE_SOCKET'],family='AF_UNIX',authkey=bytes.fromhex(os.environ['LIVE_KEY']))
    cond={p:{'text_embeddings':torch.load(f,weights_only=True,map_location='cpu')['text_embeddings']} for p,f in precomputed_paths.items()}
    return sock,lambda:None,None,cond

def generate(sock,ref,render,mask,segment,cond,last,rng,reset):
    stamps=[time.perf_counter()]
    # Convert original world-space camera-to-world to source-relative world-to-camera.
    c2w=torch.stack([f['camera_pose'] for f in segment.frame_metadata]).float()
    poses=torch.linalg.inv(c2w) @ segment.live_source_c2w.float().cpu()
    payload=dict(index=segment.segment_id,ref=ref.cpu(),render=torch.cat([mask*2-1,render],2).cpu(),poses=poses[None],K=segment.live_K.cpu())
    del segment.live_K,segment.live_source_c2w
    if segment.segment_id==0:
        from pathlib import Path
        payload['prompt']=cond['prompt_embeds'].cpu()
        info=Path(segment.scene_folder)/'scene.json'
        payload['seed']=int(json.loads(info.read_text()).get('seed',42)) if info.is_file() else 42
    stamps.append(time.perf_counter())
    b=io.BytesIO();torch.save(payload,b);stamps.append(time.perf_counter());sock.send_bytes(b.getvalue());stamps.append(time.perf_counter())
    raw=sock.recv_bytes();stamps.append(time.perf_counter())
    out=torch.load(io.BytesIO(raw),weights_only=True).to(ref.device);stamps.append(time.perf_counter())
    print('IPC_PROFILE',segment.segment_id,json.dumps(dict(zip(['prepare','serialize','send','wait_receive','deserialize_upload'],[round((b-a)*1000,3) for a,b in zip(stamps,stamps[1:])]))),flush=True)
    return out,None
