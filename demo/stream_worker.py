"""Persistent sequence-parallel model worker for the interactive demo."""
from ttt_scene.bootstrap import setup,ROOT
setup()
import argparse,io,os,time
from pathlib import Path
from multiprocessing.connection import Listener
import torch
import torch.distributed as dist
from ttt_scene.engine import Engine
from wan.tttlinear.scope_rt import build_scope_rt_from_batch

class StreamingSession:
    def __init__(self,engine):
        self.engine=engine
        self.index=-1

    def wire(self,value,shape,dtype):
        e=self.engine
        out=value.to(device='cuda',dtype=dtype).contiguous() if e.rank==0 else torch.empty(shape,device='cuda',dtype=dtype)
        if tuple(out.shape)!=tuple(shape):raise ValueError(f'Expected {shape}, received {out.shape}')
        if e.world>1:dist.broadcast(out,0)
        return out

    @torch.no_grad()
    def predict(self,index,data):
        e=self.engine;pipe=e.pipe
        get=lambda key:data[key] if e.rank==0 else None
        if index==0:
            self.history=self.refs=self.renders=self.poses=None
            seed=torch.tensor(data.get('seed',42) if e.rank==0 else 0,device='cuda')
            if e.world>1:dist.broadcast(seed,0)
            seed=int(seed)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            if e.rank==0:print('LIVE_SEED',seed,flush=True)
            self.initial_noise=torch.randn((1,66,16,60,104),device='cuda',dtype=torch.bfloat16)
            self.continuation_rng=torch.Generator(device='cuda').manual_seed(seed+1)
            pipe.clear_kv_cache();pipe.frame_seq_length=1560
            pipe._initialize_kv_cache(1,torch.bfloat16,torch.device('cuda',e.local))
            self.prompt=self.wire(get('prompt'),(1,512,4096),torch.bfloat16)
            e.text_cache.prepare(self.prompt)
            self.index=-1
        if index!=self.index+1:raise ValueError('Streaming blocks must be contiguous; restart with index 0')
        append=lambda old,new:new if old is None else torch.cat([old,new],1)
        ref=self.wire(get('ref'),(1,3,16,60,104),torch.bfloat16)
        render=self.wire(get('render'),(1,3,20,60,104),torch.bfloat16)
        self.poses=append(self.poses,self.wire(get('poses'),(1,9 if index==0 else 12,4,4),torch.float32))
        K=self.wire(get('K'),(3,3),torch.float32)
        self.refs=append(self.refs,torch.cat([ref,torch.zeros_like(render)],2))
        self.renders=append(self.renders,render)
        n=3*(index+1);pipe.total_frames=n
        camera=build_scope_rt_from_batch({'target_extrinsics_recam':self.poses},n,ref.device,ref.dtype)
        self.history=append(self.history,torch.zeros_like(ref))
        batch={'fullkv_conditions':{'image_latent':self.refs,'render_latent':self.renders,'camera':camera},'fullkv_geometry':{'w2c':self.poses[:,::4],'intrinsics':K.expand(1,n,3,3),'height':480,'width':832}}
        selection=pipe._selection(batch,index,n,ref.device)
        cond={'prompt_embeds':self.prompt}
        kwargs=pipe._prepare_block(index,batch,self.history,selection,cond,track_grad=False)
        noisy=self.initial_noise[:,index*3:index*3+3] if index*3<66 else torch.randn(ref.shape,device=ref.device,dtype=ref.dtype,generator=self.continuation_rng)
        if e.world>1:dist.broadcast(noisy,0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for j,step in enumerate(e.steps):
                _,pred=e.gen(noisy_image_or_video=noisy,conditional_dict=cond,timestep=torch.full((1,3),int(step),device='cuda',dtype=torch.long),timestep_value=int(step),**kwargs)
                if j+1<len(e.steps):
                    rnd=torch.randn_like(pred.flatten(0,1))
                    if e.world>1:dist.broadcast(rnd,0)
                    noisy=e.scheduler.add_noise(pred.flatten(0,1),rnd,e.steps[j+1]*torch.ones(3,device='cuda',dtype=torch.long)).unflatten(0,(1,3))
        self.history[:,-3:]=pred;self.index=index
        if not pred.isfinite().all():raise FloatingPointError('Nonfinite live prediction')
        return pred

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['14B'],default='14B');p.add_argument('--accelerate',action='store_true');p.add_argument('--prewarm',action='store_true')
    a=p.parse_args();e=Engine(a.model,accelerate=a.accelerate,graphs=a.accelerate,share_qkv_storage=a.model=='14B');session=StreamingSession(e)
    if a.prewarm:
        for index in range(8):
            data = None
            if e.rank == 0:
                data = dict(prompt=torch.zeros(1,512,4096), ref=torch.zeros(1,3,16,60,104),
                            render=torch.zeros(1,3,20,60,104), poses=torch.eye(4).repeat(1,9 if index==0 else 12,1,1),
                            K=torch.tensor([[700.,0.,416.],[0.,700.,240.],[0.,0.,1.]]))
            session.predict(index,data)
        e.barrier()
        if e.overlap:e.overlap.enabled=True
        e.pipe.clear_kv_cache()
    listener=None;conn=None
    if e.rank==0:
        listener=Listener('\0'+os.environ['LIVE_SOCKET'],family='AF_UNIX',authkey=bytes.fromhex(os.environ['LIVE_KEY']))
        print('LIVE_MODEL_READY',e.world,flush=True)
    try:
        while True:
            payload=None;index=-1
            if e.rank==0:
                if conn is None:conn=listener.accept()
                try:
                    raw=conn.recv_bytes()
                    if not raw:
                        index=-2  # Orderly shutdown; broadcast it to every rank.
                    else:
                        payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
                        index=int(payload['index'])
                        del raw
                except (EOFError,ConnectionResetError):
                    conn.close();conn=None
            op=torch.tensor(index,device='cuda')
            if e.world>1:dist.broadcast(op,0)
            index=int(op)
            if index == -2:
                break
            if index<0:continue
            started=time.perf_counter();pred=session.predict(index,payload);e.barrier()
            if e.rank==0:
                buffer=io.BytesIO();torch.save(pred.cpu(),buffer);conn.send_bytes(buffer.getvalue())
                print('LIVE_BLOCK',index,'seconds',time.perf_counter()-started,flush=True)
    finally:
        if conn:conn.close()
        if listener:listener.close()
        e.close()
    print('LIVE_MODEL_STOPPED',e.rank,flush=True)
if __name__=='__main__':main()
