from .bootstrap import setup,ROOT
setup()
import argparse,json,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='TTT-Scene persistent scene inference')
    p.add_argument('--input',type=Path,required=True,help='Prepared raw RGB-D or latent feature .pt file')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=['14B'],default='14B')
    p.add_argument('--video-only',action='store_true')
    p.add_argument('--weights',type=Path)
    p.add_argument('--tae',type=Path)
    p.add_argument('--decoder',choices=['tae','wan'],default='tae')
    p.add_argument('--accelerate',action='store_true')
    p.add_argument('--graphs',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--noise-source',choices=['cpu','cuda'],help='Seeded CPU Gaussian draws by default; accelerated runs default to legacy CUDA RNG')
    p.add_argument('--warmups',type=int,default=0)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--no-video',action='store_true')
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--snapshot-block',type=int)
    p.add_argument('--resume',type=Path)
    p.add_argument('--input-includes-prefix',action='store_true')
    p.add_argument('--edit-delta',type=Path)
    p.add_argument('--stop-block',type=int,help='Exclusive end block for exact recorded continuations')
    p.add_argument('--retrieval-plan',type=Path,help='Explicit original edit experiment slot ledger')
    p.add_argument('--scene-save',type=Path)
    p.add_argument('--scene-load',type=Path)
    p.add_argument('--prefer-exact-revisit',action='store_true')
    p.add_argument('--initial-budget',type=int,default=5)
    a=p.parse_args()
    if a.graphs and not a.accelerate:p.error('--graphs requires --accelerate')
    if a.snapshot is not None and (a.snapshot_block is None or a.snapshot_block<1):p.error('--snapshot requires --snapshot-block >=1')
    if (a.edit_delta or a.snapshot or a.resume or a.scene_save or a.scene_load or a.retrieval_plan) and a.accelerate:p.error('Stateful edit/shared workflows currently require eager mode; omit --accelerate')
    if a.edit_delta and not a.resume:p.error('--edit-delta requires --resume')
    if (a.scene_save or a.scene_load) and (a.snapshot or a.resume or a.edit_delta):p.error('Scene handoff and exact continuation snapshots are separate workflows')
    import torch
    from .engine import Engine
    data=torch.load(a.input,map_location='cpu',weights_only=True)
    engine=Engine(a.model,a.weights,accelerate=a.accelerate,graphs=a.graphs,tae=a.tae,decoder=a.decoder,noise_source=a.noise_source)
    options=dict(seed=a.seed,save_video=not a.no_video,snapshot=a.snapshot,snapshot_block=a.snapshot_block,resume=a.resume,input_includes_prefix=a.input_includes_prefix,edit_delta=a.edit_delta,retrieval_plan=a.retrieval_plan,stop_block=a.stop_block)
    if a.scene_save or a.scene_load:
        options={k:v for k,v in options.items() if k in ['seed','save_video']}
        options.update(scene_save=a.scene_save,scene_load=a.scene_load,prefer_exact_revisit=a.prefer_exact_revisit,initial_budget=a.initial_budget)
    options['video_only']=a.video_only
    rows=[]
    try:
        for i in range(a.warmups):engine.run(data,a.output/'warmup'/str(i),seed=a.seed,save_video=False)
        if engine.overlap:engine.overlap.enabled=True
        for i in range(a.repeats):
            row=engine.run(data,a.output/(f'repeat{i}' if a.repeats>1 else ''),**options);rows.append(row)
            if engine.rank==0 and not a.video_only:(a.output/'summary.json').write_text(json.dumps({'runs':rows,'mean_seconds':sum(x['seconds'] for x in rows)/len(rows),'fps_from_mean_time':rows[0]['frames']/(sum(x['seconds'] for x in rows)/len(rows))},indent=2))
    finally:engine.close()
if __name__=='__main__':main()
