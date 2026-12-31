"""Export native history, import externally edited RGB, continue generation.

Edits affect retrieved target content only. Persistent TTT is never overwritten.
"""
from .bootstrap import setup,ROOT
setup()
from pathlib import Path
import argparse,json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

class Codec:
    def __init__(self,kind,model):
        self.kind=kind
        if kind=='wan':
            from utils.wan_wrapper import WanVAEWrapper
            self.model=WanVAEWrapper(model_name='Wan2.1-T2V-'+model).eval().to('cuda',torch.bfloat16)
        else:
            from .taehv import TAEHV
            self.model=TAEHV(checkpoint_path=str(ROOT/'checkpoints/taehv/taew2_1.pth')).eval().to('cuda',torch.float16)
    @torch.no_grad()
    def decode(self,latent):
        if self.kind=='wan':
            with torch.autocast('cuda',dtype=torch.bfloat16):return (self.model.decode_to_pixel(latent.cuda().to(torch.bfloat16),use_cache=False).float()+1)/2
        from pipeline_utils import causal_chunks
        return causal_chunks(self.model,latent.cuda().half(),False,12).float()
    @torch.no_grad()
    def encode(self,array,normalization='cpu_float32'):
        x=torch.from_numpy(array.copy()).permute(0,3,1,2)[None]
        if self.kind=='wan':
            if normalization=='cpu_float32':x=(x.float()/127.5-1).to(device='cuda',dtype=torch.bfloat16)
            elif normalization=='gpu_bfloat16':x=x.to(device='cuda',dtype=torch.bfloat16)/127.5-1
            else:raise ValueError('Unknown RGB normalization convention')
            with torch.autocast('cuda',dtype=torch.bfloat16):return self.model.encode_to_latent(x.permute(0,2,1,3,4))
        from pipeline_utils import causal_chunks
        return causal_chunks(self.model,x.cuda().half()/255,True,16).to(torch.bfloat16)

def export(state,output,codec,write_frames=True):
    snapshot=state if isinstance(state,dict) else torch.load(Path(state)/'rank0.pt',map_location='cpu',weights_only=True)
    output=Path(output);original=output/'original';edited=output/'edited';output.mkdir(parents=True,exist_ok=True)
    if write_frames:
        original.mkdir(exist_ok=True);edited.mkdir(exist_ok=True)
    pixels=Codec(codec,snapshot['model']).decode(snapshot['history'])
    array=(pixels[0].clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()
    np.save(output/'original_rgb.npy',array)
    for i,frame in enumerate(array if write_frames else []):
        Image.fromarray(frame).save(original/f'F{i:04d}.png')
        Image.fromarray(frame).save(edited/f'F{i:04d}.png')
    (output/'manifest.json').write_text(json.dumps({'schema':1,'model':snapshot['model'],'codec':codec,'rgb_frames':len(array),'latent_frames':snapshot['history'].shape[1],'state_block':snapshot['block'],'edited_directory':'edited','protocol':'Edit PNGs externally. Import computes a spatially masked VAE delta against original RGB; apply to retrieved history only.'},indent=2))

def import_edit(directory,output,edited=None,masks=None):
    directory=Path(directory);meta=json.loads((directory/'manifest.json').read_text());original=np.load(directory/'original_rgb.npy')
    edited_array = edited if isinstance(edited,np.ndarray) else None
    edited = directory/'edited' if edited is None or edited_array is not None else Path(edited)
    if edited_array is None and edited.is_file() and edited.suffix=='.npy':edited_array=np.load(edited,mmap_mode='r')
    masks_array=masks if isinstance(masks,np.ndarray) else np.load(masks)['mask'] if masks is not None and Path(masks).is_file() else None
    arrays=[];spatial=[]
    for i,old in enumerate(original):
        path=edited/f'F{i:04d}.png';new=edited_array[i] if edited_array is not None else np.asarray(Image.open(path).convert('RGB')) if path.exists() else old
        if new.shape!=old.shape:raise ValueError(f'Edited image shape changed: {path}')
        if masks_array is not None:mask=masks_array[i].astype(bool)
        elif masks is not None:
            maskpath=Path(masks)/f'F{i:04d}.png';mask=(np.asarray(Image.open(maskpath).convert('L'))>127) if maskpath.exists() else np.zeros(old.shape[:2],bool)
        elif (directory/'masks'/path.name).is_file():
            with Image.open(directory/'masks'/path.name) as region:
                if region.size != (old.shape[1], old.shape[0]):
                    raise ValueError(f'Edit mask size mismatch: {path.name}')
                mask=np.asarray(region.convert('L'))>127
        else:mask=np.max(np.abs(new.astype(np.int16)-old.astype(np.int16)),axis=-1)>2
        arrays.append(new);spatial.append(mask)
    array=np.stack(arrays);mask=torch.from_numpy(np.stack(spatial)).cuda().float()
    codec=Codec(meta['codec'],meta['model']);before=codec.encode(original);after=codec.encode(array)
    mask=torch.cat([mask[:1].repeat(4,1,1),mask[1:]],0)
    if mask.shape[0]!=before.shape[1]*4:raise ValueError('History RGB/latent temporal alignment differs')
    mask=mask.reshape(before.shape[1],4,480,832).amax(1)[:,None];mask=F.max_pool2d(mask,8,8);mask=F.max_pool2d(mask,3,1,1)[None]
    delta=(after-before)*mask.to(after.dtype)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);torch.save(delta.cpu(),output)
    record={'schema':1,'codec':meta['codec'],'edited_rgb_frames':[i for i,m in enumerate(spatial) if m.any()],'active_latent_frames':[i for i in range(delta.shape[1]) if bool(mask[0,i].any())],'latent_shape':list(delta.shape),'ttt_state_modified':False,'output_compositing':False,'formula':'(encode(edited RGB) - encode(original RGB)) * downsampled object mask with one latent-cell margin'}
    output.with_suffix('.json').write_text(json.dumps(record,indent=2));print('IMPORTED_EDIT',json.dumps(record),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    e=sub.add_parser('export');e.add_argument('--state',type=Path,required=True);e.add_argument('--output',type=Path,required=True);e.add_argument('--codec',choices=['wan','tae'],default='wan')
    i=sub.add_parser('import');i.add_argument('--directory',type=Path,required=True);i.add_argument('--output',type=Path,required=True);i.add_argument('--edited',type=Path);i.add_argument('--masks',type=Path)
    a=p.parse_args()
    if a.command=='export':export(a.state,a.output,a.codec)
    else:import_edit(a.directory,a.output,a.edited,a.masks)
if __name__=='__main__':main()
