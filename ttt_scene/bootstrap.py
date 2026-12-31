from pathlib import Path
import os,sys
ROOT=Path(__file__).resolve().parents[1]
def setup():
    for path in (ROOT/'runtime',ROOT/'accelerators'):
        if str(path) not in sys.path: sys.path.insert(0,str(path))
    cache=Path(os.environ.get('TTT_SCENE_CACHE',ROOT/'tmp/cache'))
    for key,name in {'TMPDIR':'tmp','TMP':'tmp','TEMP':'tmp','XDG_CACHE_HOME':'xdg','MPLCONFIGDIR':'matplotlib','CUDA_CACHE_PATH':'cuda','TORCH_HOME':'torch','TORCHINDUCTOR_CACHE_DIR':'inductor','TRITON_CACHE_DIR':'triton','HF_HOME':'huggingface','PIP_CACHE_DIR':'pip'}.items():
        value=cache/name;value.mkdir(parents=True,exist_ok=True);os.environ.setdefault(key,str(value))
    os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT),os.environ.get('PYTHONPATH','')])
    os.environ.update(USE_TF='0',TOKENIZERS_PARALLELISM='false',USE_HUB_KERNELS='NO',PYTHONDONTWRITEBYTECODE='1')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
    os.environ.setdefault('WAN_MODEL_FOLDER',str(ROOT/'checkpoints/Wan-AI'))
    return ROOT
