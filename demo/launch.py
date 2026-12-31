"""Launch the persistent model worker and original interactive web interface."""
from ttt_scene.bootstrap import setup,ROOT
setup()
import argparse,json,os,secrets,signal,socket,subprocess,sys,time
from pathlib import Path

def seed_reductions(cache):
    # Inductor keys include the generated kernel and PyTorch build. Inductor
    # also checks configs_hash before using a recorded candidate.
    import re, hashlib
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    content = (ROOT / 'configs/live_reductions.json').read_bytes()
    table = json.loads(content)
    cache = cache / ('live-' + hashlib.sha256(content).hexdigest()[:16])
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as work:
        def store(key):
            row = table[key]
            if not re.fullmatch(r'[a-z2-7]{2}/[a-f0-9]{64}\.best_config', key):
                raise ValueError(f'Invalid kernel key: {key}')
            dest = cache / key
            payload = json.dumps(row)
            if dest.is_file() and dest.read_text() == payload:
                return
            dest.parent.mkdir(exist_ok=True)
            pending = Path(work) / dest.name
            pending.write_text(payload)
            pending.replace(dest)
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(store, table))
    return cache

def check_acceleration(cards, parser):
    import torch
    fallback = f"Run without --accelerate, e.g. bash run_example.sh live --gpus {cards[0]}."
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(cards)
    if torch.cuda.device_count() != len(cards):
        parser.error('Some selected CUDA devices are unavailable. Check --gpus. ' + fallback)
    for index, card in enumerate(cards):
        major, minor = torch.cuda.get_device_capability(index)
        if (major, minor) != (9, 0):
            parser.error(f'--accelerate requires Hopper (SM90) and FlashAttention-3. '
                         f'GPU {card}: {torch.cuda.get_device_name(index)} (SM{major}{minor}). '+fallback)
    try:
        from flash_attn_interface import flash_attn_func
    except (ImportError, OSError, RuntimeError) as exc:
        parser.error(f'FlashAttention-3 could not load: {exc}. See README: FlashAttention-3. '+fallback)

def check_prewarm_memory(cards, parser):
    # Use a conservative floor below the previous 14B graph footprint, even
    # after deducting the duplicate BF16 projection storage. This is not a peak estimate.
    if not all(c.isdecimal() for c in cards):
        return
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
                                 '--format=csv,noheader,nounits'], check=True,
                                text=True, capture_output=True, timeout=10)
        free = {int(i): int(m) for i, m in (row.split(',') for row in result.stdout.splitlines())}
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    low = [f'{c}: {free[int(c)] / 1024:.1f} GiB' for c in cards
           if int(c) in free and free[int(c)] < 50 * 1024]
    if low:
        parser.error('14B accelerated prewarm: less than 50 GiB free on GPU(s) ' +
                     ', '.join(low) + '. Retry with eight idle GPUs. No weights loaded.')

def stop_children(children):
    # Let Uvicorn drain its own queues while the model is still available.
    for index in reversed(range(len(children))):
        child = children[index]
        if child.poll() is not None:
            continue
        if index == 0 and len(children) > 1 and children[1].returncode == 0:
            # torchrun can take more than 15s to reap workers on shared storage.
            try:
                child.wait(timeout=60)
                continue
            except subprocess.TimeoutExpired:
                print('Model shutdown timed out; terminating the process group',flush=True)
        try:
            if index == 1:
                child.send_signal(signal.SIGINT)
            else:
                os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            child.wait()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpus',default='0',help='One GPU index or eight comma-separated indices')
    p.add_argument('--model',choices=['14B'],default='14B')
    p.add_argument('--accelerate',action='store_true');p.add_argument('--prewarm',action='store_true')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=18971)
    p.add_argument('--scenes',type=Path)
    a=p.parse_args();cards=a.gpus.split(',')
    if len(cards) not in (1,8) or len(cards)!=len(set(cards)):p.error('--gpus must specify one or eight distinct GPUs')
    if not 1 <= a.port <= 65535:p.error('--port must be between 1 and 65535')
    if a.accelerate:
        check_acceleration(cards,p)
    try:
        family,kind,proto,_,addr=socket.getaddrinfo(a.host,a.port,type=socket.SOCK_STREAM)[0]
        with socket.socket(family,kind,proto) as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(addr)
    except OSError as exc:
        p.error(f'Cannot listen on {a.host}:{a.port}: {exc}. Stop the old service or set --port.')
    if a.model=='14B' and len(cards)==8 and a.accelerate and a.prewarm:
        check_prewarm_memory(cards,p)
    import yaml
    builtin = a.scenes is None
    if builtin:
        from ttt_scene.live_scene import prepare
        os.environ['CUDA_VISIBLE_DEVICES'] = cards[0]
        a.scenes = prepare()
    run=ROOT/'outputs/live'/str(time.time_ns());run.mkdir(parents=True)
    config={'server':{'host':a.host,'port':a.port},'render':{'height':480,'width':832,'point_size':4,'ss_ratio':1.,'move_speed':.2,'rot_speed':30.,'bg_color':.5},'streaming':{'idle_timeout':300,'jpeg_quality':75,'target_fps':6},'ours_v2v':{'max_active_sessions':1,'max_waiting_queue_size':5,'queue_timeout':300.,'scenes_root':str(a.scenes.resolve()),'encoder_type':'tae','decoder_type':'tae','tae':{'checkpoint_path':str(ROOT/'checkpoints/taehv/taew2_1.pth')}}}
    if builtin:
        import json
        routes = json.loads((a.scenes.parent/'recorded_route.json').read_text())
        config['ours_v2v']['dev_scenes'] = list(routes)
        for name in routes:
            if not (a.scenes/name/'scene.json').is_file():
                p.error(f'Failed to build scene: {name}')
    (run/'config.yaml').write_text(yaml.safe_dump(config))
    env=os.environ.copy();env.update(LIVE_ROOT=str(ROOT/'demo'),LIVE_SOCKET='tttscene_'+secrets.token_hex(12),LIVE_KEY=secrets.token_hex(32),CUDA_VISIBLE_DEVICES=a.gpus,RTVM_CONFIG_PATH=str(run/'config.yaml'),RTVM_INFERENCE_CONFIG_PATH=str(ROOT/'demo/app/ours_v2v/configs/inference.yaml'),RTVM_DEFAULT_CONFIG_PATH=str(ROOT/'demo/app/ours_v2v/configs/default_config.yaml'),LIVE_FAST_PROJECTION='1',LIVE_RESIDENT_GEOMETRY='1',OMP_NUM_THREADS='2',PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    children=[]
    def interrupted(*unused):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        if a.accelerate:
            # Keep reduction order stable across worker restarts. Older cached
            # kernels may have been tuned with a different reduction block size.
            env['TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK'] = '0'
            if builtin and len(cards) == 8:
                env['TORCHINDUCTOR_CACHE_DIR'] = str(seed_reductions(Path(env['TORCHINDUCTOR_CACHE_DIR'])))
            else:
                env['TORCHINDUCTOR_CACHE_DIR'] = str(Path(env['TORCHINDUCTOR_CACHE_DIR']) / 'live-fixed-rblock')
        command=[sys.executable,'-B','-m','torch.distributed.run','--standalone',f'--nproc-per-node={len(cards)}','--module','demo.stream_worker','--model',a.model]
        if a.accelerate:command+=['--accelerate']
        if a.prewarm:command+=['--prewarm']
        env['LIVE_PRELOAD_SCENES'] = '1' if builtin and a.prewarm else '0'
        with (run/'model.log').open('w') as f:children.append(subprocess.Popen(command,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True))
        print(f'Model loading; logs: {run}',flush=True)
        while 'LIVE_MODEL_READY' not in (run/'model.log').read_text(errors='replace'):
            if children[0].poll() is not None:raise RuntimeError(f'Model failed; see {run}/model.log')
            time.sleep(1)
        with (run/'app.log').open('w') as f:children.append(subprocess.Popen([sys.executable,'-B','server.py'],env={**env,'CUDA_VISIBLE_DEVICES':cards[0]},cwd=ROOT/'demo/app',stdout=f,stderr=subprocess.STDOUT,start_new_session=True))
        print(f'Web server starting; logs: {run}/app.log',flush=True)
        while all(c.poll() is None for c in children):
            try:
                with socket.create_connection((a.host,a.port),timeout=1):
                    print(f'Ready: http://{a.host}:{a.port}; one active exploration, five queued',flush=True)
                break
            except OSError:
                time.sleep(1)
        while all(c.poll() is None for c in children):time.sleep(1)
        raise RuntimeError(f'A demo worker exited; see logs at {run}')
    except KeyboardInterrupt:
        print('Stopping demo',flush=True)
    finally:
        stop_children(children)
if __name__=='__main__':main()
