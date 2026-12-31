#!/usr/bin/env python3
"""Download configured release weights and optional upstream auxiliary models."""
import argparse,hashlib,json,urllib.request
import http.client
import os
import time
import urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TAE_SHA256 = 'd26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e'
def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def download(url,dest,sha):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and checksum(dest)==sha:return
    pending=dest.with_name(dest.name+'.partial')
    for attempt in range(4):
        offset = pending.stat().st_size if pending.is_file() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as src:
                resume = src.status == 206
                if resume and not src.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise ValueError(f'Unexpected download range for {dest}')
                with pending.open('ab' if resume else 'wb') as out:
                    while block := src.read(1024*1024):
                        out.write(block)
                    length = src.headers.get('Content-Length')
                    if length and out.tell() != int(length) + (offset if resume else 0):
                        raise ConnectionError('Truncated response')
            if checksum(pending) != sha:
                pending.unlink()
                raise ConnectionError(f'SHA-256 mismatch, expected {sha}')
            pending.replace(dest)
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                if exc.code == 416 and offset:
                    if checksum(pending) == sha:
                        pending.replace(dest)
                        return
                    pending.unlink()
                elif exc.code < 500 and exc.code not in (408,429):
                    raise
            if attempt == 3:
                raise SystemExit(f'Download failed: {dest}: {exc}. Rerun the same command.') from exc
            time.sleep(2 ** attempt)
def symlink(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_symlink() and not dest.exists():dest.unlink()
    if not dest.exists():dest.symlink_to(source,target_is_directory=source.is_dir())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skip-vggt',action='store_true',
                   help='Skip VGGT-Omega download and checks for the bundled offline examples.')
    p.add_argument('--release-base-url')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--official',action='store_true')
    p.add_argument('--pretrained-root',type=Path)
    a=p.parse_args()
    if a.release_base_url or a.verify:
        model='14B'
        directory=ROOT/'checkpoints'/model
        identity=json.loads((directory/'identity.json').read_text())
        if a.release_base_url:download(a.release_base_url.rstrip('/')+f'/{model}/model.safetensors',directory/'model.safetensors',identity['sha256'])
        if a.verify:
            legacy = directory / 'model.safetensors'
            published = directory / 'TTT-Scene-14B.safetensors'
            path = legacy if legacy.exists() else published
            if not path.is_file():
                p.error(f'Missing 14B checkpoint: {published}. Run: hf download inspatio/TTT-Scene '
                        'TTT-Scene-14B.safetensors --local-dir checkpoints/14B')
            actual = checksum(path)
            if actual != identity['sha256']:
                p.error(f"SHA-256 mismatch: {path.resolve()}. Expected {identity['sha256']}, got {actual}. "
                        "Download the checkpoint again with hf download --force-download.")
            if path == published:
                if legacy.is_symlink():
                    legacy.unlink()
                legacy.symlink_to(published.name)
            print('VERIFIED',model)
    if a.official:
        if a.pretrained_root is None:p.error('--official requires --pretrained-root')
        os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
        os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
        from huggingface_hub import snapshot_download
        root=a.pretrained_root.resolve();root.mkdir(parents=True,exist_ok=True)
        if not a.skip_vggt:
            snapshot_download('facebook/VGGT-Omega',allow_patterns=['vggt_omega_1b_512.pt'],local_dir=root/'VGGT-Omega')
            symlink(root/'VGGT-Omega',ROOT/'checkpoints/VGGT-Omega')
        snapshot_download('Wan-AI/Wan2.1-T2V-1.3B',allow_patterns=['Wan2.1_VAE.pth','models_t5_umt5-xxl-enc-bf16.pth','google/**'],local_dir=root/'Wan-AI/Wan2.1-T2V-1.3B')
        symlink(root/'Wan-AI',ROOT/'checkpoints/Wan-AI')
        tae=root/'TAEHV/taew2_1.pth'
        download('https://raw.githubusercontent.com/madebyollin/taehv/main/taew2_1.pth',tae,TAE_SHA256)
        symlink(tae,ROOT/'checkpoints/taehv/taew2_1.pth')
    if a.verify:
        base=ROOT/'checkpoints'
        wan=base/'Wan-AI/Wan2.1-T2V-1.3B'
        required = [base/'taehv/taew2_1.pth', wan/'Wan2.1_VAE.pth',
                    wan/'models_t5_umt5-xxl-enc-bf16.pth',
                    *(wan/'google/umt5-xxl'/name for name in
                      ('tokenizer_config.json','special_tokens_map.json','tokenizer.json','spiece.model'))]
        if not a.skip_vggt:
            required.append(base/'VGGT-Omega/vggt_omega_1b_512.pt')
        for path in required:
            if not path.is_file() or not path.stat().st_size:
                p.error(f'Missing or empty auxiliary weight: {path}')
        if checksum(base/'taehv/taew2_1.pth') != TAE_SHA256:
            p.error(f"TAEHV SHA-256 mismatch: {base/'taehv/taew2_1.pth'}. Rerun with --official.")
        print('Auxiliary model files present')
if __name__=='__main__':main()
