"""Native RGB-D warp and bounded-memory TAE, with causal state across chunks."""
from pathlib import Path
import importlib.util
import json
import os,shutil,functools
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image



def causal_chunks(model, x, encoder, chunk):
    """Same per-layer temporal dependency as native parallel TAE. N=1 only."""
    assert x.shape[0] == 1 and chunk > 0
    memory = {}
    layers = model.encoder if encoder else model.decoder
    if encoder:
        x = model.preprocess_input_frames(x)
        pad = (-x.shape[1]) % model.t_downscale
        if pad:
            x = torch.cat([x, x[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
        assert chunk % model.t_downscale == 0
    outputs = []
    for start in range(0, x.shape[1], chunk):
        z = x[:, start:start + chunk].flatten(0, 1)
        for i, layer in enumerate(layers):
            if isinstance(layer, type(model.encoder[4])):
                old = memory.get(i)
                past = torch.cat([torch.zeros_like(z[:1]) if old is None else old,
                                  z[:-1]], 0)
                memory[i] = z[-1:].clone()
                z = layer(z, past)
            else:
                z = layer(z)
        outputs.append(z.unsqueeze(0))
    out = torch.cat(outputs, 1)
    if not encoder:
        out = model.postprocess_output_frames(out)
        out = out[:, model.frames_to_trim:]
    return out


def render_native(raw, warper):
    """Keep the original target microbatch=8, including depth normalization."""
    rgb = raw['rgb'].cuda().float() * 2 - 1
    depth = raw['depth'].cuda().float()
    rt = raw['w2c'][0].cuda()
    kt = raw['intrinsics'][0].cuda()
    eye = torch.eye(4, device='cuda')[None]
    frames = rt.shape[0]
    render = torch.empty((1, frames, 3, 480, 832), device='cuda', dtype=torch.float16)
    masks = torch.empty((1, 1, frames, 480, 832), device='cuda', dtype=torch.float32)
    for st in range(0, frames, 8):
        n = min(8, frames - st)
        r, m, _, _ = warper.forward_warp(
            rgb.expand(n, -1, -1, -1), None, depth.expand(n, -1, -1, -1),
            eye.expand(n, -1, -1), rt[st:st+n], kt[:1].expand(n, -1, -1), kt[st:st+n])
        render[0, st:st+n] = ((r + 1) / 2).half()
        masks[0, :, st:st+n] = m.permute(1, 0, 2, 3) * 2 - 1
    return render, masks


def encode_conditions(raw, render, masks, tae, convert_mask_video):
    frames = render.shape[1]
    source = raw['rgb'].cuda().half()[:, None].expand(-1, frames, -1, -1, -1)
    ref = causal_chunks(tae, source, True, 16)
    rendered = causal_chunks(tae, render, True, 16)
    mask = convert_mask_video(masks).to(rendered.dtype)
    return ref.to(torch.bfloat16), torch.cat([mask, rendered], 2).to(torch.bfloat16)


@functools.lru_cache(maxsize=1)
def video_tools():
    """Resolve an FFmpeg build with the encoder this release requires."""
    override=os.environ.get('TTT_SCENE_FFMPEG')
    if override:
        candidates = [override]
    else:
        # Prefer the same x264 build as the project videos for reproducible MP4s.
        import imageio_ffmpeg
        candidates = [imageio_ffmpeg.get_ffmpeg_exe(), *(str(Path(d)/'ffmpeg') for d in os.get_exec_path())]
    visited=set();errors=[]
    import subprocess
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():continue
        path=str(Path(candidate).resolve())
        if path in visited:continue
        visited.add(path)
        probe=subprocess.run([path,'-hide_banner','-encoders'],capture_output=True,text=True)
        if probe.returncode==0 and any('libx264 ' in line for line in probe.stdout.splitlines()):
            ffprobe=Path(candidate).with_name('ffprobe')
            ffprobe=str(ffprobe) if ffprobe.is_file() else shutil.which('ffprobe')
            if not ffprobe:raise RuntimeError('Install ffprobe alongside FFmpeg')
            return path,ffprobe
        errors.append(path)
    raise RuntimeError('FFmpeg with libx264 is required. Set TTT_SCENE_FFMPEG to its executable. Checked: '+', '.join(errors))


def write_video(pixels, path, fps=24):
    import subprocess
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg,ffprobe=video_tools()
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-filter_threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '832x480', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
           '-threads', '2', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in pixels[0]:
            frame = (frame.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        err=proc.stderr.read().decode();proc.wait()
        raise RuntimeError(f'FFmpeg video export failed: {err}') from None
    err = proc.stderr.read().decode()
    if proc.wait()!=0:raise RuntimeError(f'FFmpeg video export failed: {err}')
    probe = json.loads(subprocess.check_output(
        [ffprobe, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height,nb_read_frames,avg_frame_rate', '-of', 'json', str(path)], text=True))
    assert int(probe['streams'][0]['nb_read_frames']) == pixels.shape[1], probe
    return probe
