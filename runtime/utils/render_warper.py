import numpy as np
import cv2
import os
import torch.nn.functional as F
import numpy as np
import os
import cv2
import numpy as np
import torch
from typing import Tuple, Optional
import cv2
import torch
import torch.nn.functional as F
from einops import rearrange
from typing import Union, List
import torch
import torch.nn.functional as F
import subprocess

def convert_mask_video(mask_video): # b 3 275 480 832
    b = mask_video.shape[0] # 1
    h,w = mask_video.shape[-2:] # 480, 832
    lat_h, lat_w = h//8, w//8 # 60, 104
    mask_video = mask_video[:,:1] # b 1 275 480 832
    mask_video = rearrange(mask_video, 'b c t h w -> (b t) c h w') # (b 275) 1 480 832
    mask_video = F.interpolate(mask_video, size=(lat_h, lat_w), mode='bilinear', align_corners=False) # (b 275) 1 60 104
    mask_video = rearrange(mask_video, '(b t) c h w -> b t c h w', b=b) # b 275 1 60 104
    mask_video = torch.cat([torch.repeat_interleave(mask_video[:, 0:1], repeats=4, dim=1),
        mask_video[:, 1:]], dim=1) # b t+3 1 60 104
    if mask_video.shape[1] % 4 != 0:
        # remove the unused frames
        mask_video = mask_video[:, :mask_video.shape[1] - mask_video.shape[1] % 4]
        print(f"mask_video shape after removing unused frames: {mask_video.shape}")
    mask_video = mask_video.view(mask_video.shape[0], mask_video.shape[1] // 4, 4, lat_h, lat_w) # b t+3 4 60 104
    # mask_video = rearrange(mask_video, 'b t c h w -> b c t h w')
    return mask_video

def pad_for_libx264(image_array):
    """Pad zeros if width or height of image_array is not divisible by 2.
    Otherwise you will get.

    \"[libx264 @ 0x1b1d560] width not divisible by 2 \"

    Args:
        image_array (np.ndarray):
            Image or images load by cv2.imread().
            Possible shapes:
            1. [height, width]
            2. [height, width, channels]
            3. [images, height, width]
            4. [images, height, width, channels]

    Returns:
        np.ndarray:
            A image with both edges divisible by 2.
    """
    if image_array.ndim == 2 or (image_array.ndim == 3 and image_array.shape[2] == 3):
        hei_index = 0
        wid_index = 1
    elif image_array.ndim == 4 or (image_array.ndim == 3 and image_array.shape[2] != 3):
        hei_index = 1
        wid_index = 2
    else:
        return image_array
    hei_pad = image_array.shape[hei_index] % 2
    wid_pad = image_array.shape[wid_index] % 2
    if hei_pad + wid_pad > 0:
        pad_width = []
        for dim_index in range(image_array.ndim):
            if dim_index == hei_index:
                pad_width.append((0, hei_pad))
            elif dim_index == wid_index:
                pad_width.append((0, wid_pad))
            else:
                pad_width.append((0, 0))
        values = 0
        image_array = np.pad(
            image_array, pad_width, mode="constant", constant_values=values
        )
    return image_array

def array_to_video(
    image_array: np.ndarray,
    output_path: str,
    fps: Union[int, float] = 30,
    resolution: Optional[Union[Tuple[int, int], Tuple[float, float]]] = None,
    disable_log: bool = False,
    lossless: bool = True,
) -> None:
    """Convert an array to a video directly, gif not supported.

    Args:
        image_array (np.ndarray): shape should be (f * h * w * 3).
        output_path (str): output video file path.
        fps (Union[int, float, optional): fps. Defaults to 30.
        resolution (Optional[Union[Tuple[int, int], Tuple[float, float]]],
            optional): (height, width) of the output video.
            Defaults to None.
        disable_log (bool, optional): whether close the ffmepg command info.
            Defaults to False.
    Raises:
        FileNotFoundError: check output path.
        TypeError: check input array.

    Returns:
        None.
    """
    if not isinstance(image_array, np.ndarray):
        raise TypeError("Input should be np.ndarray.")
    assert image_array.ndim == 4
    assert image_array.shape[-1] == 3
    if resolution:
        height, width = resolution
        width += width % 2
        height += height % 2
    else:
        image_array = pad_for_libx264(image_array)
        height, width = image_array.shape[1], image_array.shape[2]
    if lossless:
        command = [
            "/usr/bin/ffmpeg",
            "-y",  # (optional) overwrite output file if it exists
            "-f",
            "rawvideo",
            "-s",
            f"{int(width)}x{int(height)}",  # size of one frame
            "-pix_fmt",
            "bgr24",
            "-r",
            f"{fps}",  # frames per second
            "-loglevel",
            "error",
            "-threads",
            "4",
            "-i",
            "-",  # The input comes from a pipe
            "-vcodec",
            "libx264rgb",
            "-crf",
            "0",
            "-an",  # Tells FFMPEG not to expect any audio
            output_path,
        ]
    else:
        command = [
            "/usr/bin/ffmpeg",
            "-y",  # (optional) overwrite output file if it exists
            "-f",
            "rawvideo",
            "-s",
            f"{int(width)}x{int(height)}",  # size of one frame
            "-pix_fmt",
            "bgr24",
            "-r",
            f"{fps}",  # frames per second
            "-loglevel",
            "error",
            "-threads",
            "4",
            "-i",
            "-",  # The input comes from a pipe
            "-vcodec",
            "libx264",
            "-an",  # Tells FFMPEG not to expect any audio
            output_path,
        ]

    if not disable_log:
        print(f'Running "{" ".join(command)}"')
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None or process.stderr is None:
        raise BrokenPipeError("No buffer received.")
    index = 0
    while True:
        if index >= image_array.shape[0]:
            break
        process.stdin.write(image_array[index].tobytes())
        index += 1
    process.stdin.close()
    process.stderr.close()
    process.wait()

def generate_unique_path(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    index = 1
    new_path = f"{root}-{index}{ext}"
    while os.path.exists(new_path):
        index += 1
        new_path = f"{root}-{index}{ext}"
    return new_path

def down_sample_video(video):
    bs = video.shape[0]
    video = rearrange(video, 'b c t h w -> (b t) c h w') 
    video = F.interpolate(video, scale_factor=(0.25, 0.25), mode='bilinear', align_corners=False)  # size=(h//4, w//4)
    video = rearrange(video, '(b t) c h w -> b c t h w', b=bs)
    return video

def downsample(video,scale_factor=(0.25, 0.25),size=None):
    bs = video.shape[0]

    video = rearrange(video, 'b t c h w -> (b t) c h w') 
    # 832 480->(7*32 4*32)(26*32,15*32)(5*32,3*32)
    # size = (96,160) if is_wan_5b else size=(96, 160)
    if size is None:
        video = F.interpolate(video, scale_factor=scale_factor, mode='bilinear', align_corners=False)  # size=(h//4, w//4)
    else:
        video = F.interpolate(video, size=size, mode='bilinear', align_corners=False)  # size=(h//4, w//4)
    # video = F.interpolate(video, size=(96, 160), mode='bilinear', align_corners=False)
    # 1280 704

    video = rearrange(video, '(b t) c h w -> b c t h w', b=bs)
    return video
    
class Warper:
    def __init__(self, resolution: tuple = None, filter_negative_target_depth: bool = True):
        self.resolution = resolution
        self.dtype = torch.float32
        self.filter_negative_target_depth = filter_negative_target_depth
        return

    def get_render_video_by_given_indices(self, batch, device, dtype,copy_target=False, use_double_reprojection=False, render_clean_points=False, half_split_mode=False):
        rgb_video = batch["mp4"].to(device)
        depth_video = batch["depth"].to(device)
        extrinsic = batch["extrinsics"].to(device)
        intrinsic = batch["intrinsics"].to(device)  
        ref_frm = batch["ref_frm"].to(device)
        render_intrinsic = batch["render_intrinsics"].to(device)
        render_extrinsic = batch["render_extrinsics"].to(device)
        render_depth = batch["render_depth"].to(device)
        # ref_intrinsic = batch["ref_intrinsics"].to(device)
        # ref_extrinsic = batch["ref_extrinsics"].to(device)
        render_frm = batch["render_frm"].to(device)

        rgb_video = rearrange(rgb_video, "b c t h w -> b t c h w")
        depth_video = rearrange(depth_video, "b c t h w -> b t c h w")
        ref_frm = rearrange(ref_frm, "b c t h w -> b t c h w")
        render_frm = rearrange(render_frm, "b c t h w -> b t c h w")
        render_depth = rearrange(render_depth, "b c t h w -> b t c h w")
        num_frames = rgb_video.shape[1]
        # print(f'ref_indices: {batch["ref_indices"]}, type: {type(batch["ref_indices"])}')
        ref_indices = torch.cat(batch["ref_indices"], dim=0).to(device)
        # print(f'rgb_video: {rgb_video.shape}, depth_video: {depth_video.shape}, ref_frm: {ref_frm.shape}, render_frm: {render_frm.shape}, extrinsic: {extrinsic.shape}, render_extrinsic: {render_extrinsic.shape}, intrinsic: {intrinsic.shape}, render_intrinsic: {render_intrinsic.shape}')

        bs = rgb_video.shape[0]

        if use_double_reprojection:
            pose_s = extrinsic.reshape(-1, *extrinsic.shape[2:])
            pose_t = render_extrinsic.expand_as(extrinsic).reshape(-1, *render_extrinsic.shape[2:])
            source_video = rgb_video.reshape(-1, *rgb_video.shape[2:])
            source_depth = depth_video.reshape(-1, *depth_video.shape[2:])
        else:
            pose_t = extrinsic.reshape(-1, *extrinsic.shape[2:])
            pose_s = render_extrinsic.expand_as(extrinsic).reshape(-1, *render_extrinsic.shape[2:])
            source_video = render_frm.expand_as(rgb_video).reshape(-1, *render_frm.shape[2:])
            source_depth = render_depth.expand_as(depth_video).reshape(-1, *render_depth.shape[2:])

        K = intrinsic.reshape(-1, *intrinsic.shape[2:])
        cond_videos, cond_masks, _, _ = self.forward_warp(
            source_video,
            None,
            source_depth,
            pose_s,
            pose_t,
            K,
            None,
            render_clean_points,
            twice=use_double_reprojection,
        )
        cond_masks_expanded = cond_masks.expand(-1, 3, -1, -1)
        if copy_target:
            cond_videos = torch.where(cond_masks_expanded == 0, torch.tensor(-1.0, device=cond_videos.device), cond_videos)
        cond_masks_expanded = cond_masks_expanded.float() * 2 - 1
        
        render_videos = cond_videos.reshape(bs, num_frames, *cond_videos.shape[1:])
        mask_videos = cond_masks_expanded.reshape(bs, num_frames, *cond_masks_expanded.shape[1:])
        render_videos_ori = rearrange(render_videos, 'b t c h w -> b c t h w')
        mask_videos_ori = rearrange(mask_videos, 'b t c h w -> b c t h w')
        ref_frm = rearrange(ref_frm, 'b t c h w -> b c t h w')
        render_frm = rearrange(render_frm, 'b t c h w -> b c t h w')
        render_videos = downsample(render_videos).to(dtype=dtype, device=device)
        mask_videos = downsample(mask_videos).to(dtype=dtype, device=device)
        return render_videos, render_videos_ori, mask_videos, mask_videos_ori



    def get_render_video_ref_first_image(self, batch,device,dtype,copy_target=False, use_double_reprojection=False, render_clean_points=False, half_split_mode=False):
        rgb_video = batch["mp4"].to(device)
        depth_video = batch["depth"].to(device)
        extrinsic = batch["extrinsics"].to(device)
        intrinsic = batch["intrinsics"].to(device)  

        rgb_video = rearrange(rgb_video, "b c t h w -> b t c h w")
        depth_video = rearrange(depth_video, "b c t h w -> b t c h w")
        # print(f"rgb_video shape: {rgb_video.shape}")
        # print(f"depth_video shape: {depth_video.shape}")
        # print(f"extrinsic shape: {extrinsic.shape}")
        # print(f"intrinsic shape: {intrinsic.shape}")
        # print(f"batch['dataset_type']: {batch['dataset_type']}")
        from utils.render_utils import (
            get_posed_based_cond_and_mask,
        )
 
        render, mask, ref_indices = get_posed_based_cond_and_mask(
            rgb_video,
            depth_video,
            extrinsic,
            intrinsic,
            clean_points=render_clean_points,
            double_reprojection=use_double_reprojection,
            random_reference_frame=False,
        )
        mask_expanded =  mask.expand(-1, -1, 3, -1, -1)
        if copy_target:
            render_video = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=rgb_video.device), rgb_video)
        else:
            render_video = render.to(dtype).to(rgb_video.device)
        mask_expanded = mask_expanded.float() * 2 - 1
        render_video_ori = rearrange(render_video, 'b t c h w -> b c t h w')
        mask_expanded_ori = rearrange(mask_expanded, 'b t c h w -> b c t h w')
        # render_video = downsample(render_video).to(dtype=dtype, device=device)
        render_video = downsample(render_video).to(dtype=dtype, device=device)
        mask_expanded = downsample(mask_expanded).to(dtype=dtype, device=device)

        return render_video,render_video_ori,mask_expanded, mask_expanded_ori, ref_indices
    
    def get_gt_video_ref_first_image(self, batch,device,dtype,is_train=True):
        rgb_video = batch["mp4"].to(device) 
        depth_video = batch["depth"].to(device)
        extrinsic = batch["extrinsics"].to(device) # Tcw
        intrinsic = batch["intrinsics"].to(device)  

        rgb_video = rearrange(rgb_video, "b c t h w -> b t c h w")
        depth_video = rearrange(depth_video, "b c t h w -> b t c h w")
        from utils.render_utils import (
            get_posed_based_cond_and_mask,
        )
        render, mask, ref_indices = get_posed_based_cond_and_mask(
            rgb_video,
            depth_video,
            extrinsic,
            intrinsic,
            clean_points=False,
            double_reprojection=False,
            random_reference_frame=False,
        )

        mask = mask.to(dtype)
        mask_expanded =  mask.expand(-1, -1, 3, -1, -1) 
            # render_video = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=rgb_video.device), rgb_video)
        render_video = rgb_video.to(dtype).to(rgb_video.device)
        render_video_ori = rearrange(rgb_video, 'b t c h w -> b c t h w') 
        mask_ori = rearrange(mask_expanded, 'b t c h w -> b c t h w')
        render_video = downsample(render_video).to(dtype=dtype, device=device)
        mask = downsample(mask_expanded).to(dtype=dtype, device=device)
        return render_video,render_video_ori, mask, mask_ori, ref_indices

    def get_render_video_ref_random_image(self, batch,device,dtype,copy_target=False, use_double_reprojection=False, render_clean_points=False, half_split_mode=False):
        rgb_video = batch["mp4"].to(device)
        depth_video = batch["depth"].to(device)
        extrinsic = batch["extrinsics"].to(device)
        intrinsic = batch["intrinsics"].to(device)  

        rgb_video = rearrange(rgb_video, "b c t h w -> b t c h w")
        depth_video = rearrange(depth_video, "b c t h w -> b t c h w")
        # print(f"rgb_video shape: {rgb_video.shape}")
        # print(f"depth_video shape: {depth_video.shape}")
        # print(f"extrinsic shape: {extrinsic.shape}")
        # print(f"intrinsic shape: {intrinsic.shape}")
        # print(f"batch['dataset_type']: {batch['dataset_type']}")
        from utils.render_utils import (
            get_posed_based_cond_and_mask,
        )
 
        render, mask, ref_indices = get_posed_based_cond_and_mask(
            rgb_video,
            depth_video,
            extrinsic,
            intrinsic,
            clean_points=render_clean_points,
            double_reprojection=use_double_reprojection,
            random_reference_frame=True,
        )
        mask_expanded =  mask.expand(-1, -1, 3, -1, -1)
        if copy_target:
            render_video = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=rgb_video.device), rgb_video)
        else:
            render_video = render.to(dtype).to(rgb_video.device)
        mask_expanded = mask_expanded.float() * 2 - 1
        render_video_ori = rearrange(render_video, 'b t c h w -> b c t h w')
        mask_expanded_ori = rearrange(mask_expanded, 'b t c h w -> b c t h w')
        # render_video = downsample(render_video).to(dtype=dtype, device=device)
        render_video = downsample(render_video).to(dtype=dtype, device=device)
        mask_expanded = downsample(mask_expanded).to(dtype=dtype, device=device)

        return render_video,render_video_ori,mask_expanded, mask_expanded_ori, ref_indices

    @torch.no_grad()
    def _render_video_v2v_chunked(self, batch, device, dtype, copy_target, warp_device, chunk):
        """Bound projection memory while preserving whole-video depth weighting.

        The splatter's log-depth max is across ALL frames in one sample. A
        small first pass computes that scalar before any chunk is splatted.
        RGB/mask output is staged on CPU so GPU intermediates stay bounded.
        """
        render_device = ((torch.device('cuda', device) if isinstance(device, int) else torch.device(device))
                         if str(warp_device).lower() in ('cuda', 'gpu') else torch.device('cpu'))
        source = batch['source_video']
        bs, frames, _, height, width = source.shape
        result = torch.empty((bs, 3, frames, height, width), dtype=self.dtype, device='cpu')
        masks = torch.empty((bs, frames, 1, height, width), dtype=self.dtype, device='cpu')
        for i in range(bs):
            def geometry(start, stop):
                depth = batch['depths'][i, start:stop].to(device=render_device, dtype=self.dtype).clamp(0.0001, 10000.)
                poses = [batch[key][i, start:stop].to(device=render_device, dtype=self.dtype)
                         for key in ('source_extrinsics', 'target_extrinsics', 'intrinsics')]
                return depth, *poses

            normalizer = torch.zeros((), device=render_device, dtype=self.dtype)
            for start in range(0, frames, chunk):
                stop = min(frames, start + chunk)
                depth, pose_s, pose_t, intrinsic = geometry(start, stop)
                points = self.compute_transformed_points(depth, pose_s, pose_t, intrinsic, intrinsic)
                value = torch.log(1 + points[..., 2, 0].clamp(0, 1000)).max()
                normalizer = torch.maximum(normalizer, value)
                del points, depth, pose_s, pose_t, intrinsic, value
            for start in range(0, frames, chunk):
                stop = min(frames, start + chunk)
                depth, pose_s, pose_t, intrinsic = geometry(start, stop)
                rgb = source[i, start:stop].to(device=render_device, dtype=self.dtype)
                render, mask, _, flow = self.forward_warp(
                    rgb, None, depth, pose_s, pose_t, intrinsic, None,
                    depth_weight_normalizer=normalizer)
                if copy_target and 'target_video' in batch:
                    target = batch['target_video'][i, start:stop].to(device=render_device, dtype=self.dtype)
                    render = torch.where(mask.expand(-1, 3, -1, -1) == 0, -1., target)
                    del target
                result[i, :, start:stop].copy_(render.permute(1, 0, 2, 3).cpu())
                masks[i, start:stop].copy_(mask.cpu())
                del render, mask, flow, rgb, depth, pose_s, pose_t, intrinsic
        result = result.to(device=device)
        signed_masks = masks.to(device=device).mul_(2).sub_(1)
        return down_sample_video(result).to(dtype=dtype), result, signed_masks

    def get_render_video_v2v(self,batch,device,dtype,copy_target=False,warp_device="cpu",warp_chunk_frames=0):
        if int(warp_chunk_frames) > 0 and batch['source_video'].shape[1] > int(warp_chunk_frames):
            return self._render_video_v2v_chunked(
                batch, device, dtype, copy_target, warp_device, int(warp_chunk_frames))
        render_video = []
        mask_video = []

        if str(warp_device).lower() in ("cuda", "gpu"):
            render_device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        else:
            # CPU saves GPU memory but leaves the GPU idle during the warp.
            render_device = torch.device('cpu')

        source_video = batch['source_video'].float().to(device=render_device)
        depths = batch['depths'].float().to(device=render_device) # btchw
        pose_s = batch["source_extrinsics"].float().to(device=render_device) # Tcw, bt44
        pose_t = batch["target_extrinsics"].float().to(device=render_device) # Tcw, bt44
        K = batch["intrinsics"].float().to(device=render_device) # bt33
        if copy_target and 'target_video' in batch:
            target_video = batch['target_video'].float().to(device=render_device)
        bs = source_video.shape[0]
        for i in range(bs):
            depths = depths.clip(0.0001, 10000.0)
            render, mask, _, _ = self.forward_warp(source_video[i], None, depths[i], pose_s[i], pose_t[i], K[i],None)
            if copy_target and 'target_video' in batch:
                mask_expanded = mask.expand(-1, 3, -1, -1)  # [81, 3, 480, 832]
                render = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=render_device), target_video[i])
            render_video.append(render)
            mask_video.append(mask)
        render_video = torch.stack(render_video)
        mask_video = torch.stack(mask_video)
        render_video_ori = rearrange(render_video, 'b t c h w -> b c t h w')
        # Move results to GPU only after warp is done
        render_video_ori = render_video_ori.to(device=device)
        render_video = down_sample_video(render_video_ori).to(dtype=dtype, device=device)
        mask_video = mask_video*2-1.0
        return render_video,render_video_ori,mask_video


    def get_render_video(self,batch,device,dtype,copy_target=False,is_wan_5b=False):
        render_video = []
        mask_video = []
        source_video = batch['mp4'].float().to(device=device) # bcthw
        source_video = rearrange(source_video, 'b c t h w -> b t c h w')
        target_video = batch['ref_mp4'].float().to(device=device) # bcthw
        target_video = rearrange(target_video, 'b c t h w -> b t c h w')
        depths = batch["depth"].float().to(device=device) # bcthw 
        depths = rearrange(depths, 'b c t h w -> b t c h w')
        pose_s = batch["extrinsics"].float().to(device=device) # Tcw, bt44
        pose_t = batch["ref_extrinsics"].float().to(device=device) # Tcw, bt44
        K = batch["intrinsics"].float().to(device=device) # bt33
        # print(f"source_video shape: {source_video.shape}")
        # print(f"target_video shape: {target_video.shape}")
        # print(f"depths shape: {depths.shape}")
        # print(f"pose_s shape: {pose_s.shape}")
        # print(f"pose_t shape: {pose_t.shape}")
        # print(f"K shape: {K.shape}")

        bs = source_video.shape[0] 
        for i in range(bs):
            depths = depths.clip(0.0001, 10000.0)
            render, mask, _, _ = self.forward_warp(source_video[i], None, depths[i], pose_s[i], pose_t[i], K[i],None)
            mask_expanded = mask.expand(-1, 3, -1, -1)  # [81, 3, 480, 832]
            if copy_target:
                render = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=source_video.device), target_video[i])
            mask_expanded = mask_expanded.float() * 2 - 1
            render_video.append(render)
            mask_video.append(mask_expanded)
        render_video = torch.stack(render_video)
        mask_video = torch.stack(mask_video)
        render_video_ori = rearrange(render_video, 'b t c h w -> b c t h w') 
        if is_wan_5b and  render_video_ori.shape[3]==480 and render_video_ori.shape[4]==832:
            render_video = downsample(render_video,size=(96, 160)).to(dtype=dtype, device=device)
            mask_video = downsample(mask_video, size=(96, 160)).to(dtype=dtype, device=device)
        else:
            render_video = downsample(render_video).to(dtype=dtype, device=device)
            mask_video = downsample(mask_video).to(dtype=dtype, device=device)
        # render_video = rearrange(render_video, 'b t c h w -> b c t h w')
        # mask_video = rearrange(mask_video, 'b t c h w -> b c t h w')
        return render_video,render_video_ori,mask_video

    # def get_render_video_train(self,batch,device,dtype,is_wan_5b=False):
    #     render_video = []
    #     source_video = batch['mp4'].float().to(device=device)
    #     target_video = batch["ref_mp4"].float().to(device=device)
    #     depths = batch['depth'].float().to(device=device) # btchw 
    #     pose_s = batch["extrinsics"].float().to(device=device) # Tcw, bt44
    #     pose_t = batch["ref_extrinsics"].float().to(device=device) # Tcw, bt44
    #     K = batch["intrinsics"].float().to(device=device) # bt33
    #     bs = source_video.shape[0] 
    #     for i in range(bs):
    #         depths = depths.clip(0.0001, 10000.0)
    #         render, mask, _, _ = self.forward_warp(source_video[i], None, depths[i], pose_s[i], pose_t[i], K[i],None)
    #         if copy_target:
    #             mask_expanded = mask.expand(-1, 3, -1, -1)  # [81, 3, 480, 832]
    #             render = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=source_video.device), target_video[i])
    #         # mask_expanded = mask.expand(-1, 3, -1, -1)  # [81, 3, 480, 832]
    #         # render = torch.where(mask_expanded == 0, torch.tensor(-1.0, device=source_video.device), target_video[i])
    #         render_video.append(render)
    #     render_video = torch.stack(render_video)
        
    #     render_video_ori = rearrange(render_video, 'b t c h w -> b c t h w') 
    #     render_video = downsample(render_video).to(dtype=dtype, device=device)
    #     return render_video,render_video_ori

    def forward_warp(
        self,
        frame1: torch.Tensor,
        mask1: Optional[torch.Tensor],
        depth1: torch.Tensor,
        transformation1: torch.Tensor,
        transformation2: torch.Tensor,
        intrinsic1: torch.Tensor,
        intrinsic2: Optional[torch.Tensor],
        mask=False,
        twice=False,
        depth_weight_normalizer=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Given a frame1 and global transformations transformation1 and transformation2, warps frame1 to next view using
        bilinear splatting.
        All arrays should be torch tensors with batch dimension and channel first
        :param frame1: (b, 3, h, w). If frame1 is not in the range [-1, 1], either set is_image=False when calling
                        bilinear_splatting on frame within this function, or modify clipping in bilinear_splatting()
                        method accordingly.
        :param mask1: (b, 1, h, w) - 1 for known, 0 for unknown. Optional
        :param depth1: (b, 1, h, w)
        :param transformation1: (b, 4, 4) extrinsic transformation matrix of first view: [R, t; 0, 1]
        :param transformation2: (b, 4, 4) extrinsic transformation matrix of second view: [R, t; 0, 1]
        :param intrinsic1: (b, 3, 3) camera intrinsic matrix
        :param intrinsic2: (b, 3, 3) camera intrinsic matrix. Optional
        """
        if self.resolution is not None:
            assert frame1.shape[2:4] == self.resolution
        b, c, h, w = frame1.shape
        if mask1 is None:
            mask1 = frame1.new_ones((b, 1, h, w))
        if intrinsic2 is None:
            intrinsic2 = intrinsic1.clone()

        assert frame1.shape == (b, 3, h, w)
        assert mask1.shape == (b, 1, h, w)
        assert depth1.shape == (b, 1, h, w)
        assert transformation1.shape == (b, 4, 4)
        assert transformation2.shape == (b, 4, 4)
        assert intrinsic1.shape == (b, 3, 3)
        assert intrinsic2.shape == (b, 3, 3)

        device = frame1.device

        frame1 = frame1.to(device).to(self.dtype)
        mask1 = mask1.to(device).to(self.dtype)
        depth1 = depth1.to(device).to(self.dtype)
        transformation1 = transformation1.to(device).to(self.dtype)
        transformation2 = transformation2.to(device).to(self.dtype)
        intrinsic1 = intrinsic1.to(device).to(self.dtype)
        intrinsic2 = intrinsic2.to(device).to(self.dtype)

        trans_points1 = self.compute_transformed_points(
            depth1, transformation1, transformation2, intrinsic1, intrinsic2
        )
        if self.filter_negative_target_depth:
            valid_target_depth = rearrange(
                trans_points1[:, :, :, 2:3, 0] > 0, "b h w c -> b c h w"
            ).to(mask1.dtype)
            mask1 = mask1 * valid_target_depth
        trans_coordinates = (
            trans_points1[:, :, :, :2, 0] / trans_points1[:, :, :, 2:3, 0]
        )
        trans_depth1 = trans_points1[:, :, :, 2, 0]
        grid = self.create_grid(
            b,
            h,
            w,
            device=trans_coordinates.device,
            dtype=trans_coordinates.dtype,
        )
        flow12 = trans_coordinates.permute(0, 3, 1, 2) - grid
        if not twice:
            warped_frame2, mask2 = self.bilinear_splatting(
                frame1, mask1, trans_depth1, flow12, None, is_image=True,
                depth_weight_normalizer=depth_weight_normalizer
            )
            if mask:
                warped_frame2, mask2 = self.clean_points(warped_frame2, mask2, device)
            return warped_frame2, mask2, None, flow12

        else:
            warped_frame2, mask2 = self.bilinear_splatting(
                frame1, mask1, trans_depth1, flow12, None, is_image=True
            )
            # warped_frame2, mask2 = self.clean_points(warped_frame2, mask2)
            warped_flow, _ = self.bilinear_splatting(
                flow12, mask1, trans_depth1, flow12, None, is_image=False
            )
            twice_warped_frame1, twice_warped_mask1 = self.bilinear_splatting(
                warped_frame2,
                mask2,
                depth1.squeeze(1),
                -warped_flow,
                None,
                is_image=True,
            )
            if mask:
                twice_warped_frame1, twice_warped_mask1 = self.clean_points(
                    twice_warped_frame1, twice_warped_mask1, device
                )
            return twice_warped_frame1, twice_warped_mask1, warped_frame2, None

    def compute_transformed_points(
        self,
        depth1: torch.Tensor,
        Tc1w: torch.Tensor,
        Tc2w: torch.Tensor,
        intrinsic1: torch.Tensor,
        intrinsic2: Optional[torch.Tensor],
    ):
        """
        Computes transformed position for each pixel location
        """
        b, _, h, w = depth1.shape
        if intrinsic2 is None:
            intrinsic2 = intrinsic1.clone()

        # Tc2c1 = Tc2w @ torch.linalg.inv(Tc1w)  # (b, 4, 4)
        #         if intrinsic2 is None: 
        Tc2c1 = torch.bmm(
            Tc2w, torch.linalg.inv(Tc1w)
        )  

        x1d = torch.arange(0, w)[None]
        y1d = torch.arange(0, h)[:, None]
        x2d = x1d.repeat([h, 1]).to(depth1)  # (h, w)
        y2d = y1d.repeat([1, w]).to(depth1)  # (h, w)
        ones_2d = torch.ones(size=(h, w)).to(depth1)  # (h, w)
        ones_4d = ones_2d[None, :, :, None, None].repeat([b, 1, 1, 1, 1])  # (b, h, w, 1, 1)
        pos_vectors_homo = torch.stack([x2d, y2d, ones_2d], dim=2)[
            None, :, :, :, None
        ]  # (1, h, w, 3, 1)

        intrinsic1_inv = torch.linalg.inv(intrinsic1)  # (b, 3, 3)
        intrinsic1_inv_4d = intrinsic1_inv[:, None, None]  # (b, 1, 1, 3, 3)
        intrinsic2_4d = intrinsic2[:, None, None]  # (b, 1, 1, 3, 3)
        depth_4d = depth1[:, 0][:, :, :, None, None]  # (b, h, w, 1, 1)
        trans_4d = Tc2c1[:, None, None]  # (b, 1, 1, 4, 4)

        unnormalized_pos = torch.matmul(intrinsic1_inv_4d, pos_vectors_homo)  # (b, h, w, 3, 1)
        world_points = depth_4d * unnormalized_pos  # (b, h, w, 3, 1)
        world_points_homo = torch.cat([world_points, ones_4d], dim=3)  # (b, h, w, 4, 1)
        trans_world_homo = torch.matmul(trans_4d, world_points_homo)  # (b, h, w, 4, 1)
        trans_world = trans_world_homo[:, :, :, :3]  # (b, h, w, 3, 1)
        trans_norm_points = torch.matmul(intrinsic2_4d, trans_world)  # (b, h, w, 3, 1)
        return trans_norm_points

    def bilinear_splatting(
        self,
        frame1: torch.Tensor,
        mask1: Optional[torch.Tensor],
        depth1: torch.Tensor,
        flow12: torch.Tensor,
        flow12_mask: Optional[torch.Tensor],
        is_image: bool = False,
        depth_weight_normalizer=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Bilinear splatting
        :param frame1: (b,c,h,w)
        :param mask1: (b,1,h,w): 1 for known, 0 for unknown. Optional
        :param depth1: (b,1,h,w)
        :param flow12: (b,2,h,w)
        :param flow12_mask: (b,1,h,w): 1 for valid flow, 0 for invalid flow. Optional
        :param is_image: if true, output will be clipped to (-1,1) range
        :return: warped_frame2: (b,c,h,w)
                 mask2: (b,1,h,w): 1 for known and 0 for unknown
        """
        b, c, h, w = frame1.shape
        if mask1 is None:
            mask1 = frame1.new_ones((b, 1, h, w))
        if flow12_mask is None:
            flow12_mask = flow12.new_ones((b, 1, h, w))
        grid = self.create_grid(
            b,
            h,
            w,
            device=frame1.device,
            dtype=frame1.dtype,
        )
        trans_pos = flow12 + grid

        trans_pos_offset = trans_pos + 1
        trans_pos_floor = torch.floor(trans_pos_offset).long()
        trans_pos_ceil = torch.ceil(trans_pos_offset).long()
        trans_pos_offset = torch.stack(
            [
                torch.clamp(trans_pos_offset[:, 0], min=0, max=w + 1),
                torch.clamp(trans_pos_offset[:, 1], min=0, max=h + 1),
            ],
            dim=1,
        )
        trans_pos_floor = torch.stack(
            [
                torch.clamp(trans_pos_floor[:, 0], min=0, max=w + 1),
                torch.clamp(trans_pos_floor[:, 1], min=0, max=h + 1),
            ],
            dim=1,
        )
        trans_pos_ceil = torch.stack(
            [
                torch.clamp(trans_pos_ceil[:, 0], min=0, max=w + 1),
                torch.clamp(trans_pos_ceil[:, 1], min=0, max=h + 1),
            ],
            dim=1,
        )

        prox_weight_nw = (1 - (trans_pos_offset[:, 1:2] - trans_pos_floor[:, 1:2])) * (
            1 - (trans_pos_offset[:, 0:1] - trans_pos_floor[:, 0:1])
        )
        prox_weight_sw = (1 - (trans_pos_ceil[:, 1:2] - trans_pos_offset[:, 1:2])) * (
            1 - (trans_pos_offset[:, 0:1] - trans_pos_floor[:, 0:1])
        )
        prox_weight_ne = (1 - (trans_pos_offset[:, 1:2] - trans_pos_floor[:, 1:2])) * (
            1 - (trans_pos_ceil[:, 0:1] - trans_pos_offset[:, 0:1])
        )
        prox_weight_se = (1 - (trans_pos_ceil[:, 1:2] - trans_pos_offset[:, 1:2])) * (
            1 - (trans_pos_ceil[:, 0:1] - trans_pos_offset[:, 0:1])
        )

        sat_depth1 = torch.clamp(depth1, min=0, max=1000)
        log_depth1 = torch.log(1 + sat_depth1)
        normalizer = log_depth1.max() if depth_weight_normalizer is None else depth_weight_normalizer
        depth_weights = torch.exp(log_depth1 / normalizer * 50)

        # 添加对depth1<0的mask判断，过滤无效深度值
        # depth1的形状可能是(b,h,w)或(b,1,h,w)，需要处理两种情况
        if depth1.dim() == 3:
            # depth1形状是(b,h,w)
            valid_mask = (depth1 >= 0).to(depth1).unsqueeze(1)  # (b,1,h,w)
            depth_weights_expanded = depth_weights.unsqueeze(1)  # (b,1,h,w)
        else:
            # depth1形状是(b,1,h,w)
            valid_mask = (depth1 >= 0).to(depth1)  # (b,1,h,w)
            depth_weights_expanded = depth_weights  # 已经是(b,1,h,w)

        weight_nw = torch.moveaxis(
            prox_weight_nw * mask1 * flow12_mask * valid_mask / depth_weights_expanded,
            [0, 1, 2, 3],
            [0, 3, 1, 2],
        )
        weight_sw = torch.moveaxis(
            prox_weight_sw * mask1 * flow12_mask * valid_mask / depth_weights_expanded,
            [0, 1, 2, 3],
            [0, 3, 1, 2],
        )
        weight_ne = torch.moveaxis(
            prox_weight_ne * mask1 * flow12_mask * valid_mask / depth_weights_expanded,
            [0, 1, 2, 3],
            [0, 3, 1, 2],
        )
        weight_se = torch.moveaxis(
            prox_weight_se * mask1 * flow12_mask * valid_mask / depth_weights_expanded,
            [0, 1, 2, 3],
            [0, 3, 1, 2],
        )

        warped_frame = frame1.new_zeros((b, h + 2, w + 2, c))
        warped_weights = frame1.new_zeros((b, h + 2, w + 2, 1))

        frame1_cl = torch.moveaxis(frame1, [0, 1, 2, 3], [0, 3, 1, 2])
        batch_indices = torch.arange(b, device=frame1.device)[:, None, None]
        warped_frame.index_put_(
            (batch_indices, trans_pos_floor[:, 1], trans_pos_floor[:, 0]),
            frame1_cl * weight_nw,
            accumulate=True,
        )
        warped_frame.index_put_(
            (batch_indices, trans_pos_ceil[:, 1], trans_pos_floor[:, 0]),
            frame1_cl * weight_sw,
            accumulate=True,
        )
        warped_frame.index_put_(
            (batch_indices, trans_pos_floor[:, 1], trans_pos_ceil[:, 0]),
            frame1_cl * weight_ne,
            accumulate=True,
        )
        warped_frame.index_put_(
            (batch_indices, trans_pos_ceil[:, 1], trans_pos_ceil[:, 0]),
            frame1_cl * weight_se,
            accumulate=True,
        )

        warped_weights.index_put_(
            (batch_indices, trans_pos_floor[:, 1], trans_pos_floor[:, 0]),
            weight_nw,
            accumulate=True,
        )
        warped_weights.index_put_(
            (batch_indices, trans_pos_ceil[:, 1], trans_pos_floor[:, 0]),
            weight_sw,
            accumulate=True,
        )
        warped_weights.index_put_(
            (batch_indices, trans_pos_floor[:, 1], trans_pos_ceil[:, 0]),
            weight_ne,
            accumulate=True,
        )
        warped_weights.index_put_(
            (batch_indices, trans_pos_ceil[:, 1], trans_pos_ceil[:, 0]),
            weight_se,
            accumulate=True,
        )

        warped_frame_cf = torch.moveaxis(warped_frame, [0, 1, 2, 3], [0, 2, 3, 1])
        warped_weights_cf = torch.moveaxis(warped_weights, [0, 1, 2, 3], [0, 2, 3, 1])
        cropped_warped_frame = warped_frame_cf[:, :, 1:-1, 1:-1]
        cropped_weights = warped_weights_cf[:, :, 1:-1, 1:-1]

        mask = cropped_weights > 0
        zero_value = -1 if is_image else 0
        zero_tensor = torch.tensor(zero_value, dtype=frame1.dtype, device=frame1.device)
        warped_frame2 = torch.where(
            mask, cropped_warped_frame / cropped_weights, zero_tensor
        )
        mask2 = mask.to(frame1)

        if is_image:
            assert warped_frame2.min() >= -1.1  # Allow for rounding errors
            assert warped_frame2.max() <= 1.1
            warped_frame2 = torch.clamp(warped_frame2, min=-1, max=1)
        return warped_frame2, mask2

    # def clean_points(self, warped_frame2, mask2):
    #     warped_frame2 = (warped_frame2 + 1.0) / 2.0
    #     mask = 1 - mask2
    #     mask[mask < 0.5] = 0
    #     mask[mask >= 0.5] = 1
    #     mask = mask.squeeze(0).repeat(3, 1, 1).permute(1, 2, 0) * 255.0
    #     mask = mask.cpu().numpy()
    #     kernel = numpy.ones((5, 5), numpy.uint8)
    #     mask_erosion = cv2.dilate(numpy.array(mask), kernel, iterations=1)
    #     mask_erosion = PIL.Image.fromarray(numpy.uint8(mask_erosion))
    #     mask_erosion_ = numpy.array(mask_erosion) / 255.0
    #     mask_erosion_[mask_erosion_ < 0.5] = 0
    #     mask_erosion_[mask_erosion_ >= 0.5] = 1
    #     mask_new = (
    #         torch.from_numpy(mask_erosion_)
    #         .permute(2, 0, 1)
    #         .unsqueeze(0)
    #         .to(device)
    #     )
    #     warped_frame2 = warped_frame2 * (1 - mask_new)
    #     return warped_frame2 * 2.0 - 1.0, 1 - mask_new[:, 0:1, :, :]

    def clean_points(self, warped_frame2, mask2, device):
        device = warped_frame2.device
        warped_frame2 = (warped_frame2 + 1.0) / 2.0
        mask = 1 - mask2
        mask[mask < 0.5] = 0
        mask[mask >= 0.5] = 1
        # mask = mask.squeeze(0).repeat(3, 1, 1).permute(1, 2, 0) * 255.0
        mask = mask.repeat(1, 3, 1, 1).permute(0, 2, 3, 1) * 255.0
        processed_masks = []
        for m in mask:
            m_np = m.cpu().numpy().astype(np.uint8)
            kernel = np.ones((5, 5), np.uint8)
            mask_erosion = cv2.dilate(m_np, kernel, iterations=1)
            mask_erosion_ = mask_erosion.astype(np.float32) / 255.0
            mask_erosion_[mask_erosion_ < 0.5] = 0
            mask_erosion_[mask_erosion_ >= 0.5] = 1
            processed_masks.append(torch.from_numpy(mask_erosion_))

        mask_new = torch.stack(processed_masks).permute(0, 3, 1, 2).to(device)
        # mask = mask.cpu().numpy()
        # kernel = numpy.ones((5, 5), numpy.uint8)
        # mask_erosion = cv2.dilate(numpy.array(mask), kernel, iterations=1)
        # mask_erosion = PIL.Image.fromarray(numpy.uint8(mask_erosion))
        # mask_erosion_ = numpy.array(mask_erosion) / 255.0
        # mask_erosion_[mask_erosion_ < 0.5] = 0
        # mask_erosion_[mask_erosion_ >= 0.5] = 1
        # mask_new = (
        #     torch.from_numpy(mask_erosion_)
        #     .permute(2, 0, 1)
        #     .unsqueeze(0)
        #     .to(device)
        # )
        warped_frame2 = warped_frame2 * (1 - mask_new)
        return warped_frame2 * 2.0 - 1.0, 1 - mask_new[:, 0:1, :, :]

    @staticmethod
    def create_grid(b, h, w, device=None, dtype=None):
        x_1d = torch.arange(w, device=device, dtype=dtype)
        y_1d = torch.arange(h, device=device, dtype=dtype)
        y_2d, x_2d = torch.meshgrid(y_1d, x_1d, indexing="ij")
        grid = torch.stack([x_2d, y_2d], dim=0).unsqueeze(0)
        return grid.expand(b, -1, -1, -1)

    def save_video(
        self, video_tensor, video_file_name: str, fps: float = 30, prompt: str = None
    ):
        if len(video_tensor.shape) == 5:
            video_tensor = video_tensor[0]
        assert len(video_tensor.shape) == 4
        if isinstance(video_tensor, torch.Tensor):
            video_tensor = video_tensor.cpu().to(torch.float32).numpy()
        video_tensor = np.clip(video_tensor, 0, 1)
        video_tensor = (video_tensor[..., ::-1] * 255).astype(np.uint8)
        if video_tensor.shape[-1] == 1:
            video_tensor = np.concatenate([video_tensor] * 3, axis=-1)
        out_path = os.path.join("./debug1", video_file_name)
        out_path = generate_unique_path(out_path)

        if prompt is not None:
            with open(out_path.replace(".mp4", ".txt"), "w") as f:
                f.write(prompt)

        return array_to_video(
            video_tensor,
            output_path=out_path,
            fps=fps,
            lossless=False,
        )

    def save_video_dict(
        self,
        video_dict=None,
        input_einop_pattern: str = "B C T H W",
        scale=0.5,
        offset=0.5,
        fps=8,
        prompt: Union[str, List[str]] = None,
    ):
        in_pattern_splits = input_einop_pattern.split(" ")
        assert len(in_pattern_splits) == 4 or len(in_pattern_splits) == 5
        if len(in_pattern_splits) == 5:
            input_einop_pattern = " ".join(in_pattern_splits[1:])
        prompt = prompt[0] if isinstance(prompt, list) else prompt
        einop_pattern = f"{input_einop_pattern} -> T H W C"
        for i, (file_name, video) in enumerate(video_dict.items()):
            if len(in_pattern_splits) == 5:
                video = video[0]
            video = rearrange(video, einop_pattern) * scale + offset
            save_prompt = prompt if i == 0 else None
            self.save_video(
                video,
                file_name,
                fps=fps,
                prompt=save_prompt,
            )
