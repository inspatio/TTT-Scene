#!/usr/bin/env python3
"""
Real-time Render Worker
将用户实时操作映射到渲染结果
"""

import time
import cv2
import numpy as np
import os
from pathlib import Path
import glob
import torch
import torch.nn.functional as F
import open3d as o3d
import torchvision
from datetime import datetime
from typing import List, Tuple, Optional
from dataclasses import dataclass

from ours_v2v.movement_strategies import MovementStrategy


@dataclass
class RenderConfig:
    """渲染配置"""
    render_scale: float = 1.0
    final_width: int = 832
    final_height: int = 480
    point_size: int = 2
    bg_color: int = 0
    ss_ratio: float = 1.0  # 超采样比例（1.0=无超采样，2.0=2倍超采样）
    device: str = "cuda"
    # 扇形移动限制配置
    sector_radius: float = 1.0  # 移动半径（从初始点开始，米）
    sector_angle: float = 180.0  # 单侧角度（度数，180=完整圆）
    # 视角限制配置
    view_cone_angle: float = 15.0  # 圆锥模式：朝向偏离角度（度）
    lookat: list = None  # 视线看向的目标点（世界绝对坐标 [x, y, z]），默认 [0, 0, 3]


@dataclass
class Operation:
    """单帧操作"""
    move_x: float
    move_y: float
    look_x: float
    look_y: float


@dataclass
class RenderResult:
    """渲染结果"""
    frame_idx: int
    rgb_image: np.ndarray  # [H, W, 3] BGR
    mask_image: np.ndarray  # [H, W] uint8
    camera_pose: torch.Tensor  # [4, 4] 相机位姿
    render_time: float  # 渲染耗时（秒）
    at_move_boundary: bool = False  # 是否被边界纠正（每次纠正都为True）
    at_view_boundary: bool = False  # 是否从视角限制外被纠正回来（仅在首次纠正时为True）


def geometry_path(scene_folder):
    local=Path(scene_folder)/'geometry'
    if (local/'order.json').is_file():return local
    root=os.environ.get('LIVE_ROOT')
    return Path(root)/'ppt_geometry'/Path(scene_folder).name if root else None

class RenderWorker:
    """
    实时渲染 Worker

    功能：
    1. 预加载所有场景的点云序列和相机参数
    2. 支持快速切换场景（纯内存操作）
    3. 根据用户操作实时更新相机位姿
    4. 渲染 RGB 图像和 Mask
    """

    def __init__(self, scene_folders: List[str], config: RenderConfig = None, scene_configs: dict = None):
        """
        初始化 Render Worker，预加载所有场景

        Args:
            scene_folders: 场景文件夹路径列表，每个包含：
                - frames_pcd/*.ply
                - intrinsic.txt
                - extrinsic.txt
            config: 渲染配置
            scene_configs: 场景特定配置字典 {scene_folder: {'sector_radius': float, 'sector_angle': float}}
        """
        self.config = config
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.scene_configs = scene_configs or {}  # 保存场景配置

        print(f"[Render Worker] Initializing on {self.device}...")

        # With prewarm, move first-use geometry I/O ahead of the browser session.
        self.scenes = {}  # scene_folder -> scene_data
        self.scene_folders = set(scene_folders)
        preload = scene_folders if os.environ.get('LIVE_PRELOAD_SCENES') == '1' else scene_folders[:1]
        for scene_folder in preload:
            scene_id = os.path.basename(scene_folder)
            print(f"[Render Worker] Loading scene: {scene_id}")
            scene_data = self._load_scene_data(scene_folder)
            if scene_data:
                self.scenes[scene_folder] = scene_data
                print(f"[Render Worker]   ✅ {scene_id}: {len(scene_data['point_clouds'])} point clouds")

        # 当前激活的场景
        self.current_scene_folder = None
        self.current_scene = None
        self.current_pose = None
        self.K_render = None
        self.frame_intrinsics = []
        self.frame_w2c = []
        self.point_clouds = []
        self.video2_point_cloud = None
        self.point_cloud_save_interval = 30
        self.artifact_output_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "temp",
        )
        self.artifact_run_dir = None
        self._saved_point_cloud_frames = set()
        self._saved_render_rgb_frames = set()
        self._saved_render_mask_frames = set()
        os.makedirs(self.artifact_output_root, exist_ok=True)
        self.gt_video = None  # 当前场景的 GT 视频 [T, C, H, W]
        self.current_move_speed = 0.0  # 由 switch_scene() 从 scene_config 设置
        self.current_rot_speed = 0.0
        self.movement_strategy: Optional[MovementStrategy] = None

        # 如果有场景，默认激活第一个
        if self.scenes:
            first_scene = list(self.scenes.keys())[0]
            self.switch_scene(first_scene)

        print(f"[Render Worker] ✅ Initialization complete!")
        print(f"  - Loaded {len(self.scenes)} scenes")
        print(f"  - Resolution: {self.config.final_width}x{self.config.final_height}")

    def _load_scene_data(self, scene_folder: str) -> Optional[dict]:
        """加载单个场景的数据"""
        try:
            ply_folder = os.path.join(scene_folder, "frames_pcd")
            intrinsic_path = os.path.join(scene_folder, "intrinsic.txt")
            extrinsic_path = os.path.join(scene_folder, "extrinsic.txt")

            # 1. 加载内参
            all_k_mats = np.atleast_2d(np.loadtxt(intrinsic_path))
            if all_k_mats.shape[0] % 3 != 0 or all_k_mats.shape[1] < 3:
                raise ValueError(f"Invalid intrinsic matrix layout: {all_k_mats.shape}")
            frame_intrinsics = [
                torch.tensor(all_k_mats[i:i + 3, :3].astype(np.float32), device=self.device)
                for i in range(0, all_k_mats.shape[0], 3)
            ]
            initial_K = frame_intrinsics[0]

            # 缩放内参到目标分辨率
            orig_cx, orig_cy = initial_K[0, 2].item(), initial_K[1, 2].item()
            scale_x = self.config.final_width / (orig_cx * 2)
            scale_y = self.config.final_height / (orig_cy * 2)

            K_render = initial_K.clone()
            K_render[0, 0] *= scale_x
            K_render[1, 1] *= scale_y
            K_render[0, 2] = self.config.final_width / 2.0
            K_render[1, 2] = self.config.final_height / 2.0

            # 2. 加载初始位姿
            data = np.atleast_2d(np.loadtxt(extrinsic_path))
            if data.shape[0] % 3 != 0 or data.shape[1] < 4:
                raise ValueError(f"Invalid extrinsic matrix layout: {data.shape}")
            frame_w2c = []
            for i in range(0, data.shape[0], 3):
                w2c_34 = data[i:i + 3, :4].astype(np.float32)
                w2c = np.vstack([w2c_34, np.array([[0, 0, 0, 1]], dtype=np.float32)])
                frame_w2c.append(torch.tensor(w2c, dtype=torch.float32, device=self.device))
            initial_pose = torch.linalg.inv(frame_w2c[0])

            # 3. 加载点云序列
            ply_files = sorted(f for f in glob.glob(os.path.join(ply_folder, "*.ply")) if os.path.isfile(f))
            geometry=geometry_path(scene_folder)
            projection=None
            if not ply_files and geometry is not None and (geometry/'order.json').is_file():
                from .ppt_projection import Projection
                projection=Projection(geometry,self.device)
            if not ply_files and projection is None:
                raise FileNotFoundError(f'No PLY or prepared projection geometry in {scene_folder}')
            point_clouds = [(torch.empty((0,3),device=self.device),torch.empty((0,3),device=self.device))]*len(projection.order) if projection else []
            point_clouds_by_inode = {}
            for ply_file in ply_files:
                file_stat = os.stat(ply_file)
                identity = (file_stat.st_dev, file_stat.st_ino) if file_stat.st_ino else ply_file
                if identity not in point_clouds_by_inode:
                    point_clouds_by_inode[identity] = self._load_ply(ply_file)
                pts, cls = point_clouds_by_inode[identity]
                if pts is not None:
                    point_clouds.append((pts, cls))

            # 4. 加载可选的补充点云。选定时间 t 后，它会与对应帧点云拼接。
            video2_path = os.path.join(scene_folder, "video2.ply")
            video2_point_cloud = None
            if os.path.exists(video2_path):
                video2_points, video2_colors = self._load_ply(video2_path)
                if video2_points is None:
                    raise ValueError(f"Failed to load supplemental point cloud: {video2_path}")
                video2_point_cloud = (video2_points, video2_colors)
            else:
                print(f"[Render Worker] No video2.ply in {scene_folder}; skipping point cloud merge")

            # 5. 加载 GT 视频（如果存在）
            scene_name = os.path.basename(scene_folder)
            video_path = os.path.join(scene_folder, f"{scene_name}.mp4")
            gt_video = None

            if os.path.exists(video_path):
                try:
                    # 使用 torchvision 加载视频
                    # 返回 [T, H, W, C] uint8 tensor
                    video_frames, _, _ = torchvision.io.read_video(video_path, pts_unit='sec')

                    # 转换为 [T, C, H, W] float32 [0, 1]
                    gt_video = video_frames.permute(0, 3, 1, 2).float() / 255.0

                    # Resize 到目标分辨率
                    if gt_video.shape[2] != self.config.final_height or gt_video.shape[3] != self.config.final_width:
                        gt_video = F.interpolate(
                            gt_video,
                            size=(self.config.final_height, self.config.final_width),
                            mode='bilinear',
                            align_corners=False
                        )

                    # 移到 GPU
                    gt_video = gt_video.to(self.device)

                    print(f"[Render Worker] Loaded GT video: {video_path}, shape={gt_video.shape}")
                except Exception as e:
                    print(f"[Render Worker] Warning: Failed to load GT video {video_path}: {e}")
                    gt_video = None
            else:
                print(f"[Render Worker] No GT video found at {video_path}")

            # 5. 读取场景配置（如果在 scene_configs 中）
            sector_radius = self.config.sector_radius  # 使用全局默认值
            sector_angle = self.config.sector_angle
            view_cone_angle = self.config.view_cone_angle
            lookat = self.config.lookat
            move_speed = 0.0
            rot_speed = 0.0
            walkable_grid = None

            if scene_folder in self.scene_configs:
                scene_cfg = self.scene_configs[scene_folder]
                sector_radius = scene_cfg.get('sector_radius', sector_radius)
                sector_angle = scene_cfg.get('sector_angle', sector_angle)
                view_cone_angle = scene_cfg.get('view_cone_angle', view_cone_angle)
                lookat = scene_cfg.get('lookat', lookat)
                move_speed = scene_cfg.get('move_speed', move_speed)
                rot_speed = scene_cfg.get('rot_speed', rot_speed)
                walkable_grid = scene_cfg.get('walkable_grid', None)
                print(f"[Render Worker] Scene {scene_name}: sector_radius={sector_radius}, sector_angle={sector_angle}")
                print(f"[Render Worker]   View limit: cone_angle={view_cone_angle}, lookat={lookat}")

            return {
                'K_render': K_render,
                'ppt_projection': projection,
                'initial_pose': initial_pose,
                'frame_intrinsics': frame_intrinsics,
                'frame_w2c': frame_w2c,
                'point_clouds': point_clouds,
                'video2_point_cloud': video2_point_cloud,
                'gt_video': gt_video,  # [T, C, H, W] float32 [0, 1] on GPU
                'free_camera': self.scene_configs.get(scene_folder, {}).get('free_camera', False),
                'sector_radius': sector_radius,
                'sector_angle': sector_angle,
                'view_cone_angle': view_cone_angle,
                'lookat': lookat,
                'move_speed': move_speed,
                'rot_speed': rot_speed,
                'walkable_grid': walkable_grid,
            }

        except Exception as e:
            print(f"[Render Worker] Error loading scene {scene_folder}: {e}")
            return None

    def _load_ply(self, ply_path: str) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """加载单个点云文件"""
        try:
            pcd = o3d.io.read_point_cloud(ply_path)
            if not pcd.has_points():
                return None, None

            pts = np.asarray(pcd.points, dtype=np.float32)
            cls = np.asarray(pcd.colors, dtype=np.float32)

            return torch.from_numpy(pts).to(self.device), torch.from_numpy(cls).to(self.device)
        except Exception as e:
            print(f"[Render Worker] Warning: Failed to load {ply_path}: {e}")
            return None, None

    def switch_scene(self, scene_folder: str, limit_overrides: dict = None, scene_config: dict = None) -> bool:
        """
        切换到指定场景（纯内存操作，几乎零延迟）

        Args:
            scene_folder: 场景文件夹路径
            limit_overrides: 前端传来的限制参数覆盖（sector_radius, sector_angle, view_cone_angle, lookat, move_speed, rot_speed）
            scene_config: 从主进程传入的最新 scene_config（动态重载），优先级高于预加载缓存

        Returns:
            bool: 是否切换成功
        """
        if scene_folder not in self.scenes and scene_folder in self.scene_folders:
            scene_data = self._load_scene_data(scene_folder)
            if scene_data is not None:
                self.scenes[scene_folder] = scene_data
        if scene_folder not in self.scenes:
            print(f"[Render Worker] Scene not found: {scene_folder}")
            return False

        self.current_scene_folder = scene_folder
        self.current_scene = self.scenes[scene_folder]
        self.current_pose = self.current_scene['initial_pose'].clone()
        self._start_artifact_run()

        # 如果主进程传入了最新的 scene_config，用它更新缓存的场景数据
        if scene_config:
            for key in ('sector_radius', 'sector_angle', 'view_cone_angle',
                        'lookat', 'move_speed', 'rot_speed', 'walkable_grid', 'free_camera'):
                if key in scene_config:
                    self.current_scene[key] = scene_config[key]

        # 设置当前场景的属性（兼容旧代码）
        self.K_render = self.current_scene['K_render']
        self.frame_intrinsics = self.current_scene['frame_intrinsics']
        self.frame_w2c = self.current_scene['frame_w2c']
        self.point_clouds = self.current_scene['point_clouds']
        self.video2_point_cloud = self.current_scene['video2_point_cloud']
        self.gt_video = self.current_scene.get('gt_video', None)  # 保存 GT 视频引用

        # 更新当前场景的扇形配置
        self.config.sector_radius = self.current_scene.get('sector_radius', self.config.sector_radius)
        self.config.sector_angle = self.current_scene.get('sector_angle', self.config.sector_angle)

        # 更新当前场景的视角限制配置
        self.config.view_cone_angle = self.current_scene.get('view_cone_angle', self.config.view_cone_angle)
        self.config.lookat = self.current_scene.get('lookat', self.config.lookat)

        # 更新 move_speed/rot_speed（从 scene_config 获取，_scan_scenes 已保证有值）
        self.current_move_speed = self.current_scene['move_speed']
        self.current_rot_speed = self.current_scene['rot_speed']

        # 应用前端覆盖参数（优先级最高）
        if limit_overrides:
            if 'sector_radius' in limit_overrides:
                self.config.sector_radius = limit_overrides['sector_radius']
            if 'sector_angle' in limit_overrides:
                self.config.sector_angle = limit_overrides['sector_angle']
            if 'view_cone_angle' in limit_overrides:
                self.config.view_cone_angle = limit_overrides['view_cone_angle']
            if 'lookat' in limit_overrides:
                self.config.lookat = limit_overrides['lookat']
            if 'move_speed' in limit_overrides:
                self.current_move_speed = limit_overrides['move_speed']
            if 'rot_speed' in limit_overrides:
                self.current_rot_speed = limit_overrides['rot_speed']

        # 创建移动限制策略
        strategy_config = {
            'sector_radius': self.config.sector_radius,
            'sector_angle': self.config.sector_angle,
            'walkable_grid': self.current_scene.get('walkable_grid', None),
        }
        initial_pose_np = self.current_scene['initial_pose'].cpu().numpy()
        self.movement_strategy = None if self.current_scene.get('free_camera', False) else (
            MovementStrategy.create_from_config(strategy_config, initial_pose_np, self.device))

        scene_id = os.path.basename(scene_folder)
        print(f"[Render Worker] Switched to scene: {scene_id}")
        print(f"[Render Worker]   Movement strategy: {self.movement_strategy}")
        print(f"[Render Worker]   Sector radius: {self.config.sector_radius}, angle: {self.config.sector_angle}")
        print(f"[Render Worker]   View limit: cone_angle={self.config.view_cone_angle}, lookat={self.config.lookat}")
        print(f"[Render Worker]   Move speed: {self.current_move_speed}, Rot speed: {self.current_rot_speed}")
        if limit_overrides:
            print(f"[Render Worker]   Limit overrides applied: {limit_overrides}")
        if self.gt_video is not None:
            print(f"[Render Worker] GT video available: {self.gt_video.shape[0]} frames")
        return True

    def _start_artifact_run(self) -> None:
        """Start a fresh timestamped artifact directory for this page/session run."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        scene_id = os.path.basename(self.current_scene_folder)
        self.artifact_run_dir = os.path.join(
            self.artifact_output_root, f"{timestamp}_{scene_id}")
        for subdir in ("point_cloud", "render_rgb", "mask", "comparison"):
            os.makedirs(os.path.join(self.artifact_run_dir, subdir), exist_ok=True)
        self._saved_point_cloud_frames.clear()
        self._saved_render_rgb_frames.clear()
        self._saved_render_mask_frames.clear()
        print(f"[Render Worker] New artifact run: {self.artifact_run_dir}")

    def reset_pose(self):
        """重置相机位姿到当前场景的初始状态"""
        if self.current_scene:
            self.current_pose = self.current_scene['initial_pose'].clone()
            print(f"[Render Worker] Pose reset to: {self.current_pose[:3, 3].cpu().numpy()}")

    def clamp_view_direction(self, pose: torch.Tensor) -> torch.Tensor:
        """
        限制相机视角方向（圆锥限制，参考方向为当前位置→lookat）

        Args:
            pose: 4x4 变换矩阵

        Returns:
            clamped_pose: 限制后的 4x4 变换矩阵
        """
        if self.current_scene is None or self.current_scene.get('free_camera', False):
            return pose
        return self._clamp_view_cone(pose)

    def _clamp_view_cone(self, pose: torch.Tensor) -> torch.Tensor:
        """
        圆锥限制：限制相机朝向与参考方向的夹角不超过阈值
        参考方向 = 从当前相机位置指向 lookat 的向量

        Args:
            pose: 4x4 变换矩阵

        Returns:
            clamped_pose: 限制后的 4x4 变换矩阵
        """
        # 确定 lookat 位置（世界绝对坐标）
        lookat_cfg = self.config.lookat
        if lookat_cfg is not None and len(lookat_cfg) == 3:
            lookat_world = torch.tensor(lookat_cfg, device=self.device, dtype=torch.float32)
        else:
            # 默认 lookat = [0, 0, 3]
            lookat_world = torch.tensor([0.0, 0.0, 3.0], device=self.device, dtype=torch.float32)

        # 当前相机位置
        current_pos = pose[:3, 3]

        # 参考方向 = 从当前位置指向 lookat
        reference_direction = lookat_world - current_pos
        ref_norm = torch.norm(reference_direction)

        if ref_norm < 1e-6:
            # 相机位置与 lookat 重合，不限制视角
            return pose

        reference_direction = reference_direction / ref_norm

        # 当前朝向（+Z 轴方向，与移动方向一致）
        current_direction = pose[:3, 2]
        current_direction = current_direction / torch.norm(current_direction)

        # 计算夹角
        cos_angle = torch.dot(reference_direction, current_direction)
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        angle = torch.acos(cos_angle)

        # 检查是否超过阈值
        max_angle = torch.tensor(np.radians(self.config.view_cone_angle), device=self.device, dtype=torch.float32)

        if angle > max_angle:
            # 计算旋转轴（垂直于两个方向向量）
            rotation_axis = torch.cross(reference_direction, current_direction, dim=0)
            axis_norm = torch.norm(rotation_axis)

            if axis_norm > 1e-6:
                rotation_axis = rotation_axis / axis_norm

                # 使用罗德里格斯公式将 reference_direction 旋转 max_angle 得到边界方向
                K = torch.tensor([
                    [0, -rotation_axis[2], rotation_axis[1]],
                    [rotation_axis[2], 0, -rotation_axis[0]],
                    [-rotation_axis[1], rotation_axis[0], 0]
                ], device=self.device, dtype=torch.float32)

                R_boundary = (
                    torch.eye(3, device=self.device, dtype=torch.float32) +
                    torch.sin(max_angle) * K +
                    (1 - torch.cos(max_angle)) * (K @ K)
                )

                # 计算边界方向
                clamped_direction = R_boundary @ reference_direction

                # 重构旋转矩阵
                new_forward = clamped_direction
                world_up = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32)

                new_right = torch.cross(world_up, new_forward)
                new_right_norm = torch.norm(new_right)

                if new_right_norm > 1e-6:
                    new_right = new_right / new_right_norm
                else:
                    new_right = pose[:3, 0].clone()
                    new_right = new_right / torch.norm(new_right)

                new_up = torch.cross(new_forward, new_right)
                new_up = new_up / torch.norm(new_up)

                clamped_pose = pose.clone()
                clamped_pose[:3, 0] = new_right
                clamped_pose[:3, 1] = new_up
                clamped_pose[:3, 2] = new_forward

                return clamped_pose

        return pose

    def get_rotation_angles(self, operation: Operation) -> Tuple[float, float]:
        """
        根据操作计算旋转角度（用于世界坐标系旋转）

        Args:
            operation: 用户操作

        Returns:
            (rad_yaw, rad_pitch): 旋转角度（弧度）
        """
        rad_yaw = np.radians(operation.look_x * self.current_rot_speed)
        rad_pitch = np.radians(operation.look_y * self.current_rot_speed)

        # 🆕 调试日志：打印输入和计算结果
        # print(f"[Transform Debug] 输入操作:")
        # print(f"  operation.look_x = {operation.look_x:.6f}")
        # print(f"  operation.look_y = {operation.look_y:.6f}")
        # print(f"  rot_speed = {self.current_rot_speed}")
        # print(f"  计算后的旋转角度:")
        # print(f"    rad_yaw = {rad_yaw:.6f} rad = {np.degrees(rad_yaw):.6f}°")
        # print(f"    rad_pitch = {rad_pitch:.6f} rad = {np.degrees(rad_pitch):.6f}°")

        return rad_yaw, rad_pitch

    def get_translation(self, operation: Operation) -> Tuple[float, float]:
        """
        根据操作计算平移量（在相机局部坐标系中）

        Args:
            operation: 用户操作

        Returns:
            (tx, tz): 平移量
        """
        tx = operation.move_x * self.current_move_speed
        tz = operation.move_y * self.current_move_speed
        return tx, tz

    def render_frame(self, operation: Operation, point_cloud_idx: Optional[int] = None, *, gpu_rgb=False) -> RenderResult:
        """
        渲染单帧

        Args:
            operation: 用户操作
            point_cloud_idx: 点云索引（如果为 None，自动循环使用）

        Returns:
            RenderResult: 渲染结果
        """
        # 1. 更新相机位姿
        # 1.1 获取旋转角度和平移量
        rad_yaw, rad_pitch = self.get_rotation_angles(operation)
        tx, tz = self.get_translation(operation)

        # 1.2 提取当前位置和旋转
        current_pos = self.current_pose[:3, 3].clone()
        current_rot = self.current_pose[:3, :3].clone()

        # 1.3 在世界坐标系中应用旋转
        # Yaw 旋转矩阵（绕世界坐标系 Y 轴）
        cos_y, sin_y = np.cos(rad_yaw), np.sin(rad_yaw)
        R_yaw_world = torch.tensor([
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y]
        ], device=self.device, dtype=torch.float32)

        # Pitch 旋转绕相机局部 X 轴（右方向）
        # 使用局部坐标系避免 yaw 后 pitch 方向不一致导致的翻转问题
        cos_p, sin_p = np.cos(rad_pitch), np.sin(rad_pitch)
        R_pitch_local = torch.tensor([
            [1, 0, 0],
            [0, cos_p, -sin_p],
            [0, sin_p, cos_p]
        ], device=self.device, dtype=torch.float32)

        # 先在局部坐标系应用 Pitch，再在世界坐标系应用 Yaw
        # current_rot @ R_pitch_local: 在相机局部右轴上做俯仰
        # R_yaw_world @ (...): 在世界 Y 轴上做偏航
        new_rot = R_yaw_world @ (current_rot @ R_pitch_local)

        # 应用平移
        local_translation = torch.tensor(
            [tx, 0, tz],
            device=self.device, dtype=torch.float32)
        world_translation = current_rot @ local_translation

        # 1.5 计算新位置
        new_pos = current_pos + world_translation

        # 1.6 策略钳位
        raw_at_move_boundary = False
        if self.movement_strategy is not None:
            initial_pos = self.current_scene['initial_pose'][:3, 3]
            initial_pose = self.current_scene['initial_pose']
            new_pos, raw_at_move_boundary = self.movement_strategy.clamp_position(
                current_pos, new_pos, initial_pos, initial_pose, self.device)

        # 1.7 构造新的位姿矩阵
        self.current_pose = torch.eye(4, device=self.device, dtype=torch.float32)
        self.current_pose[:3, :3] = new_rot
        self.current_pose[:3, 3] = new_pos

        # 2. 限制视角方向
        pose_before_view_clamp = self.current_pose.clone()
        self.current_pose = self.clamp_view_direction(self.current_pose)
        raw_at_view_boundary = not torch.equal(pose_before_view_clamp[:3, :3], self.current_pose[:3, :3])

        # 边界纠正信号：每次被纠正都触发（前端用计数器接收，每次递增触发动画）
        at_move_boundary = raw_at_move_boundary
        at_view_boundary = raw_at_view_boundary

        # 3. 获取点云
        if point_cloud_idx is None:
            # 自动循环
            point_cloud_idx = 0  # 可以根据需要实现循环逻辑

        sequence_index = point_cloud_idx
        point_cloud_idx = point_cloud_idx % len(self.point_clouds)
        points, colors = self.point_clouds[point_cloud_idx]
        if self.video2_point_cloud is not None:
            video2_points, video2_colors = self.video2_point_cloud
            video2_points, video2_colors = self._keep_invisible_video2_points(
                video2_points, video2_colors, point_cloud_idx)
            points = torch.cat([points, video2_points], dim=0)
            colors = torch.cat([colors, video2_colors], dim=0)

        # 5. 渲染（计时只统计纯渲染时间）
        t_start = time.time()
        quality_dir = geometry_path(self.current_scene_folder)
        if quality_dir is not None and (quality_dir / 'order.json').is_file():
            from .ppt_projection import Projection
            projection = self.current_scene.get('ppt_projection')
            if projection is None:
                projection = Projection(quality_dir, self.device)
                self.current_scene['ppt_projection'] = projection
                print(f'[Render Worker] PPT projection active for {quality_dir.name}', flush=True)
            n = min(249, len(projection.order))
            t = sequence_index % max(1,2*n-2)
            ref_index = min(t, max(0,2*n-2-t))
            # REF_CLOCK_OVERRIDE: use the same source clock as the encoded reference.
            clock = getattr(self, 'reference_clock_override', None)
            if clock is not None:
                ref_index = clock[min(sequence_index, len(clock)-1)]
            anchor = self.current_scene['initial_pose']
            target_w2c = torch.linalg.inv(self.current_pose) @ anchor
            self.last_source_index = ref_index
            initial = sequence_index == 0 and torch.allclose(self.current_pose, anchor, atol=1e-6, rtol=0)
            self.K_render = projection.k
            rgb_img, mask_img = projection.frame(ref_index, target_w2c, initial=initial)
            if not gpu_rgb:
                rgb_img=rgb_img.cpu().numpy()[...,::-1].copy()
                mask_img=mask_img.cpu().numpy()
        else:
            rgb_img, mask_img = self._render_batch(points, colors, gpu_rgb=gpu_rgb)
        # `points/colors` are the exact tensor objects consumed by _render_batch;
        # rgb_img/mask_img are its exact outputs.
        if not gpu_rgb:
            self._save_point_cloud_if_needed(points, colors, point_cloud_idx)
            self._save_render_rgb_if_needed(rgb_img, point_cloud_idx)
            self._save_render_mask_if_needed(mask_img, point_cloud_idx)
        t_end = time.time()

        return RenderResult(
            frame_idx=point_cloud_idx,
            rgb_image=rgb_img,
            mask_image=mask_img,
            camera_pose=self.current_pose.clone(),
            render_time=t_end - t_start,
            at_move_boundary=at_move_boundary,
            at_view_boundary=at_view_boundary,
        )

    def _keep_invisible_video2_points(
        self,
        points: torch.Tensor,
        colors: torch.Tensor,
        frame_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keep only video2 points outside source camera ``frame_idx``'s view."""
        if points.numel() == 0:
            return points, colors

        intrinsic_idx = min(frame_idx, len(self.frame_intrinsics) - 1)
        extrinsic_idx = min(frame_idx, len(self.frame_w2c) - 1)
        K = self.frame_intrinsics[intrinsic_idx]
        w2c = self.frame_w2c[extrinsic_idx]

        points_h = torch.cat([
            points,
            torch.ones(
                (points.shape[0], 1), device=points.device, dtype=points.dtype),
        ], dim=1)
        camera_points = (points_h @ w2c.T)[:, :3]
        z = camera_points[:, 2]
        in_front = z > 0
        safe_z = torch.where(in_front, z, torch.ones_like(z))
        u = K[0, 0] * camera_points[:, 0] / safe_z + K[0, 2]
        v = K[1, 1] * camera_points[:, 1] / safe_z + K[1, 2]

        # Scene metadata follows the existing width=2*cx, height=2*cy convention.
        source_width = K[0, 2] * 2
        source_height = K[1, 2] * 2
        visible = (
            in_front
            & (u >= 0) & (u < source_width)
            & (v >= 0) & (v < source_height)
        )
        invisible = ~visible
        return points[invisible], colors[invisible]

    def _save_point_cloud_if_needed(
        self,
        points: torch.Tensor,
        colors: torch.Tensor,
        frame_idx: int,
    ) -> None:
        """Save the combined point cloud every N source frames."""
        if frame_idx % self.point_cloud_save_interval != 0:
            return

        if frame_idx in self._saved_point_cloud_frames:
            return

        try:
            output_dir = os.path.join(self.artifact_run_dir, "point_cloud")
            output_path = os.path.join(output_dir, f"{frame_idx:06d}.ply")
            temp_path = f"{output_path}.tmp"

            points_np = points.detach().float().cpu().numpy()
            colors_np = colors.detach().float().cpu().numpy()
            self._write_binary_ply_float32(temp_path, points_np, colors_np)
            os.replace(temp_path, output_path)

            self._saved_point_cloud_frames.add(frame_idx)
            print(f"[Render Worker] Saved combined point cloud: {output_path}")
        except Exception as e:
            # Debug export must not interrupt the render/generation pipeline.
            print(f"[Render Worker] Warning: Failed to save point cloud frame {frame_idx}: {e}")

    def _save_render_rgb_if_needed(
        self,
        rgb_image: np.ndarray,
        frame_idx: int,
    ) -> None:
        """Save the exact BGR image returned by the point-cloud renderer."""
        if frame_idx % self.point_cloud_save_interval != 0:
            return

        if frame_idx in self._saved_render_rgb_frames:
            return

        try:
            output_dir = os.path.join(self.artifact_run_dir, "render_rgb")
            output_path = os.path.join(output_dir, f"{frame_idx:06d}.png")
            temp_path = os.path.join(output_dir, f"{frame_idx:06d}.tmp.png")

            if not cv2.imwrite(temp_path, rgb_image):
                raise IOError(f"OpenCV failed to write {temp_path}")
            os.replace(temp_path, output_path)

            self._saved_render_rgb_frames.add(frame_idx)
            print(f"[Render Worker] Saved rendered RGB: {output_path}")
        except Exception as e:
            # Debug export must not interrupt the render/generation pipeline.
            print(f"[Render Worker] Warning: Failed to save rendered RGB frame {frame_idx}: {e}")

    def _save_render_mask_if_needed(
        self,
        mask_image: np.ndarray,
        frame_idx: int,
    ) -> None:
        """Save the exact visibility mask returned by the point-cloud renderer."""
        if frame_idx % self.point_cloud_save_interval != 0:
            return

        if frame_idx in self._saved_render_mask_frames:
            return

        try:
            output_dir = os.path.join(self.artifact_run_dir, "mask")
            output_path = os.path.join(output_dir, f"{frame_idx:06d}.png")
            temp_path = os.path.join(output_dir, f"{frame_idx:06d}.tmp.png")

            if not cv2.imwrite(temp_path, mask_image):
                raise IOError(f"OpenCV failed to write {temp_path}")
            os.replace(temp_path, output_path)

            self._saved_render_mask_frames.add(frame_idx)
            print(f"[Render Worker] Saved rendered mask: {output_path}")
        except Exception as e:
            print(f"[Render Worker] Warning: Failed to save rendered mask frame {frame_idx}: {e}")

    @staticmethod
    def _write_binary_ply_float32(
        output_path: str,
        points: np.ndarray,
        colors: np.ndarray,
    ) -> None:
        """Write a viewer-compatible binary PLY with float32 XYZ and uint8 RGB."""
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points [N, 3], got {points.shape}")
        if colors.shape != points.shape:
            raise ValueError(
                f"Point/color shape mismatch: {points.shape} vs {colors.shape}")

        vertex_dtype = np.dtype([
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
        ])
        vertices = np.empty(points.shape[0], dtype=vertex_dtype)
        vertices['x'] = points[:, 0]
        vertices['y'] = points[:, 1]
        vertices['z'] = points[:, 2]
        rgb = np.clip(colors, 0.0, 1.0)
        rgb = np.rint(rgb * 255.0).astype(np.uint8)
        vertices['red'] = rgb[:, 0]
        vertices['green'] = rgb[:, 1]
        vertices['blue'] = rgb[:, 2]

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            "comment Created by RTVM\n"
            f"element vertex {len(vertices)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode('ascii')
        with open(output_path, 'wb') as output_file:
            output_file.write(header)
            vertices.tofile(output_file)

    def _render_batch(
        self,
        points: torch.Tensor,
        colors: torch.Tensor,
        *, gpu_rgb=False,
    ):
        """
        核心渲染函数（基于 Z-buffer 的点云光栅化）

        Args:
            points: [N, 3] 点云坐标
            colors: [N, 3] 点云颜色 (RGB, 0-1)

        Returns:
            rgb_image: [H, W, 3] BGR uint8
            mask_image: [H, W] uint8
        """
        def blank():
            if gpu_rgb:
                shape = (self.config.final_height, self.config.final_width)
                return (torch.zeros((*shape, 3), device=self.device, dtype=torch.uint8),
                        torch.zeros(shape, device=self.device, dtype=torch.uint8))
            return (
                np.zeros((self.config.final_height, self.config.final_width, 3), dtype=np.uint8),
                np.zeros((self.config.final_height, self.config.final_width), dtype=np.uint8)
            )

        if points is None or points.shape[0] == 0:
            return blank()

        # 超采样分辨率
        if self.config.ss_ratio > 1.0:
            H_high = int(self.config.final_height * self.config.ss_ratio)
            W_high = int(self.config.final_width * self.config.ss_ratio)

            # 缩放内参（避免 clone，直接计算缩放后的值）
            fx = self.K_render[0, 0] * self.config.ss_ratio
            fy = self.K_render[1, 1] * self.config.ss_ratio
            cx = self.K_render[0, 2] * self.config.ss_ratio
            cy = self.K_render[1, 2] * self.config.ss_ratio

            # 点大小
            p_size_high = int(self.config.point_size * self.config.ss_ratio)
            if p_size_high % 2 == 0:
                p_size_high += 1
        else:
            H_high = self.config.final_height
            W_high = self.config.final_width
            fx = self.K_render[0, 0]
            fy = self.K_render[1, 1]
            cx = self.K_render[0, 2]
            cy = self.K_render[1, 2]
            p_size_high = self.config.point_size

        # 1. 世界坐标 → 相机坐标
        w2c = torch.linalg.inv(self.current_pose)
        N = points.shape[0]
        points_h = torch.cat([points, torch.ones((N, 1), device=self.device)], dim=1)
        cam_xyz = (points_h @ w2c.T)[:, :3]
        z = cam_xyz[:, 2]

        # 2. 过滤背后的点
        mask_z = (z > 0.1)
        if mask_z.sum() == 0:
            return blank()

        xyz = cam_xyz[mask_z]
        rgb = colors[mask_z]
        z = z[mask_z]

        # 3. 3D → 2D 投影（使用预计算的内参）
        u_float = (fx * xyz[:, 0] / z) + cx
        v_float = (fy * xyz[:, 1] / z) + cy

        # 4. 点膨胀（splatting）
        if p_size_high > 1:
            radius = p_size_high // 2
            offset_range = torch.arange(-radius, radius + 1, device=self.device)
            dy, dx = torch.meshgrid(offset_range, offset_range, indexing='ij')
            dx, dy = dx.flatten(), dy.flatten()

            u_final = torch.round(u_float.unsqueeze(1) + dx.unsqueeze(0)).long().view(-1)
            v_final = torch.round(v_float.unsqueeze(1) + dy.unsqueeze(0)).long().view(-1)
            z_final = z.unsqueeze(1).expand(-1, dx.shape[0]).reshape(-1)
            rgb_final = rgb.unsqueeze(1).expand(-1, dx.shape[0], 3).reshape(-1, 3)
        else:
            u_final = torch.round(u_float).long()
            v_final = torch.round(v_float).long()
            z_final = z
            rgb_final = rgb

        # 5. 边界检查
        valid = (u_final >= 0) & (u_final < W_high) & (v_final >= 0) & (v_final < H_high)
        u = u_final[valid]
        v = v_final[valid]
        rgb = rgb_final[valid]
        z = z_final[valid]

        # 6. Z-buffer 深度测试
        indices = v * W_high + u
        depth_buffer = torch.full((H_high * W_high,), float('inf'), device=self.device)
        depth_buffer.scatter_reduce_(0, indices, z, reduce='min', include_self=True)
        is_closest = (z <= depth_buffer[indices] + 1e-4)

        final_u = u[is_closest]
        final_v = v[is_closest]
        final_rgb = rgb[is_closest]

        # 7. 渲染到 canvas
        canvas = torch.full((3, H_high, W_high), self.config.bg_color / 255.0, device=self.device)
        canvas[:, final_v, final_u] = final_rgb.permute(1, 0)

        # 8. 渲染 mask
        mask_canvas = torch.zeros((H_high, W_high), dtype=torch.uint8, device=self.device)
        mask_canvas[final_v, final_u] = 255

        # 9. 下采样到目标分辨率（使用 GPU 加速）
        if self.config.ss_ratio > 1.0:
            # 使用 PyTorch 的 interpolate 在 GPU 上下采样
            canvas_down = F.interpolate(
                canvas.unsqueeze(0),
                size=(self.config.final_height, self.config.final_width),
                mode='area'
            ).squeeze(0)

            mask_down = F.interpolate(
                mask_canvas.unsqueeze(0).unsqueeze(0).float(),
                size=(self.config.final_height, self.config.final_width),
                mode='nearest'
            ).squeeze(0).squeeze(0).to(torch.uint8)
        else:
            canvas_down = canvas
            mask_down = mask_canvas

        # 10. 转换为 numpy (RGB -> BGR)
        if gpu_rgb:
            return (canvas_down.permute(1, 2, 0) * 255).to(torch.uint8), mask_down
        img_final = (canvas_down.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img_final = cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR)
        mask_final = mask_down.cpu().numpy()

        return img_final, mask_final

    def render_sequence(self, operations: List[Operation], verbose: bool = True) -> List[RenderResult]:
        """
        渲染操作序列

        Args:
            operations: 操作列表
            verbose: 是否打印进度

        Returns:
            results: 渲染结果列表
        """
        results = []

        if verbose:
            print(f"[Render Worker] Rendering {len(operations)} frames...")

        for idx, op in enumerate(operations):
            # 点云索引循环使用
            pcd_idx = idx % len(self.point_clouds)

            result = self.render_frame(op, point_cloud_idx=pcd_idx)
            results.append(result)

            if verbose and (idx + 1) % 50 == 0:
                avg_time = np.mean([r.render_time for r in results])
                print(f"[Render Worker]   Frame {idx + 1}/{len(operations)} "
                      f"| Avg render time: {avg_time*1000:.2f}ms "
                      f"| FPS: {1.0/avg_time:.2f}")

        if verbose:
            total_time = sum(r.render_time for r in results)
            avg_time = total_time / len(results)
            print(f"[Render Worker] ✅ Rendering complete!")
            print(f"  - Total time: {total_time:.2f}s")
            print(f"  - Avg time per frame: {avg_time*1000:.2f}ms")
            print(f"  - Avg FPS: {1.0/avg_time:.2f}")

        return results


def load_operations_from_file(caozuo_path: str) -> List[Operation]:
    """
    从文件加载操作序列

    Args:
        caozuo_path: caozuo.txt 文件路径

    Returns:
        operations: 操作列表
    """
    operations = []
    with open(caozuo_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) == 4:
                move_x, move_y, look_x, look_y = map(float, parts)
                operations.append(Operation(move_x, move_y, look_x, look_y))
    return operations


def save_video_results(results: List[RenderResult], output_folder: str, fps: int = 30):
    """
    保存渲染结果为视频

    Args:
        results: 渲染结果列表
        output_folder: 输出文件夹
        fps: 帧率
    """
    import torchvision

    os.makedirs(output_folder, exist_ok=True)

    # 转换为 torch tensor
    rgb_frames = []
    mask_frames = []

    for result in results:
        # BGR → RGB
        rgb = cv2.cvtColor(result.rgb_image, cv2.COLOR_BGR2RGB)
        rgb_frames.append(torch.from_numpy(rgb))

        # Mask: grayscale → RGB
        mask_rgb = cv2.cvtColor(result.mask_image, cv2.COLOR_GRAY2RGB)
        mask_frames.append(torch.from_numpy(mask_rgb))

    # 保存视频
    rgb_path = os.path.join(output_folder, "render_output.mp4")
    mask_path = os.path.join(output_folder, "mask_output.mp4")

    torchvision.io.write_video(rgb_path, torch.stack(rgb_frames), fps=fps)
    torchvision.io.write_video(mask_path, torch.stack(mask_frames), fps=fps)

    print(f"[Save] Videos saved:")
    print(f"  - RGB: {rgb_path}")
    print(f"  - Mask: {mask_path}")


if __name__ == "__main__":
    # 示例用法
    print("Render Worker - Standalone Test")
    print("=" * 60)

    # 配置
    scene_folder = "/path/to/scene_0000"  # 需要修改为实际路径
    caozuo_path = "/path/to/caozuo_0000.txt"  # 需要修改为实际路径
    output_folder = "./render_test_output"

    # 1. 创建 Render Worker
    config = RenderConfig(
        final_width=832,
        final_height=480,
        point_size=2,
        device="cuda"
    )

    worker = RenderWorker(scene_folder, config)

    # 2. 加载操作序列
    operations = load_operations_from_file(caozuo_path)
    print(f"\nLoaded {len(operations)} operations")

    # 3. 渲染序列
    results = worker.render_sequence(operations, verbose=True)

    # 4. 保存视频
    save_video_results(results, output_folder, fps=30)

    print("\n✅ Test complete!")
