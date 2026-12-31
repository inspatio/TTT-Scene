from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
import torch
from torch import Tensor


class MovementStrategy(ABC):
    """移动限制策略的抽象基类"""

    @abstractmethod
    def clamp_position(self, current_pos: Tensor, new_pos: Tensor,
                       initial_pos: Tensor, initial_pose: Tensor,
                       device) -> Tuple[Tensor, bool]:
        """
        硬限制：将 new_pos 钳位到可行域内，返回合法位置

        Args:
            current_pos: 当前位置 [3]
            new_pos: 目标位置 [3]
            initial_pos: 初始位置 [3]
            initial_pose: 初始位姿 [4, 4]
            device: torch device

        Returns:
            clamped_pos: 合法位置 [3]
            at_boundary: 是否碰到了边界
        """

    @staticmethod
    def create_from_config(scene_config: dict, initial_pose: np.ndarray,
                           device) -> 'MovementStrategy':
        """
        工厂方法：根据配置创建 GridStrategy 实例

        有 walkable_grid → 直接使用
        否则 → 根据 sector_radius/sector_angle 自动生成扇形 map
        """
        from .grid_strategy import GridStrategy

        walkable_grid = scene_config.get('walkable_grid', None)
        if walkable_grid is not None:
            return GridStrategy(walkable_grid, device)
        else:
            grid_config = GridStrategy.generate_sector_map(
                sector_radius=scene_config.get('sector_radius', 1.0),
                sector_angle=scene_config.get('sector_angle', 180.0),
                initial_pose=initial_pose,
            )
            return GridStrategy(grid_config, device)
