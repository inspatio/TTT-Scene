import math
from typing import Tuple

import numpy as np
import torch
from torch import Tensor

from .base import MovementStrategy


class GridStrategy(MovementStrategy):
    """
    栅格化可行域移动限制策略

    使用 NxN ASCII map 定义可行域，中心 = 初始位置。
    支持墙壁滑动和边缘速度衰减。

    也可通过 generate_sector_map() 从扇形参数自动生成 map，
    使所有场景统一走 grid 逻辑。
    """

    def __init__(self, grid_config: dict, device):
        self.resolution = grid_config.get('resolution', 0.1)

        # 解析 ASCII map
        map_str = grid_config['map']
        rows = [line for line in map_str.strip().split('\n') if line.strip()]
        raw_grid = np.array([[int(ch) for ch in row.strip()] for row in rows],
                            dtype=np.uint8)
        # 外圈加一圈 0，确保 find_contours 能生成闭合轮廓
        # （可走区域触及边缘时，contour 无法闭合会导致判定错误）
        self.grid = np.pad(raw_grid, pad_width=1, mode='constant',
                           constant_values=0)
        self.rows, self.cols = self.grid.shape
        self.center_row = self.rows // 2
        self.center_col = self.cols // 2

        # 预计算距离场（到不可走区域边界的距离，单位：格数）
        from scipy.ndimage import distance_transform_edt
        self.distance_map = distance_transform_edt(self.grid).astype(np.float32)

        # 预计算边界轮廓（用于精确的 point-in-polygon 判定）
        self._build_contour_data()

        print(f"[GridStrategy] Loaded {self.rows}x{self.cols} map, "
              f"resolution={self.resolution}m, "
              f"walkable_cells={int(self.grid.sum())}")

    @staticmethod
    def generate_sector_map(sector_radius: float, sector_angle: float,
                            initial_pose: np.ndarray,
                            resolution: float = 0.1) -> dict:
        """
        根据扇形参数和初始朝向，生成等效的 grid 配置

        Args:
            sector_radius: 扇形半径（米）
            sector_angle: 扇形单侧角度（度），总角度 = 2 * sector_angle
            initial_pose: 初始位姿 4x4 矩阵（numpy）
            resolution: 栅格分辨率（米/格）

        Returns:
            grid_config dict，可直接传给 GridStrategy.__init__
        """
        # 计算初始朝向角
        initial_forward = initial_pose[:3, 2]
        initial_angle = math.atan2(float(initial_forward[0]),
                                   float(-initial_forward[2]))
        max_angle_rad = math.radians(sector_angle)

        # 自适应分辨率：保证至少 MIN_HALF 格半径，避免小 radius 时锯齿
        MIN_HALF = 30
        resolution = min(resolution, sector_radius / MIN_HALF)

        # map 尺寸：覆盖 sector_radius，加 2 格余量
        half_size = int(math.ceil(sector_radius / resolution)) + 2
        size = 2 * half_size + 1
        center = half_size

        grid = np.zeros((size, size), dtype=np.uint8)

        for row in range(size):
            for col in range(size):
                # 栅格 → 世界偏移
                dx = (col - center) * resolution
                dz = -(row - center) * resolution
                dist = math.sqrt(dx * dx + dz * dz)

                if dist > sector_radius:
                    continue
                if dist < 1e-6:
                    # 中心点始终可走
                    grid[row, col] = 1
                    continue

                angle_to_point = math.atan2(dx, -dz)
                relative_angle = angle_to_point - initial_angle
                # 归一化到 [-π, π]
                while relative_angle > math.pi:
                    relative_angle -= 2 * math.pi
                while relative_angle < -math.pi:
                    relative_angle += 2 * math.pi

                if abs(relative_angle) <= max_angle_rad:
                    grid[row, col] = 1

        # 清除毛刺：四邻域中 ≥3 个不可走的可走格子视为锯齿噪点
        changed = True
        while changed:
            changed = False
            for r in range(size):
                for c in range(size):
                    if grid[r, c] != 1:
                        continue
                    neighbors_0 = 0
                    if r == 0      or grid[r-1, c] == 0: neighbors_0 += 1
                    if r == size-1 or grid[r+1, c] == 0: neighbors_0 += 1
                    if c == 0      or grid[r, c-1] == 0: neighbors_0 += 1
                    if c == size-1 or grid[r, c+1] == 0: neighbors_0 += 1
                    if neighbors_0 >= 3:
                        grid[r, c] = 0
                        changed = True

        # 转成 ASCII map 字符串
        map_lines = []
        for row in range(size):
            map_lines.append(''.join(str(int(c)) for c in grid[row]))
        map_str = '\n'.join(map_lines)

        return {
            'resolution': resolution,
            'map': map_str,
        }

    def __repr__(self):
        return (f"GridStrategy({self.rows}x{self.cols}, "
                f"resolution={self.resolution})")

    def _world_to_grid(self, dx: float, dz: float) -> tuple:
        """世界坐标偏移 → 栅格坐标 (row, col)"""
        col = self.center_col + dx / self.resolution
        row = self.center_row - dz / self.resolution
        return row, col

    def _is_walkable(self, row: int, col: int) -> bool:
        """检查栅格坐标是否可走"""
        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return False
        return self.grid[row, col] == 1

    def _build_contour_data(self):
        """
        提取边界轮廓，预计算切线/法线，构建 KDTree 和 Path（point-in-polygon）。

        用 skimage.measure.find_contours 提取亚像素精度轮廓点，
        转换到世界坐标后计算切线（中心差分）和法线（指向可行域内部）。
        构建 matplotlib.path.Path 用于精确的 point-in-polygon 判定。
        """
        from skimage.measure import find_contours
        from scipy.spatial import KDTree
        from matplotlib.path import Path

        contours = find_contours(self.grid.astype(np.float64), 0.5)

        all_points = []   # 世界坐标 (x, z)
        all_tangents = []  # 单位切线
        all_normals = []   # 单位法线（指向可行域内部）

        self.contour_polygons = []     # 每条轮廓的世界坐标点列表
        self.contour_arc_lengths = []  # 每条轮廓的累积弧长数组
        self.contour_paths = []        # matplotlib Path 对象列表
        self.contour_is_outer = []     # 每条轮廓是否为外轮廓（内部面积 > 0）
        segment_offsets = []           # (contour_idx, 起始扁平索引)

        flat_offset = 0

        for contour in contours:
            n = len(contour)
            if n < 3:
                continue

            ci = len(self.contour_polygons)  # 当前轮廓编号

            # contour: (row, col) 亚像素坐标 → 世界坐标 (x, z)
            world_pts = np.empty((n, 2), dtype=np.float64)
            for i in range(n):
                r, c = contour[i]
                world_pts[i, 0] = (c - self.center_col) * self.resolution  # x
                world_pts[i, 1] = -(r - self.center_row) * self.resolution  # z

            # 构建 Path 对象用于 point-in-polygon
            path = Path(world_pts, closed=True)
            self.contour_paths.append(path)

            # 判断是外轮廓还是内轮廓（洞）：
            # 在多边形内采样几个 grid 可走点，如果大多数可走则是外轮廓
            # 用多边形质心附近的点来测试
            centroid_x = float(world_pts[:, 0].mean())
            centroid_z = float(world_pts[:, 1].mean())
            cr, cc = self._world_to_grid(centroid_x, centroid_z)
            centroid_walkable = self._is_walkable(int(round(cr)), int(round(cc)))
            is_outer = centroid_walkable
            self.contour_is_outer.append(is_outer)

            # 累积弧长
            diffs = np.diff(world_pts, axis=0)
            seg_lens = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
            closing_diff = world_pts[0] - world_pts[-1]
            closing_len = math.sqrt(closing_diff[0] ** 2 + closing_diff[1] ** 2)
            arc_lengths = np.zeros(n, dtype=np.float64)
            for i in range(1, n):
                arc_lengths[i] = arc_lengths[i - 1] + seg_lens[i - 1]
            total_length = arc_lengths[-1] + closing_len

            self.contour_polygons.append(world_pts)
            self.contour_arc_lengths.append((arc_lengths, total_length))

            # 中心差分计算切线（闭合轮廓用循环差分）
            tangents = np.empty((n, 2), dtype=np.float64)
            for i in range(n):
                prev = (i - 1) % n
                nxt = (i + 1) % n
                tangents[i] = world_pts[nxt] - world_pts[prev]

            # 归一化切线
            lengths = np.sqrt(tangents[:, 0] ** 2 + tangents[:, 1] ** 2)
            lengths = np.maximum(lengths, 1e-12)
            tangents[:, 0] /= lengths
            tangents[:, 1] /= lengths

            # 法线 = 切线旋转 90° CCW: (tx, tz) → (-tz, tx)
            normals = np.empty((n, 2), dtype=np.float64)
            normals[:, 0] = -tangents[:, 1]
            normals[:, 1] = tangents[:, 0]

            # 如果多数采样点的法线指向外部，翻转法线和切线
            if not is_outer:
                normals = -normals
                tangents = -tangents

            segment_offsets.append((ci, flat_offset))
            flat_offset += n

            all_points.append(world_pts)
            all_tangents.append(tangents)
            all_normals.append(normals)

        if all_points:
            self.contour_points = np.concatenate(all_points, axis=0)
            self.contour_tangents = np.concatenate(all_tangents, axis=0)
            self.contour_normals = np.concatenate(all_normals, axis=0)
            self.contour_tree = KDTree(self.contour_points)

            # 构建扁平索引 → (contour_idx, local_idx) 的映射
            total_pts = self.contour_points.shape[0]
            self._flat_to_contour_ci = np.empty(total_pts, dtype=np.int32)
            self._flat_to_contour_li = np.empty(total_pts, dtype=np.int32)
            for ci, offset in segment_offsets:
                n_pts = len(self.contour_polygons[ci])
                for j in range(n_pts):
                    self._flat_to_contour_ci[offset + j] = ci
                    self._flat_to_contour_li[offset + j] = j
        else:
            # 无轮廓（全满或全空地图）
            self.contour_points = np.empty((0, 2), dtype=np.float64)
            self.contour_tangents = np.empty((0, 2), dtype=np.float64)
            self.contour_normals = np.empty((0, 2), dtype=np.float64)
            self.contour_tree = None
            self._flat_to_contour_ci = np.empty(0, dtype=np.int32)
            self._flat_to_contour_li = np.empty(0, dtype=np.int32)

    def _is_inside_boundary(self, wx: float, wz: float) -> bool:
        """
        用轮廓多边形 point-in-polygon 判断点是否在可行域内。
        对任意形状（凸/凹/有洞）精确正确。

        逻辑：在所有外轮廓内部，且不在任何内轮廓（洞）内部。
        无轮廓数据时回退到离散格子判定。

        Args:
            wx, wz: 世界坐标偏移（相对于初始位置）
        """
        if not hasattr(self, 'contour_paths') or len(self.contour_paths) == 0:
            row, col = self._world_to_grid(wx, wz)
            return self._is_walkable(int(round(row)), int(round(col)))

        pt = (wx, wz)
        inside = False
        for i, path in enumerate(self.contour_paths):
            if self.contour_is_outer[i]:
                # 外轮廓：必须在其内部
                if path.contains_point(pt):
                    inside = True
            else:
                # 内轮廓（洞）：在洞内则不可走
                if path.contains_point(pt):
                    return False
        return inside

    def _nearest_contour(self, wx: float, wz: float):
        """
        查找世界坐标 (wx, wz) 最近的轮廓点，返回 (tangent_x, tangent_z, normal_x, normal_z) 或 None。
        """
        if self.contour_tree is None:
            return None
        _, idx = self.contour_tree.query([wx, wz])
        tx = float(self.contour_tangents[idx, 0])
        tz = float(self.contour_tangents[idx, 1])
        nx = float(self.contour_normals[idx, 0])
        nz = float(self.contour_normals[idx, 1])
        return tx, tz, nx, nz

    def _flat_idx_to_contour(self, flat_idx: int) -> tuple:
        """扁平 KDTree 索引 → (contour_idx, local_idx)"""
        ci = int(self._flat_to_contour_ci[flat_idx])
        li = int(self._flat_to_contour_li[flat_idx])
        return ci, li

    def _project_onto_contour_segment(self, wx: float, wz: float,
                                       ci: int, li: int) -> float:
        """
        将点 (wx, wz) 投影到轮廓 ci 上索引 li 附近的线段，返回弧长 s。

        检查 li 所在的两条相邻线段（li-1→li 和 li→li+1），
        取投影距离更近的一条，钳位到段内后换算为弧长。
        """
        pts = self.contour_polygons[ci]
        arc, total = self.contour_arc_lengths[ci]
        n = len(pts)

        best_s = arc[li]
        best_dist2 = float('inf')

        # 检查 li 涉及的两段：(li-1, li) 和 (li, li+1)
        for seg_start in (li - 1, li):
            si = seg_start % n
            sj = (si + 1) % n
            ax, az = pts[si]
            bx, bz = pts[sj]
            ex, ez = bx - ax, bz - az
            seg_len2 = ex * ex + ez * ez
            if seg_len2 < 1e-24:
                continue
            t = ((wx - ax) * ex + (wz - az) * ez) / seg_len2
            t = max(0.0, min(1.0, t))
            px = ax + t * ex
            pz = az + t * ez
            d2 = (wx - px) ** 2 + (wz - pz) ** 2
            if d2 < best_dist2:
                best_dist2 = d2
                seg_len = math.sqrt(seg_len2)
                s_at_si = arc[si]
                best_s = s_at_si + t * seg_len
                # 处理闭合段跨越 total_length 的情况
                if best_s < 0:
                    best_s += total
                elif best_s > total:
                    best_s -= total

        return best_s

    def _interpolate_contour_at_s(self, ci: int, s: float):
        """
        在弧长 s 处插值轮廓 ci 的位置和切线/法线。

        Returns:
            (px, pz, tx, tz, nx, nz):
                位置、单位切线、单位内法线
        """
        pts = self.contour_polygons[ci]
        arc, total = self.contour_arc_lengths[ci]
        n = len(pts)

        # 将 s 归一化到 [0, total)
        s = s % total
        if s < 0:
            s += total

        # 找到 s 落在哪一段 [arc[i], arc[i+1])
        # 最后一段是 arc[n-1] → total（闭合段）
        # 用 searchsorted 找到 arc[i] <= s 的最后一个 i
        idx = int(np.searchsorted(arc, s, side='right')) - 1
        idx = max(0, min(idx, n - 1))

        si = idx
        sj = (idx + 1) % n
        s_start = arc[si]
        # 该段长度
        if sj == 0:
            seg_len = total - s_start
        else:
            seg_len = arc[sj] - s_start

        if seg_len < 1e-12:
            # 零长度段，直接返回该点
            px, pz = pts[si]
            tx = float(self.contour_tangents[self._flat_contour_offset(ci) + si, 0])
            tz = float(self.contour_tangents[self._flat_contour_offset(ci) + si, 1])
        else:
            t = (s - s_start) / seg_len
            t = max(0.0, min(1.0, t))
            ax, az = pts[si]
            bx, bz = pts[sj]
            px = ax + t * (bx - ax)
            pz = az + t * (bz - az)
            # 切线 = 归一化的段方向
            tx = bx - ax
            tz = bz - az
            inv_len = 1.0 / max(math.sqrt(tx * tx + tz * tz), 1e-12)
            tx *= inv_len
            tz *= inv_len

        # 内法线 = 切线旋转 90° CCW: (tx, tz) → (-tz, tx)
        # 方向已在 _build_contour_data 中确定（切线方向一致），
        # 这里沿用相同旋转规则
        nx = -tz
        nz = tx

        # 验证法线指向内部（用 grid 双线性插值）
        probe = self.resolution * 0.5
        if not self._is_inside_boundary(px + nx * probe, pz + nz * probe):
            nx, nz = -nx, -nz

        return px, pz, tx, tz, nx, nz

    def _flat_contour_offset(self, ci: int) -> int:
        """返回轮廓 ci 在扁平数组中的起始偏移"""
        offset = 0
        for i in range(ci):
            offset += len(self.contour_polygons[i])
        return offset

    def _find_boundary_crossing(self, start_wx: float, start_wz: float,
                                end_wx: float, end_wz: float) -> tuple:
        """
        二分搜索找到 start→end 线段上最远的可行域内点。

        Args:
            start_wx, start_wz: 起点（假设在可行域内）
            end_wx, end_wz: 终点（假设在可行域外）

        Returns:
            (frac, wx, wz): 最远可走分数和对应的世界坐标偏移
        """
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) * 0.5
            mx = start_wx + mid * (end_wx - start_wx)
            mz = start_wz + mid * (end_wz - start_wz)
            if self._is_inside_boundary(mx, mz):
                lo = mid
            else:
                hi = mid
        # 用 lo（最远可走分数）
        bx = start_wx + lo * (end_wx - start_wx)
        bz = start_wz + lo * (end_wz - start_wz)
        return lo, bx, bz

    def _edge_walk(self, boundary_pos_wx: float, boundary_pos_wz: float,
                   new_wx: float, new_wz: float,
                   current_pos: Tensor, initial_pos: Tensor,
                   device) -> Tensor | None:
        """
        弧长跟随：从边界点沿轮廓弧长滑动到目标方向。

        1. KDTree 查 new_pos 和 boundary_pos 最近轮廓点
        2. 投影到轮廓得到弧长 s_cur 和 s_new
        3. 计算弧长位移 ds，处理环绕（限制不超过半周）
        4. 验证方向一致性（切线与期望方向点积 > 0）
        5. 插值得到轮廓上的位置，沿法线向内微推

        Args:
            boundary_pos_wx, boundary_pos_wz: 边界点（世界坐标偏移）
            new_wx, new_wz: 目标点（世界坐标偏移）
            current_pos: 当前绝对位置 tensor
            initial_pos: 初始绝对位置 tensor

        Returns:
            轮廓上的可走位置，或 None（失败）
        """
        if self.contour_tree is None:
            return None

        # 期望移动方向（从 boundary 到 new）
        desired_x = new_wx - boundary_pos_wx
        desired_z = new_wz - boundary_pos_wz
        desired_len2 = desired_x * desired_x + desired_z * desired_z
        if desired_len2 < 1e-16:
            return None

        # KDTree 查最近轮廓点
        _, idx_new = self.contour_tree.query([new_wx, new_wz])
        ci_new, li_new = self._flat_idx_to_contour(idx_new)

        _, idx_cur = self.contour_tree.query([boundary_pos_wx, boundary_pos_wz])
        ci_cur, li_cur = self._flat_idx_to_contour(idx_cur)

        # 如果投影到不同轮廓，放弃
        if ci_cur != ci_new:
            return None

        ci = ci_cur
        _, total = self.contour_arc_lengths[ci]

        # 投影得到弧长
        s_cur = self._project_onto_contour_segment(boundary_pos_wx, boundary_pos_wz,
                                                    ci, li_cur)
        s_new = self._project_onto_contour_segment(new_wx, new_wz, ci, li_new)

        # 计算弧长位移，处理环绕
        ds = s_new - s_cur
        half = total * 0.5
        if ds > half:
            ds -= total
        elif ds < -half:
            ds += total

        # 方向一致性检查：在 s_cur 处的切线与期望方向点积
        _, _, tx, tz, _, _ = self._interpolate_contour_at_s(ci, s_cur)
        dot_tangent = tx * desired_x + tz * desired_z
        if dot_tangent < 0:
            ds = -ds  # 翻转弧长方向使其与期望一致

        init_x = initial_pos[0].item()
        init_z = initial_pos[2].item()

        # 尝试不同步长比例
        for scale in (1.0, 0.75, 0.5, 0.25):
            s_target = s_cur + ds * scale
            px, pz, _, _, nx, nz = self._interpolate_contour_at_s(ci, s_target)

            # 沿法线向内微推确保在可行域内
            for nudge_factor in (0.15, 0.3, 0.5):
                nudge = self.resolution * nudge_factor
                cand_wx = px + nx * nudge
                cand_wz = pz + nz * nudge
                if self._is_inside_boundary(cand_wx, cand_wz):
                    # 验证位移方向与期望大致一致
                    cur_wx = (current_pos[0].item() - init_x)
                    cur_wz = (current_pos[2].item() - init_z)
                    move_x = cand_wx - cur_wx
                    move_z = cand_wz - cur_wz
                    orig_desired_x = new_wx - cur_wx
                    orig_desired_z = new_wz - cur_wz
                    dot_desired = move_x * orig_desired_x + move_z * orig_desired_z
                    if dot_desired >= 0:
                        result = current_pos.clone()
                        result[0] = init_x + cand_wx
                        result[2] = init_z + cand_wz
                        return result

        return None

    def _pull_back_to_walkable(self, current_pos: Tensor,
                                initial_pos: Tensor) -> Tensor:
        """
        当 current_pos 已漂移到不可走区域时，沿朝向初始点方向回拉到最近的可走格子。

        使用二分搜索找到当前位置与初始位置连线上，离当前位置最近的可走点。
        """
        cur_dx = (current_pos[0] - initial_pos[0]).item()
        cur_dz = (current_pos[2] - initial_pos[2]).item()

        # 二分搜索：t=0 是当前位置（不可走），t=1 是初始位置（一定可走）
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) / 2
            mx = cur_dx * (1 - mid)
            mz = cur_dz * (1 - mid)
            if self._is_inside_boundary(mx, mz):
                hi = mid  # 可走，往外探
            else:
                lo = mid  # 不可走，往内收

        # 用 hi（最近的可走 t 值）
        safe_dx = cur_dx * (1 - hi)
        safe_dz = cur_dz * (1 - hi)
        result = current_pos.clone()
        result[0] = initial_pos[0] + safe_dx
        result[2] = initial_pos[2] + safe_dz
        return result

    def clamp_position(self, current_pos: Tensor, new_pos: Tensor,
                       initial_pos: Tensor, initial_pose: Tensor,
                       device) -> Tuple[Tensor, bool]:
        """
        钳位逻辑：
        0. 漂移修正：如果当前位置已不在可行域，回拉
        1. new_pos 在轮廓内 → 直接放行
        2. new_pos 在轮廓外 → 找到边界交点，停在边界上

        Returns:
            (clamped_pos, at_boundary): 合法位置和是否碰到边界
        """
        # 步骤 0：漂移修正
        cur_dx = (current_pos[0] - initial_pos[0]).item()
        cur_dz = (current_pos[2] - initial_pos[2]).item()
        if not self._is_inside_boundary(cur_dx, cur_dz):
            current_pos = self._pull_back_to_walkable(current_pos, initial_pos)
            cur_dx = (current_pos[0] - initial_pos[0]).item()
            cur_dz = (current_pos[2] - initial_pos[2]).item()

        new_dx = (new_pos[0] - initial_pos[0]).item()
        new_dz = (new_pos[2] - initial_pos[2]).item()

        # 在轮廓内 → 直接放行
        if self._is_inside_boundary(new_dx, new_dz):
            return new_pos, False

        # 在轮廓外 → 找到边界交点
        _, bnd_wx, bnd_wz = self._find_boundary_crossing(
            cur_dx, cur_dz, new_dx, new_dz)

        # 尝试沿边界滑动
        slide_result = self._edge_walk(
            bnd_wx, bnd_wz, new_dx, new_dz,
            current_pos, initial_pos, device)
        if slide_result is not None:
            return slide_result, True

        # 滑动失败，停在边界交点上（fallback）
        fallback = current_pos.clone()
        fallback[0] = initial_pos[0] + bnd_wx
        fallback[2] = initial_pos[2] + bnd_wz
        return fallback, True
