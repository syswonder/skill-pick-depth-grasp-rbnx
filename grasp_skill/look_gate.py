"""几何预筛：发 VLM 之前先算一遍「这个观察位在几何上有没有可能看到工作区」。

为什么有这层
------------
多观察位扫描是「走到位 → 拍一眼 → 问 VLM 物体在不在画面里」。实测 50 次 locate 里
只有 42% 看准，失败的一律是「目标不在腕上相机的画面里」——也就是说，**这一眼注定
什么都看不到**，却已经花了 15–25 s 走位和 6.7–32 s 的 VLM 调用。

这里只做一件很便宜的事：用标定好的正运动学（FK）把 6 个关节角算成相机位姿，再把
工作区（底座前方、支撑面高度上的一块环带）投到像面上，数一数有多少格落在画面里。
一格都落不进去 → 这个视角「必然看不到」，直接跳过，既不走位也不调 VLM。

它**不判断物体在哪**（那正是要找的）。物体在这一轮的假设是「在臂够得着的桌面上」，
所以「能看到桌面的多大一块」就是这眼值不值得看的代理指标；已经看过的格子再去一次
没有新信息，于是第二件事是**去重**：新格子占比太低的视角也跳过。

安全边界
--------
预筛是补救路径，不是关键路径：**任何算不出来的情况一律放行（fail-open）**。
标定缺失、内参估不出来、平面高度未知、数值炸了——都返回 ok=True，让原流程照走。
真判据（检测框、下爪误差、闭合判据）一步都没动。
"""

from __future__ import annotations

import logging
import math

import numpy as np

log = logging.getLogger("depth_grasp")


GATE_DEFAULTS = {
    # 总开关。关掉就完全回到「规划器给几个就看几个」的老行为。
    "enabled": True,
    # 相机彩色流的尺寸与视场（度）。有 calib.camera_matrix 时内参优先，这两项只当兜底。
    # Intel D435i 彩色：HFOV 69°、VFOV 42.5°。
    "image_size": [1280, 720],
    "fov_deg": [69.0, 42.5],
    # 像面内缩这么多像素才算「稳稳看得到」，避开边缘畸变和 VLM 对贴边小目标的漏检。
    "margin_px": 24,
    # 工作区：底座系里，离原点半径 [内, 外] 的环带（米）。外半径给到够得着的极限，
    # 因为「够不着」是该由退避链解决的，不该在这里把能看到的桌面裁掉。
    "radius_m": [0.08, 0.72],
    # 支撑面上下容忍（米）：支撑面是深度估的，有噪声，采样点按 ±这个值贴着平面取。
    "z_tolerance_m": 0.05,
    # 覆盖网格边长（米）。4 cm ≈ 一粒胡萝卜的尺度，够区分「这块桌面看过没有」。
    "grid_m": 0.04,
    # 新格子占该视角可见格子的比例低于这个数 → 认为和已看过的视角重复，跳过。
    "min_new_ratio": 0.15,
    # 少于这么多格可见就直接判「看不到」。1–2 格是投影擦边，没有检测价值。
    "min_cells": 3,
    # 可见格数 —— 把覆盖最大的视角排到前面先看（早停收益最大）。
    "order_by_coverage": True,
    # ---- 抓取带贴边预判 ----
    # 实测失败里绝大多数是「目标框贴到画面边上了」：物体停在画面顶边/被切掉，VLM 给不出完整框。
    # 能不能拍全，在走位之前就能用 FK 算出来：底座前方典型抓取距离那一圈桌面，
    # 投进像面落在中央多大一块区域里。
    "band_radius_m": [0.40, 0.70],     # 典型抓取带（底座系半径，米）
    "band_yaw_deg": [-45.0, 45.0],     # 只算身前这一扇
    "band_center_frac": 0.70,          # 「画面中央」取像面的 70%
    "min_band_center_ratio": 0.35,     # 抓取带落进中央的比例低于这个 → 判「会贴边」，跳过
}

_NUM_KEYS = ("margin_px", "grid_m", "min_new_ratio", "min_cells", "z_tolerance_m",
             "band_center_frac", "min_band_center_ratio")
_PAIR_KEYS = ("image_size", "fov_deg", "radius_m", "band_radius_m", "band_yaw_deg")


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on", "enabled"):
            return True
        if text in ("0", "false", "no", "off", "disabled"):
            return False
    return default


def _as_float(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _as_pair(value, default) -> list:
    # 字符串也"可下标"（"1280x720" → '1','2'），必须显式挡掉，否则会读出 [1.0, 2.0]。
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        return [float(default[0]), float(default[1])]
    try:
        first, second = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return [float(default[0]), float(default[1])]
    if not (math.isfinite(first) and math.isfinite(second)):
        return [float(default[0]), float(default[1])]
    return [first, second]


def merged_config(config=None) -> dict:
    """默认值 + 用户覆盖。坏值告警后回默认，**不抛异常**（预筛不该拦住抓取）。"""
    merged = dict(GATE_DEFAULTS)
    merged["image_size"] = list(GATE_DEFAULTS["image_size"])
    merged["fov_deg"] = list(GATE_DEFAULTS["fov_deg"])
    merged["radius_m"] = list(GATE_DEFAULTS["radius_m"])
    if isinstance(config, dict):
        if "enabled" in config:
            merged["enabled"] = _as_bool(config["enabled"], merged["enabled"])
        for key in _NUM_KEYS:
            if key in config and config[key] is not None:
                merged[key] = _as_float(config[key], merged[key])
        for key in _PAIR_KEYS:
            if key in config and config[key] is not None:
                merged[key] = _as_pair(config[key], merged[key])
        if "order_by_coverage" in config:
            merged["order_by_coverage"] = _as_bool(config["order_by_coverage"],
                                                   merged["order_by_coverage"])
    low, high = merged["radius_m"]
    if not (0.0 < low < high):
        log.warning("look_gate.radius_m=%r 不合理，回默认", merged["radius_m"])
        merged["radius_m"] = list(GATE_DEFAULTS["radius_m"])
    if merged["grid_m"] <= 0:
        merged["grid_m"] = GATE_DEFAULTS["grid_m"]
    if merged["min_cells"] < 1:
        merged["min_cells"] = 1
    merged["min_new_ratio"] = min(max(merged["min_new_ratio"], 0.0), 1.0)

    low, high = merged["band_radius_m"]
    if not (0.0 < low < high):
        log.warning("look_gate.band_radius_m=%r 不合理，回默认", merged["band_radius_m"])
        merged["band_radius_m"] = list(GATE_DEFAULTS["band_radius_m"])
    merged["band_yaw_deg"] = sorted(merged["band_yaw_deg"])
    merged["band_center_frac"] = min(max(merged["band_center_frac"], 0.2), 1.0)
    merged["min_band_center_ratio"] = min(max(merged["min_band_center_ratio"], 0.0), 1.0)
    return merged


def _intrinsics(calib, image_size, fov_deg):
    """(K, W, H)。标定里有 camera_matrix 就用它，否则按视场角估一个针孔模型。"""
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("image_size=%r" % (image_size,))
    matrix = getattr(calib, "camera_matrix", None)
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape[:2] == (3, 3) and np.all(np.isfinite(matrix)):
            return matrix.copy(), width, height
    hfov, vfov = math.radians(float(fov_deg[0])), math.radians(float(fov_deg[1]))
    if not (0.0 < hfov < math.pi and 0.0 < vfov < math.pi):
        raise ValueError("fov_deg=%r" % (fov_deg,))
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    fy = (height / 2.0) / math.tan(vfov / 2.0)
    return np.array([[fx, 0.0, width / 2.0],
                     [0.0, fy, height / 2.0],
                     [0.0, 0.0, 1.0]], dtype=float), width, height


class ViewGate:
    """一个抓取回合内的几何预筛。同一回合里跨锚点累积「看过的桌面格」。"""

    def __init__(self, calib, config=None):
        self.calib = calib
        self.config = merged_config(config)
        self._K = None
        self._size = None
        self._grid = None
        self.seen = set()
        self.skipped = []
        self.kept = 0
        if self.enabled:
            low, high = self.config["radius_m"]
            band_low, band_high = self.config["band_radius_m"]
            log.info("几何预筛开启：工作区 r=%.2f–%.2f m、网格 %.0f cm、"
                     "新格阈值 %.0f%%、抓取带 r=%.2f–%.2f m 需落进画面中央 %.0f%%"
                     "（低于 %.0f%% 判贴边）——看不到/会贴边/重复的观察位直接跳过"
                     "（不走位、不调 VLM）",
                     low, high, self.config["grid_m"] * 100.0,
                     self.config["min_new_ratio"] * 100.0,
                     band_low, band_high,
                     self.config["band_center_frac"] * 100.0,
                     self.config["min_band_center_ratio"] * 100.0)
        else:
            log.info("几何预筛关闭（look_gate.enabled=false）：按规划器的观察位照看")

    # ------------------------------------------------------------------ 基础
    @property
    def enabled(self) -> bool:
        return bool(self.config["enabled"])

    def _matrix(self):
        if self._K is None:
            self._K, w, h = _intrinsics(self.calib, self.config["image_size"],
                                        self.config["fov_deg"])
            self._size = (w, h)
        return self._K, self._size

    def _camera_in_base(self, joints_deg):
        """6 个关节角 → 相机在底座系里的 4×4 位姿。"""
        joints = np.asarray([float(v) for v in joints_deg], dtype=float)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise ValueError("joints_deg=%r" % (joints_deg,))
        flange = np.asarray(self.calib.flange(joints.tolist()), dtype=float)
        hand_eye = np.asarray(getattr(self.calib, "X"), dtype=float)
        pose = flange @ hand_eye
        base_pose = getattr(self.calib, "base_pose", None)
        if base_pose is not None:
            pose = np.asarray(base_pose, dtype=float) @ pose
        return pose

    # ------------------------------------------------------------------ 投影
    def visible(self, joints_deg, surface_z):
        """这个视角在支撑面上能看到哪些格（set of (i, j)）以及可见点数。"""
        K, (width, height) = self._matrix()
        camera = self._camera_in_base(joints_deg)
        low, high = self.config["radius_m"]
        step = self.config["grid_m"]
        radii = np.arange(low, high + 1e-9, step)
        count = max(16, int(2 * math.pi * high / step))
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        rr, tt = np.meshgrid(radii, angles, indexing="ij")
        points = np.column_stack([(rr * np.cos(tt)).ravel(),
                                  (rr * np.sin(tt)).ravel(),
                                  np.full(rr.size, float(surface_z))])
        # 底座系 → 相机系
        inverse = np.linalg.inv(camera)
        homogeneous = np.column_stack([points, np.ones(len(points))])
        cam = (inverse @ homogeneous.T).T[:, :3]
        depth = cam[:, 2]
        forward = np.isfinite(depth) & (depth > 0.05) & (depth < 2.0)
        if not np.any(forward):
            return set(), 0
        cam = cam[forward]
        uv = (K @ cam.T).T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        margin = float(self.config["margin_px"])
        inside = ((u >= margin) & (u <= width - 1 - margin)
                  & (v >= margin) & (v <= height - 1 - margin))
        if not np.any(inside):
            return set(), 0
        base = points[forward][inside]
        cells = set()
        for x, y in base[:, :2]:
            cells.add((int(math.floor(x / step)), int(math.floor(y / step))))
        return cells, int(np.count_nonzero(inside))

    # ------------------------------------------------------------------ 抓取带
    def band(self, joints_deg, surface_z):
        """典型抓取带（底座前方 0.40–0.70 m）投进像面后落在哪。

        Returns:
            {"points": 带内总点数, "inside": 入画点数, "central_ratio": 中央占比,
             "v_range": (v_min, v_max), "u_range": (u_min, u_max)}，都归一化到 0..1。
        """
        K, (width, height) = self._matrix()
        camera = self._camera_in_base(joints_deg)
        low, high = self.config["band_radius_m"]
        yaw_low, yaw_high = self.config["band_yaw_deg"]
        radii = np.arange(low, high + 1e-9, 0.02)
        yaws = np.deg2rad(np.linspace(yaw_low, yaw_high, 19))
        rr, yy = np.meshgrid(radii, yaws, indexing="ij")
        points = np.stack([rr * np.cos(yy), rr * np.sin(yy),
                           np.full(rr.shape, float(surface_z))], axis=-1).reshape(-1, 3)
        inverse = np.linalg.inv(camera)
        cam = (inverse @ np.column_stack([points, np.ones(len(points))]).T).T[:, :3]
        front = cam[:, 2] > 0.05
        stats = {"points": int(len(points)), "inside": 0, "central_ratio": 0.0,
                 "v_range": (float("nan"), float("nan")),
                 "u_range": (float("nan"), float("nan")),
                 # 未裁到画面内的 v/u 范围：`reaim_delta` 要用它算"差多少度才回中间"，
                 # 用裁过的 v_range 会在带子出框时低估偏差。
                 "v_all": (float("nan"), float("nan")),
                 "u_all": (float("nan"), float("nan"))}
        if np.count_nonzero(front) < max(4, int(0.10 * len(points))):
            return stats
        uv = (K @ cam[front].T).T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        stats["v_all"] = (float(np.min(v)) / height, float(np.max(v)) / height)
        stats["u_all"] = (float(np.min(u)) / width, float(np.max(u)) / width)
        inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        stats["inside"] = int(np.count_nonzero(inside))
        if not np.any(inside):
            return stats
        un, vn = u[inside] / width, v[inside] / height
        half = float(self.config["band_center_frac"]) / 2.0
        central = ((un >= 0.5 - half) & (un <= 0.5 + half)
                   & (vn >= 0.5 - half) & (vn <= 0.5 + half))
        stats["central_ratio"] = float(np.count_nonzero(central)) / float(len(points))
        stats["v_range"] = (float(np.min(vn)), float(np.max(vn)))
        stats["u_range"] = (float(np.min(un)), float(np.max(un)))
        return stats

    def reaim_delta(self, joints_deg, surface_z, max_deg: float = 25.0):
        """算"把抓取带挪到画面中央"需要的 ΔJ2（度）；算不出来返回 None。

        用数值雅可比：先算当前 J2 处抓取带中心 v 与 J2+1° 处的 v，得到 dv/dJ2，
        再解 (0.5 - v_center) / slope。v 轴朝下，所以"远处的东西贴上边"时 ΔJ2 为负
        （压低视线），和实测调姿势的方向一致。夹到 ±max_deg。
        """
        try:
            base = self.band(joints_deg, surface_z)
        except Exception:                            # noqa: BLE001 —— 预筛永远不拦流程
            return None
        v_all = base.get("v_all") if isinstance(base, dict) else None
        if not v_all or not np.all(np.isfinite(v_all)):
            return None
        v_lo, v_hi = float(v_all[0]), float(v_all[1])
        probe = [float(v) for v in joints_deg]
        if len(probe) != 6:
            return None
        probe[1] = probe[1] + 1.0
        try:
            neighbor = self.band(probe, surface_z)
        except Exception:                            # noqa: BLE001
            return None
        other = neighbor.get("v_all") if isinstance(neighbor, dict) else None
        if not other or not np.all(np.isfinite(other)):
            return None
        slope = 0.5 * ((float(other[0]) + float(other[1])) - (v_lo + v_hi))   # dv per deg
        if abs(slope) < 1e-4:
            return None
        delta = (0.5 - 0.5 * (v_lo + v_hi)) / slope
        delta = float(max(-max_deg, min(max_deg, delta)))
        return {"delta_j2_deg": round(delta, 2),
                "v_all": [round(v_lo, 3), round(v_hi, 3)],
                "slope_per_deg": round(float(slope), 5)}

    # ------------------------------------------------------------------ 判据
    def screen(self, joints_deg, surface_z, dedupe: bool = True):
        """看一眼这个视角值不值得走。

        Args:
            joints_deg: 这个视角的 6 个关节角。
            surface_z: 支撑面高度（底座系，米）。
            dedupe: 要不要跟已经看过的覆盖去重。人给的锚点是特意挑的角度，
                "看起来重叠"不代表没价值（重叠是桌面面积的口径，跟视线方向无关），
                所以锚点只做"是不是根本看不到"，不去重；自动规划的扫描位才去重。

        Returns:
            {"ok": bool, "reason": str, "cells": set, "points": int, "new_ratio": float,
             "band": dict}
        """
        verdict = {"ok": True, "reason": "", "cells": set(), "points": 0,
                   "new_ratio": 1.0, "band": None}
        if not self.enabled:
            return verdict
        try:
            cells, points = self.visible(joints_deg, surface_z)
        except Exception as error:                      # noqa: BLE001 —— fail-open
            verdict["reason"] = "几何预筛算不出来（%s: %s），照常看" % (
                type(error).__name__, error)
            return verdict
        verdict["cells"], verdict["points"] = cells, points
        if points < int(self.config["min_cells"]) or not cells:
            verdict["ok"] = False
            verdict["reason"] = ("这个视角在几何上看不到工作区（%d 个采样点/0 格），"
                                 "跳过一次走位和一次 VLM" % points)
            return verdict

        # 抓取带贴边：物体根本不会落在画面中央，问 VLM 只会得到「框贴到画面边上」。
        try:
            band = self.band(joints_deg, surface_z)
        except Exception as error:                      # noqa: BLE001 —— fail-open
            log.warning("look_gate 抓取带算不出来（%s: %s），照常看",
                        type(error).__name__, error)
            band = None
        if band is not None:
            verdict["band"] = band
            if band["inside"] > 0 and band["central_ratio"] < float(
                    self.config["min_band_center_ratio"]):
                verdict["ok"] = False
                verdict["reason"] = ("这个位姿把抓取带顶到画面边缘了（中央占比 %.0f%% < "
                                     "%.0f%%，v=%.2f–%.2f）——拍出来多半是「框贴边」，"
                                     "跳过" % (100.0 * band["central_ratio"],
                                              100.0 * float(self.config["min_band_center_ratio"]),
                                              band["v_range"][0], band["v_range"][1]))
                return verdict

        fresh = cells - self.seen
        verdict["new_ratio"] = (len(fresh) / float(len(cells))) if cells else 0.0
        if (dedupe and self.seen
                and verdict["new_ratio"] < float(self.config["min_new_ratio"])):
            verdict["ok"] = False
            verdict["reason"] = ("这个视角跟已经看过的重叠 %.0f%%（新格 %.0f%% < %.0f%%），"
                                 "跳过" % (100.0 * (1.0 - verdict["new_ratio"]),
                                           100.0 * verdict["new_ratio"],
                                           100.0 * float(self.config["min_new_ratio"])))
        return verdict

    def mark(self, joints_deg, surface_z):
        """标记这个视角已经看过（覆盖累积，用于后面的去重）。"""
        if not self.enabled:
            return
        try:
            cells, _points = self.visible(joints_deg, surface_z)
        except Exception:                                # noqa: BLE001
            return
        self.seen |= cells

    def order(self, views, surface_z):
        """按「能看到的工作区格数」从大到小排（早停收益最大），算不出来就保持原序。"""
        if not self.enabled or not self.config["order_by_coverage"] or len(views) < 2:
            return list(views)
        scored = []
        for position, view in enumerate(views):
            try:
                joints = [float(v) for v in (view.get("joints_deg") or [])]
                cells, points = self.visible(joints, surface_z)
                score = len(cells) if cells else points
            except Exception:                            # noqa: BLE001
                score = -1
            scored.append((score, position, view))
        if all(score < 0 for score, _p, _v in scored):
            return list(views)
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [view for _score, _position, view in scored]

    def summary(self) -> dict:
        return {"enabled": self.enabled,
                "seen_cells": len(self.seen),
                "skipped": list(self.skipped)}
