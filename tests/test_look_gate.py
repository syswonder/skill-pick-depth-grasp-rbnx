"""几何预筛（grasp_skill.look_gate）的单元 + 接线测试。

预筛是纯几何：给定相机位姿和内参，数支撑面工作区有多少个格子投进画面。
这里用一棵"假臂"（flange 恒等、手眼变换直接就是相机位姿）把这条路径钉住：
看得到 / 看不到 / 跟已看过的重复 / 算不出来要 fail-open。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
GRASP_DIR = PKG_DIR / "grasp_skill"
TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(GRASP_DIR), str(PKG_DIR), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import look_gate                                               # noqa: E402
import pipeline as pipeline_mod                                # noqa: E402


def _down_z(rotation=None, height=0.4, translation=(0.0, 0.0)):
    """相机在 (tx, ty, height) 上、光轴朝下（-z）的位姿。"""
    pose = np.eye(4)
    pose[0, 3], pose[1, 3], pose[2, 3] = translation[0], translation[1], height
    pose[2, 2] = -1.0                      # 光轴从 +z 翻到 -z（仍右手系：再翻一个轴）
    pose[1, 1] = -1.0
    if rotation is not None:
        pose[:3, :3] = rotation @ pose[:3, :3]
    return pose


class FakeCalib:
    """只有预筛用得上的几样：flange(joints)、X、camera_matrix、base_pose。"""

    def __init__(self, camera_pose=None, camera_matrix=None, base_pose=None):
        self.camera_pose = np.eye(4) if camera_pose is None else np.asarray(camera_pose, float)
        self.X = self.camera_pose           # flange 恒等 → 相机位姿就是 X
        self.camera_matrix = camera_matrix
        self.base_pose = base_pose

    def flange(self, joints_deg):
        return np.eye(4)


class BrokenCalib:
    """连 flange 都没有：预筛必须放行，不能因为标定不认识就把抓取拦下。"""

    X = np.eye(4)


# --------------------------------------------------------------------------- 配置

def test_merged_config_defaults_are_sane():
    config = look_gate.merged_config()
    assert config["enabled"] is True
    assert config["radius_m"][0] < config["radius_m"][1]
    assert config["grid_m"] > 0 and config["min_cells"] >= 1
    assert 0.0 <= config["min_new_ratio"] <= 1.0


def test_merged_config_bad_values_fall_back_instead_of_raising():
    config = look_gate.merged_config({
        "enabled": "off",
        "radius_m": [0.7, 0.1],             # 反了 → 回默认
        "grid_m": 0.0,                      # 0 会除零 → 回默认
        "min_cells": 0,                     # 至少 1
        "image_size": "1280x720",           # 不是两个数 → 回默认
        "fov_deg": [None, None],
        "min_new_ratio": 5.0,               # 夹到 1.0
    })
    assert config["enabled"] is False
    assert config["radius_m"] == list(look_gate.GATE_DEFAULTS["radius_m"])
    assert config["grid_m"] == look_gate.GATE_DEFAULTS["grid_m"]
    assert config["min_cells"] == 1
    assert config["image_size"] == list(look_gate.GATE_DEFAULTS["image_size"])
    assert config["min_new_ratio"] == 1.0


def test_intrinsics_falls_back_to_fov_when_camera_matrix_missing():
    calib = FakeCalib()
    gate = look_gate.ViewGate(calib, {"image_size": [1280, 720], "fov_deg": [69.0, 42.5]})
    K, (width, height) = gate._matrix()
    assert (width, height) == (1280, 720)
    assert K[0, 0] > 0 and K[1, 1] > 0
    # 主点应在像面中心
    assert K[0, 2] == pytest.approx(width / 2.0)
    assert K[1, 2] == pytest.approx(height / 2.0)


# --------------------------------------------------------------------------- 几何

def test_camera_looking_down_sees_workspace_cells():
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})
    cells, points = gate.visible([0.0] * 6, surface_z=0.0)
    assert points > 0 and cells
    step = gate.config["grid_m"]
    for i, j in cells:
        x, y = (i + 0.5) * step, (j + 0.5) * step
        assert gate.config["radius_m"][0] - step <= np.hypot(x, y) <= gate.config["radius_m"][1] + step


def test_camera_looking_away_is_skipped_before_any_vlm_call():
    pose = np.eye(4)
    pose[2, 3] = 0.4                        # 光轴朝上：桌面在背后
    gate = look_gate.ViewGate(FakeCalib(camera_pose=pose), {"enabled": True})
    verdict = gate.screen([0.0] * 6, surface_z=0.0)
    assert verdict["ok"] is False
    assert "看不到工作区" in verdict["reason"]


def test_repeat_view_is_skipped_only_when_dedupe_is_on():
    calib = FakeCalib(camera_pose=_down_z(height=0.4))
    gate = look_gate.ViewGate(calib, {"enabled": True})
    first = gate.screen([0.0] * 6, 0.0)
    assert first["ok"] is True
    gate.mark([0.0] * 6, 0.0)
    again = gate.screen([0.0] * 6, 0.0)
    assert again["ok"] is False and "重叠" in again["reason"]
    # 人给的锚点只判"看不到"，不去重
    assert gate.screen([0.0] * 6, 0.0, dedupe=False)["ok"] is True


def test_screen_fails_open_when_calibration_cannot_solve_fk():
    gate = look_gate.ViewGate(BrokenCalib(), {"enabled": True})
    verdict = gate.screen([0.0] * 6, 0.0)
    assert verdict["ok"] is True
    assert "算不出来" in verdict["reason"]


def test_disabled_gate_always_allows():
    gate = look_gate.ViewGate(BrokenCalib(), {"enabled": False})
    assert gate.screen([0.0] * 6, 0.0)["ok"] is True
    assert gate.order([{"joints_deg": [0.0] * 6}], 0.0) == [{"joints_deg": [0.0] * 6}]


def test_order_puts_more_coverage_first():
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})
    high = {"joints_deg": [0.0] * 6}
    # 相机挪到边上：能看到的桌面格明显少
    gate.calib = FakeCalib(camera_pose=_down_z(height=0.9, translation=(0.0, 0.0)))
    views = [{"joints_deg": [0.0] * 6, "name": "a"}, {"joints_deg": [0.0] * 6, "name": "b"}]
    assert len(gate.order(views, 0.0)) == 2            # 同分时保持原序
    assert gate.order(views, 0.0)[0]["name"] == "a"
    gate.calib = FakeCalib(camera_pose=_down_z(height=0.4))
    assert gate.order([high], 0.0) == [high]


# --------------------------------------------------------------------------- 接线

def _gate_enabled_pipeline(rig):
    """把测试台那条流水线换成"预筛开着"的（其余参数照旧）。"""
    return pipeline_mod.Pipeline(
        client=rig.client, calib=rig.calib, servo=rig.pipeline.servo,
        scene=rig.scene, out_dir=None, vision=None,
        observe_scan_config={}, look_gate_config={"enabled": True})


def test_pipeline_skips_gated_views_without_servoing(monkeypatch):
    from test_observe_scan_acceptance import (LookScript, failure_look, make_rig,
                                              new_result)

    rig = make_rig()
    pipe = _gate_enabled_pipeline(rig)
    look_script = LookScript(rig, [failure_look()] * 8)
    monkeypatch.setattr(pipe, "_look", look_script)

    def always_skip(joints_deg, surface_z, dedupe=True):
        return {"ok": False, "reason": "stub：这个视角看不到工作区", "cells": set(),
                "points": 0, "new_ratio": 0.0}

    monkeypatch.setattr(pipe, "_gate_screen", always_skip)
    look, stage = pipe._observe(new_result())

    assert look["ok"] is False
    assert stage["look_gate"]["enabled"] is True
    # 只有拍第一眼（标称位）走了，规划出来的扫描位全被预筛拦下：没有第二眼
    assert look_script.labels == ["2-look-photo"]
    # 全被预筛拦下 = 一步都没多走（也不存在"回标称位"，因为压根没离开）
    assert rig.moves == [rig.calib.observe_joints]
    assert stage["returned_to_nominal"] is False
    assert stage["attempts"] and all(a.get("skipped") for a in stage["attempts"])
    assert any("几何预筛" in note for note in stage["notes"])


# --------------------------------------------------------------------------- 抓取带贴边

def test_band_config_defaults_and_clamping():
    config = look_gate.merged_config()
    assert config["band_radius_m"][0] < config["band_radius_m"][1]
    assert 0.0 < config["band_center_frac"] <= 1.0
    bad = look_gate.merged_config({"band_radius_m": [0.9, 0.1],
                                   "band_center_frac": 5,
                                   "min_band_center_ratio": -2})
    assert bad["band_radius_m"] == list(look_gate.GATE_DEFAULTS["band_radius_m"])
    assert bad["band_center_frac"] <= 1.0
    assert bad["min_band_center_ratio"] >= 0.0


def test_screen_skips_pose_whose_band_sits_at_the_edge(monkeypatch):
    """抓取带被顶到画面边缘 → 走位和 VLM 都省掉（以前这种必然得到「框贴边」）。"""
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})
    monkeypatch.setattr(gate, "band", lambda joints, surface_z: {
        "points": 100, "inside": 90, "central_ratio": 0.05,
        "v_range": (0.0, 0.42), "u_range": (0.1, 0.9)})
    verdict = gate.screen([0.0] * 6, surface_z=0.0, dedupe=False)
    assert verdict["ok"] is False
    assert "抓取带顶到画面边缘" in verdict["reason"]
    assert verdict["band"]["central_ratio"] == 0.05


def test_screen_keeps_pose_with_centred_band(monkeypatch):
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})
    monkeypatch.setattr(gate, "band", lambda joints, surface_z: {
        "points": 100, "inside": 95, "central_ratio": 0.8,
        "v_range": (0.2, 0.8), "u_range": (0.2, 0.8)})
    assert gate.screen([0.0] * 6, surface_z=0.0, dedupe=False)["ok"] is True


def test_band_returns_geometry_for_a_realistic_pose():
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.5)),
                              {"enabled": True, "band_radius_m": [0.10, 0.30],
                               "band_yaw_deg": [-45, 45]})
    stats = gate.band([0.0] * 6, surface_z=0.0)
    assert stats["points"] > 0
    assert 0.0 <= stats["central_ratio"] <= 1.0


# --------------------------------------------------------------- 改取景角度

def test_reaim_delta_points_toward_the_centre(monkeypatch):
    """抓取带偏在上半（v 小）→ ΔJ2 为正（把带子往画面下方挪）。"""
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})

    def fake_band(joints, surface_z):
        v_lo = 0.0 if abs(joints[1]) < 1e-9 else 0.10
        return {"points": 100, "inside": 60, "central_ratio": 0.2,
                "v_range": (v_lo, 0.42), "u_range": (0.1, 0.9),
                "v_all": (v_lo, 0.42), "u_all": (0.1, 0.9)}

    monkeypatch.setattr(gate, "band", fake_band)
    out = gate.reaim_delta([0.0] * 6, surface_z=0.0)
    assert out is not None
    assert out["delta_j2_deg"] > 0                      # 往下挪
    assert out["slope_per_deg"] > 0


def test_reaim_delta_returns_none_when_band_is_not_measurable(monkeypatch):
    gate = look_gate.ViewGate(FakeCalib(camera_pose=_down_z(height=0.4)), {"enabled": True})
    monkeypatch.setattr(gate, "band", lambda joints, surface_z: {
        "points": 0, "inside": 0, "central_ratio": 0.0,
        "v_range": (float("nan"), float("nan")),
        "u_range": (float("nan"), float("nan")),
        "v_all": (float("nan"), float("nan")),
        "u_all": (float("nan"), float("nan"))})
    assert gate.reaim_delta([0.0] * 6, surface_z=0.0) is None
