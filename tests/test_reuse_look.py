# Description: pipeline「复用 observe 的测量」的决策表测试——不连 ROS / 相机 / 视觉服务。
#
# pilot 有时会先单独调 `observe`、再调 `pick`，于是"走到观察位 + 拍一张 + 问 VLM"
# 走两遍。`_take_cached_look()` 负责把上一份测量交给 pick，但**只在**下面三条同时成立时：
#   1) 同一个目标（`scene["target"]["name"]` 去前缀后相同）；
#   2) 没过期（默认 45 s）；
#   3) 臂没挪窝（关节角与那一帧比最大差 ≤ 4°）——测量是按那一帧相机位姿换算到基座系的。
# 任何一条不满足都必须**重新找物体**，否则会拿着旧测量去抓别的东西（真机上表现为莫名抓空）。
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PKG_DIR = Path(__file__).resolve().parents[1]
GRASP_DIR = PKG_DIR / "grasp_skill"
TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(GRASP_DIR), str(PKG_DIR), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import fakes                                                   # noqa: E402
import pipeline                                                # noqa: E402


class FakeClient:
    def __init__(self, joints_deg=None, gripper_m=0.102):
        self.joints_deg = [float(v) for v in (joints_deg or [0.0] * 6)]
        self.gripper_m = float(gripper_m)
        self.moves = []
        self.gripper_commands = []

    def state(self):
        return {"joints_deg": list(self.joints_deg), "gripper_m": self.gripper_m,
                "camera_pose": np.eye(4), "flange": np.eye(4),
                "tip": np.zeros(3), "end_pose_world": np.eye(4)}

    def gripper(self, opening_m, **kwargs):
        del kwargs
        self.gripper_m = float(opening_m)
        self.gripper_commands.append(self.gripper_m)
        return self.gripper_m


class ExplodingVision:
    """复用命中时**一次**视觉调用都不该发生。"""

    def __init__(self):
        self.calls = 0

    def locate(self, target=""):
        self.calls += 1
        raise AssertionError("复用命中后不该再调视觉（%r）" % (target,))

    def capture(self, label=""):
        self.calls += 1
        raise AssertionError("复用命中后不该再钉帧（%r）" % (label,))


def make_pipe(reuse_config=None, target_name="object_cube"):
    calib = fakes.FakeCalibration()
    calib.dist_coeffs = np.zeros(5)
    client = FakeClient(joints_deg=calib.observe_joints)
    served = []
    pipe = pipeline.Pipeline(
        client=client, calib=calib,
        servo=lambda joints: (served.append(list(joints)), list(joints))[1],
        scene={"target": {"index": 0, "name": target_name,
                          "half_size": [0.02, 0.02, 0.015]},
               "ramp": {"plane": {"point": [0.0, 0.0, -0.05],
                                  "normal": [0.0, 0.0, 1.0]}},
               "environment": "real"},
        out_dir=None, vision=ExplodingVision(),
        observe_scan_config={"anchors_deg": []},
        look_gate_config={"enabled": False},
        look_batch_config={"enabled": False},
        reuse_look_config=reuse_config,
    )
    return SimpleNamespace(pipe=pipe, client=client, calib=calib, served=served)


def good_look():
    return {"ok": True, "why": "", "report": {"reused": True}}


# ---------------------------------------------------------------------------
# 命中：同目标 + 新鲜 + 臂没挪窝 → 用掉缓存并清空
# ---------------------------------------------------------------------------

def test_reuses_fresh_look_for_same_target_when_arm_still():
    rig = make_pipe()
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "cube"}

    taken = rig.pipe._take_cached_look()

    assert taken is not None
    look, age_s, joints = taken
    assert look["ok"] is True and age_s < 2.0
    assert joints == rig.client.joints_deg
    # 用掉即清空：同一份测量不能给第二次 pick（可能已经不是同一状态了）
    assert rig.pipe._take_cached_look() is None


def test_observe_short_circuits_with_cached_look():
    rig = make_pipe()
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "cube"}

    result = {"ok": False, "stages": {}}
    look, scan_stage = rig.pipe._observe(result)

    assert look["ok"] is True
    assert scan_stage is None
    # 没有走位（servo 一次都没调）、没有碰视觉
    assert rig.served == []
    assert rig.pipe.vision.calls == 0
    assert result["stages"]["photo"]["reused_look"] is True
    assert result["stages"]["photo"]["look_joints_deg"] == [round(v, 2) for v in rig.client.joints_deg]


# ---------------------------------------------------------------------------
# 不复用：臂挪了 / 过期 / 目标变了 / 关掉开关
# ---------------------------------------------------------------------------

def test_does_not_reuse_when_arm_moved():
    rig = make_pipe()
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "cube"}
    rig.client.joints_deg[4] += 10.0                     # 臂抬了 10°，超过 4° 上限

    assert rig.pipe._take_cached_look() is None
    assert rig.pipe._look_cache is not None              # 没被消费掉，留着不碍事


def test_does_not_reuse_when_stale():
    rig = make_pipe()
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic() - 120.0,
                            "joints": list(rig.client.joints_deg), "target": "cube"}

    assert rig.pipe._take_cached_look() is None


def test_does_not_reuse_when_target_changed():
    rig = make_pipe()
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "potato"}

    assert rig.pipe._take_cached_look() is None


def test_reuse_can_be_disabled_and_tolerances_are_configurable():
    rig = make_pipe(reuse_config={"enabled": False})
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "cube"}
    assert rig.pipe._take_cached_look() is None

    # 关掉开关时 _observe 必须照常去拍照位（servo 被调用）
    rig.served.clear()
    rig.pipe._look = lambda label: good_look()          # 不碰真视觉，只看"有没有走位"
    rig.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                            "joints": list(rig.client.joints_deg), "target": "cube"}
    rig.pipe._observe({"ok": False, "stages": {}})
    assert rig.served, "关掉复用后应当走原来的拍照流程"

    # 阈值可调：把关节容差放宽到 20°，10° 的挪动就允许复用
    rig2 = make_pipe(reuse_config={"max_joint_delta_deg": 20.0})
    rig2.pipe._look_cache = {"look": good_look(), "mono": time.monotonic(),
                             "joints": list(rig2.client.joints_deg), "target": "cube"}
    rig2.client.joints_deg[4] += 10.0
    assert rig2.pipe._take_cached_look() is not None


def test_bad_config_falls_back_to_defaults():
    rig = make_pipe(reuse_config={"enabled": "yes", "max_age_s": "abc",
                                  "max_joint_delta_deg": None})
    cfg = rig.pipe._reuse_config()
    assert cfg == {"enabled": True, "max_age_s": 45.0, "max_joint_delta_deg": 4.0}
