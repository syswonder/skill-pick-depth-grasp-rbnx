"""接触即停（motion.descend_contact）的离线用例。

假臂 + 一个不可穿透的承托面：面挡住时"实到"停在面上，于是"命令点 − 实到点"的
跟随误差跳起来、且方向是"没顶下去"——这正是真机上指头压住面时的信号。
"""

import sys
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]
GRASP_DIR = PKG_DIR / "grasp_skill"
for _path in (str(GRASP_DIR), str(PKG_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from grasp_skill import motion  # noqa: E402

SURFACE_Z = -0.090
SERVO_BIAS = 0.0004     # 每步少走 0.4 mm（模拟静摩擦的稳态误差，不该被当成接触）


class FakeCalib:
    """把关节角的前三维当爪尖坐标用。"""

    def solve(self, target, rotation, **kwargs):
        return {"ok": True, "joints_deg": np.asarray(target, dtype=float).copy(),
                "position_error_m": 0.0}

    def flange(self, joints_deg):
        T = np.eye(4)
        T[:3, 3] = np.asarray(joints_deg, dtype=float)[:3]
        return T

    def tip(self, T):
        return np.asarray(T, dtype=float)[:3, 3].copy()


def _run(target_z, log):
    def move(joints_deg):
        want = np.asarray(joints_deg, dtype=float).copy()
        real = want.copy()
        real[2] += SERVO_BIAS
        if real[2] < SURFACE_Z:
            real[2] = SURFACE_Z
        log.append(real.copy())
        return real

    return motion.descend_contact(FakeCalib(), move, np.array([0.42, 0.03, target_z]),
                                  np.eye(3), direction=np.array([0.0, 0.0, -1.0]),
                                  step_m=0.002, coarse_gap_m=0.016, track_err_m=0.0025)


def test_no_contact_when_target_above_surface():
    log = []
    res = _run(-0.082, log)
    assert res["ok"]
    assert res["contact"]["detected"] is False
    assert log[-1][2] > SURFACE_Z + 0.0005


def test_contact_stops_on_surface_instead_of_pressing():
    log = []
    res = _run(-0.096, log)          # 目标在面下 6 mm：没有接触检测就会一路压进去
    assert res["ok"]
    assert res["contact"]["detected"] is True
    assert res["contact"]["along_mm"] > 0            # 是"没顶下去"，不是横向偏
    assert log[-1][2] >= SURFACE_Z - 1e-6            # 停在面上，没穿过去


def test_small_servo_error_is_not_contact():
    log = []
    res = _run(-0.089, log)          # 目标离面 1 mm，伺服误差 0.4 mm 不该触发
    assert res["contact"]["detected"] is False
