"""下爪最后一段的到达语义（motion.descend_to_approach）离线用例。

2026-12-10 的两次失败：粗段已经到物体高度（离接近点不到 1 mm），细步却从过期的
悬停种子解 IK；够不着时可达性逻辑把目标收回到悬停，臂先抬 111 mm，下一步"没动"
被当成接触，最后在悬停高度合爪夹空。同一天的 5 次成功全部是粗段到达就合爪。

所以这里锁三件事：

  1. 粗段到达接近点就是终点，直接合爪，没有小步下探；
  2. 接近点被可达性收回（从悬停够不着）时，一步都不往下走，也不合爪；
  3. 下爪前的可达性预判（descent_feasible）和真正下爪用同一条收回判据：小收回
     放行，大收回在下爪之前就拒掉。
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

START = np.array([0.50, 0.25, 0.0])
REACH_Z = -0.1505         # 从悬停往下，低于这个高度只能到这儿（模拟工作区边缘）
GAP = 0.010               # 接近点 = 抓取点上方 10 mm
SETTLED = 0.015           # 下爪粗段的到位判据


class EdgeCalib:
    """前三关节当爪尖；低于 reach_z 的目标只能到 reach_z。

    带关节移动闸、且最近点也差得超过 settled 时，交回种子姿态——这正是真机
    Calibration.solve 的 keep_fallback：不是"最近可达点"，而是"这一步没解"。
    """

    def __init__(self, reach_z=REACH_Z):
        self.reach_z = reach_z
        self._seed = START.copy()
        self.last_solve_debug = None

    def seed(self, joints_deg):
        self._seed = np.asarray(joints_deg, dtype=float).copy()

    def solve(self, target, rotation, **kwargs):
        target = np.asarray(target, dtype=float)
        if target[2] < self.reach_z:
            nearest = np.array([target[0], target[1], self.reach_z])
            error = float(np.linalg.norm(target - nearest))
            settled = float(kwargs.get("settled_m") or 0.002)
            if kwargs.get("max_joint_move_deg") is not None and error > settled:
                self.last_solve_debug = {"selected": "keep_fallback"}
                return {"ok": True, "joints_deg": self._seed.tolist(),
                        "tip": self._seed.tolist(),
                        "position_error_m": float(np.linalg.norm(target - self._seed)),
                        "rotation": np.eye(3).tolist(), "message": "原地不动"}
            self.last_solve_debug = {"selected": "primary"}
            return {"ok": True, "joints_deg": nearest.tolist(), "tip": nearest.tolist(),
                    "position_error_m": error, "rotation": np.eye(3).tolist(),
                    "message": "最近点"}
        self.last_solve_debug = {"selected": "primary"}
        return {"ok": True, "joints_deg": target.tolist(), "tip": target.tolist(),
                "position_error_m": 0.0, "rotation": np.eye(3).tolist(), "message": "ok"}

    def flange(self, joints_deg):
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(joints_deg, dtype=float)[:3]
        return pose

    def tip(self, pose):
        return np.asarray(pose, dtype=float)[:3, 3].copy()


def _run(target_z):
    calib = EdgeCalib()
    log = []

    def move(joints_deg):
        actual = np.asarray(joints_deg, dtype=float).copy()
        log.append(actual)
        return actual

    res = motion.descend_to_approach(
        calib, move, np.array([START[0], START[1], target_z]), np.eye(3),
        direction=np.array([0.0, 0.0, -1.0]), coarse_gap_m=GAP,
        max_joint_move_deg=70.0, settled_m=SETTLED, n_starts=4)
    return res, log


def test_coarse_arrival_is_terminal_and_never_lifts():
    target_z = -0.160                 # 接近点 -0.150，可达
    res, log = _run(target_z)
    assert res["ok"]
    assert res["contact"]["detected"] is True
    assert res["contact"]["reason"] == "coarse_arrived"
    assert res["steps"] == []                         # 没有小步下探
    assert abs(log[-1][2] - (target_z + GAP)) < 1e-6  # 停在接近点
    assert max(point[2] for point in log) <= START[2] + 1e-9   # 全程没有往上走


def test_pulled_approach_aborts_before_the_fine_path():
    target_z = -0.175                 # 接近点 -0.165，比可达高度低 14.5 mm
    res, log = _run(target_z)
    assert res["ok"] is False
    assert res["contact"]["detected"] is False
    assert res.get("reach_clamped_m", 0.0) > motion.REACH_PULL_ALLOW_M
    # 只走到可达高度，没有继续往下，也没有在悬停高度合爪
    assert min(point[2] for point in log) >= REACH_Z - 1e-9
    assert res["steps"] == []


def test_descent_feasible_accepts_what_the_descent_can_reach():
    calib = EdgeCalib()
    calib.seed(START)
    check = motion.descent_feasible(
        calib, np.array([START[0], START[1], -0.150]), np.eye(3),
        settled_m=SETTLED, max_joint_move_deg=70.0, n_starts=4)
    assert check["ok"] is True
    assert check["pulled_m"] <= motion.REACH_PULL_ALLOW_M


def test_descent_feasible_tolerates_a_small_clamp():
    # 2.5 mm 的收回是正常 IK 残差（真机成功记录里出现过 2.1 mm），不是"够不着"
    calib = EdgeCalib()
    calib.seed(START)
    check = motion.descent_feasible(
        calib, np.array([START[0], START[1], -0.153]), np.eye(3),
        settled_m=SETTLED, max_joint_move_deg=70.0, n_starts=4)
    assert check["ok"] is True
    assert motion.REACH_CLAMP_M < check["pulled_m"] <= motion.REACH_PULL_ALLOW_M


def test_descent_feasible_tolerates_a_marginal_clamp():
    # 7.5 mm 的收回：2026-12-10 的极限位置是 6.7 mm，计划自己的横向容差是 20 mm
    calib = EdgeCalib()
    calib.seed(START)
    check = motion.descent_feasible(
        calib, np.array([START[0], START[1], -0.158]), np.eye(3),
        settled_m=SETTLED, max_joint_move_deg=70.0, n_starts=4)
    assert check["ok"] is True
    assert check["pulled_m"] <= motion.REACH_PULL_ALLOW_M


def test_descent_feasible_rejects_a_pulled_approach():
    calib = EdgeCalib()
    calib.seed(START)
    check = motion.descent_feasible(
        calib, np.array([START[0], START[1], -0.165]), np.eye(3),
        settled_m=SETTLED, max_joint_move_deg=70.0, n_starts=4)
    assert check["ok"] is False
    assert check["pulled_m"] > motion.REACH_PULL_ALLOW_M
