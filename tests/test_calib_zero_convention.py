"""零点口径：`flange` / `solve` / 臂命令三处必须是同一套数。

修的是 2026-11-30 现场那一轮（抓萝卜）：下爪命令 J4=1.70°、反馈 1.73°，
伺服 1:1 跟到了，可 `move_tip` 量出来爪尖差 15.9 mm，判"被挡住"、不合爪、
整轮作废。差的 15.6 mm 全是 J4 零点 -4.66° 在 0.38 m 力臂上的投影——
`_solve_target` 把链里的"真实角"当编码器角交回去，臂 1:1 跟到之后
`flange()` 又加了一次零点。

判据：解出来的 `joints_deg` 原样发给臂、原样读回来之后，`flange()` 必须
把爪尖放回 IK 目标点（残差 = IK 自己的误差），而不是差一个零点力臂。
"""

import sys
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parents[1]
for _path in (str(PKG_DIR / "grasp_skill"), str(PKG_DIR / "grasp_skill" / "calib")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from calib.calib_io import Calibration  # noqa: E402

# 现场清单里的那组数（robonix_manifest.nx.yaml，2026-11-27 标定）
NUMBERS = {
    "gripper_camera": np.eye(4).tolist(),
    "tip_in_flange": [0.0, 0.0, 0.14287],
    "correction": {
        "zeros_deg": [0.038437504, -0.131735700, 0.918632969,
                      -4.664753270, 1.674362426, 0.0],
        "offsets_m": [[0.0, 0.0, 0.0],
                      [-0.003096059, 0.000423297, 0.000227045],
                      [0.002821083, -0.001849168, 0.000227106],
                      [0.002188897, 0.000227036, 0.000360282],
                      [-0.000948082, -0.000360262, -0.000764686],
                      [0.0, 0.0, 0.0]],
    },
}


def _calib() -> Calibration:
    return Calibration.from_numbers(NUMBERS)


def test_solved_joints_round_trip_to_target_through_flange():
    calib = _calib()
    target = np.array([0.37474683707058276, 0.0033496897059301658, -0.13900612617843805])
    rotation = np.array([[0.004615486516718829, -0.9965737396120425, 0.08258013562523982],
                         [-0.9999100618541729, -0.0035594627018364234, 0.012930523116196618],
                         [-0.0125922788643774, -0.08263238917605645, -0.9965005382698289]])
    calib.seed([0.0] * 6)
    solved = calib.solve(target, rotation, n_starts=8)
    assert solved["ok"]
    # 臂把命令原样跟到（1:1）——现场实测就是这样
    measured = calib.tip(calib.flange(np.asarray(solved["joints_deg"], dtype=float)))
    residual = float(np.linalg.norm(measured - target))
    # 修好之后，"量出来的残差"就是 IK 自己的误差；修之前这里恒差一个零点力臂（~15 mm）
    assert residual < 0.001, (
        "解出的关节角原样回读后爪尖离目标 %.2f mm——零点又加/减了两次"
        % (residual * 1000))


def test_flange_and_chain_agree_on_encoder_angles():
    """`flange(q)` 必须等于链在 `q + zeros` 处的正解（同一套口径）。"""
    calib = _calib()
    q = np.array([0.0, 60.0, -60.0, 0.0, 30.0, 0.0])
    zeros = np.asarray(NUMBERS["correction"]["zeros_deg"], dtype=float)
    chain = calib.chain.forward_kinematics(np.deg2rad(q + zeros)).matrix()
    assert np.allclose(calib.flange(q), chain, atol=1e-9)
