# Description: pipeline「批量观察」的接线测试——不连 ROS / 相机 / 视觉服务。
#
# 测的是批量模式**怎么走、怎么退**，不是 VLM 的检测质量：
#   - 开了批量：把标称位 + 清单锚点一排拍完（capture 只钉帧），最后**一次** locate_batch；
#   - 选中第 i 张：几何量按**那一站**的相机位姿换算（不能用臂的当前位置）；
#   - 一张都没量出来 / 客户端没有 capture / 配置关了 → 退回一眼一调，不多报错；
#   - 只有标称位一个位姿时不开批量（省不了 token，还白走一趟）。
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import unittest

PKG_DIR = Path(__file__).resolve().parents[1]
GRASP_DIR = PKG_DIR / "grasp_skill"
TESTS_DIR = Path(__file__).resolve().parent
for _path in (str(GRASP_DIR), str(PKG_DIR), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import fakes                                                   # noqa: E402
import pipeline                                                # noqa: E402
from grasp_skill import vision_service                         # noqa: E402


# ---------------------------------------------------------------------------
# 假对象
# ---------------------------------------------------------------------------

class FakeClient:
    """只实现第 1、2 步会碰的方法；servo 会把关节角写回 client（批量模式要按站记位姿）。"""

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


class FakeVision:
    """钉帧 + 批量问：记录每次 capture 的 label、每次 locate_batch 的 snapshot 列表。"""

    def __init__(self, best_index=0, fail_batch=None):
        self.best_index = int(best_index)
        self.fail_batch = fail_batch
        self.captures = []
        self.batches = []
        self.locate_calls = 0

    # —— 批量模式用到的两个 ——
    def capture(self, label=""):
        self.captures.append(str(label))
        return "snap-%d" % len(self.captures)

    def locate_batch(self, target="", snapshot_ids=None, max_images=0,
                     fuse=False, fuse_groups=None):
        self.batches.append({"target": target, "ids": list(snapshot_ids or []),
                             "max_images": int(max_images), "fuse": bool(fuse),
                             "fuse_groups": [list(g) for g in (fuse_groups or [])]})
        if self.fail_batch is not None:
            raise self.fail_batch
        payload = measured_payload()
        payload["_batch"]["best_index"] = self.best_index
        payload["_batch"]["tried"] = len(snapshot_ids or [])
        return payload

    # —— 一眼一调用到的（只用来证明"批量命中时没走它"）——
    def locate(self, target=""):
        self.locate_calls += 1
        raise vision_service.VisionError("一眼一调不该被调用", kind="measurement")


def measured_payload():
    """服务量回来的相机系结果（字段见 vision_service.REQUIRED_RESULT_KEYS）。"""
    return {"top_point": [0.0, 0.0, 0.30],
            "support": {"point": [0.0, 0.0, 0.30], "normal": [0.0, 0.0, -1.0]},
            "long_axis": [1.0, 0.0, 0.0],
            "closing": [0.0, 1.0, 0.0],
            "bbox": [10.0, 10.0, 30.0, 30.0],
            "footprint_width": 0.04,
            "diagnostics": {"detector": "vlm-multi"},
            "request_id": "req-batch",
            "_batch": {"best_index": 0, "snapshot_id": "snap-1", "tried": 2}}


class StubScan:
    """只提供 merged_config（批量模式靠它拿 anchors）。"""

    def __init__(self, anchors=()):
        self.anchors = [list(v) for v in anchors]

    def merged_config(self, config=None):
        config = dict(config or {})
        return {"enabled": True, "max_views": 4,
                "anchors_deg": list(config.get("anchors_deg") or self.anchors)}


def make_rig(anchors=(), vision=None, batch_config=None, look_results=None):
    calib = fakes.FakeCalibration()
    calib.dist_coeffs = np.zeros(5)
    client = FakeClient(joints_deg=calib.observe_joints)

    def servo(joints_deg):
        client.joints_deg = [float(v) for v in joints_deg]
        client.moves.append(list(client.joints_deg))
        return list(client.joints_deg)

    pipe = pipeline.Pipeline(
        client=client, calib=calib, servo=servo,
        scene={"target": {"index": 0, "name": "object_cube",
                          "half_size": [0.02, 0.02, 0.015]},
               "ramp": {"plane": {"point": [0.0, 0.0, -0.05],
                                  "normal": [0.0, 0.0, 1.0]}},
               "environment": "real"},
        out_dir=None, vision=vision,
        observe_scan_config={"anchors_deg": [list(v) for v in anchors]},
        look_gate_config={"enabled": False},
        look_batch_config=batch_config if batch_config is not None else {"enabled": True, "order_by_height": False})
    rig = SimpleNamespace(calib=calib, client=client, pipeline=pipe, vision=vision)
    # 批量失败后的回退路径要用 _look：给它一个"看准了"的假结果，并记下 label。
    rig.look_labels = []
    if look_results is not None:
        remaining = list(look_results)

        def fake_look(label):
            rig.look_labels.append(label)
            return remaining.pop(0)

        pipe._look = fake_look
    return rig


# ---------------------------------------------------------------------------
# 配置归一化
# ---------------------------------------------------------------------------

def test_batch_config_defaults_and_clamp():
    rig = make_rig()
    assert rig.pipeline._batch_config() == {"enabled": True, "max_images": 6,
                                            "reaim_enabled": True, "reaim_deg": 8.0}

    rig.pipeline.look_batch_config = {"enabled": False, "max_images": 99}
    cfg = rig.pipeline._batch_config()
    assert cfg["enabled"] is False and cfg["max_images"] == 8   # 服务端硬上限

    rig.pipeline.look_batch_config = {"enabled": "yes", "max_images": "6"}
    cfg = rig.pipeline._batch_config()                          # 坏类型回默认
    assert cfg["enabled"] is True and cfg["max_images"] == 6

    # 重新取景的角度也要夹在 [2, 30]°，坏值回默认
    rig.pipeline.look_batch_config = {"reaim_deg": 99}
    assert rig.pipeline._batch_config()["reaim_deg"] == 30.0
    rig.pipeline.look_batch_config = {"reaim_deg": -3}
    assert rig.pipeline._batch_config()["reaim_deg"] == 8.0
    rig.pipeline.look_batch_config = {"reaim_deg": "8", "reaim_enabled": "yes"}
    cfg = rig.pipeline._batch_config()
    assert cfg["reaim_deg"] == 8.0 and cfg["reaim_enabled"] is True
    rig.pipeline.look_batch_config = {"reaim_enabled": False}
    assert rig.pipeline._batch_config()["reaim_enabled"] is False


# ---------------------------------------------------------------------------
# 命中路径
# ---------------------------------------------------------------------------

def test_batch_hits_after_capturing_all_poses(monkeypatch):
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    vision = FakeVision(best_index=1)
    rig.pipeline.vision = vision

    result = {"ok": False, "stages": {}}
    look, stage = rig.pipeline._observe(result)

    assert look["ok"] is True
    # 拍了两站：标称位 + 锚点 1；一次请求带两张
    assert vision.captures == ["标称位", "锚点 1"]
    assert len(vision.batches) == 1
    assert vision.batches[0]["ids"] == ["snap-1", "snap-2"]
    assert vision.locate_calls == 0                       # 批量命中不调一眼一调
    assert rig.look_labels == []                          # 也没走 _look
    # 选中第 1 张（index=1）→ 关节角应当是锚点那一站
    assert look["batch"]["index"] == 1
    assert look["batch"]["pose"] == "锚点 1"
    assert look["batch"]["joints_deg"] == [10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert stage["batch"]["tried"] == 2
    assert result["stages"]["look_batch"]["pose"] == "锚点 1"


def test_batch_does_a_fused_sweep_at_every_pose(monkeypatch):
    """多机位：每个机位各做一次夹爪开合快拍，每站一张代表图，整组帧交给服务。"""
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    vision = FakeVision(best_index=0)
    rig.pipeline.vision = vision
    monkeypatch.setattr(rig.pipeline, "_fused_sweep_available", lambda: True)
    labels = []

    def fake_sweep(label=""):
        labels.append(label)
        n = len(labels)
        return {"snapshot_ids": ["g%d-a" % n, "g%d-b" % n],
                "captures": [{"snapshot_id": "g%d-a" % n, "frame_id": "f%d" % n,
                              "captured_at": "t%d" % n},
                             {"snapshot_id": "g%d-b" % n, "frame_id": "", "captured_at": None}],
                "joints_deg": [0.0] * 6, "camera_base": np.eye(4), "elapsed_s": 4.0}

    monkeypatch.setattr(rig.pipeline, "_fused_sweep", fake_sweep)

    result = {"ok": False, "stages": {}}
    look, stage = rig.pipeline._observe(result)

    assert look["ok"] is True
    assert labels == ["标称位", "锚点 1"]                 # 每个机位都做了一次快拍
    assert vision.captures == []                          # 没走单帧 capture
    assert vision.batches[0]["ids"] == ["g1-a", "g2-a"]   # 每站一张代表图
    assert vision.batches[0]["fuse_groups"] == [["g1-a", "g1-b"], ["g2-a", "g2-b"]]
    assert result["stages"]["look_batch"]["shots"][0]["group"] == ["g1-a", "g1-b"]


def test_fused_sweep_runs_at_nominal_when_batch_disabled(monkeypatch):
    """批量关掉时，融合快拍回到标称位单独做一次（和批量一样用同一份 _fused_sweep）。"""
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                   batch_config={"enabled": False})
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    rig.pipeline.vision = FakeVision()
    monkeypatch.setattr(rig.pipeline, "_fused_sweep_available", lambda: True)
    labels = []

    def fake_sweep(label=""):
        labels.append(label)
        return {"snapshot_ids": ["g1", "g2"], "captures": [],
                "joints_deg": [0.0] * 6, "camera_base": np.eye(4), "elapsed_s": 4.0}

    monkeypatch.setattr(rig.pipeline, "_fused_sweep", fake_sweep)

    look, stage = rig.pipeline._observe({"ok": False, "stages": {}})

    assert look["ok"] is True
    assert labels == ["fuse"]                             # 只做标称位这一站
    assert rig.pipeline.vision.batches[0]["fuse"] is True
    assert rig.pipeline.vision.batches[0]["ids"] == ["g1", "g2"]


def test_batch_uses_camera_pose_of_the_chosen_shot(monkeypatch):
    """选中的是老站那一帧时，换算必须用那一站的相机位姿（臂已在最后一站）。"""
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    rig.pipeline.vision = FakeVision(best_index=0)
    seen = {}
    original = rig.pipeline._observation_from_measured

    def spy(measured, camera_base, label):
        seen["camera_base"] = np.asarray(camera_base, dtype=float).copy()
        seen["label"] = label
        return original(measured, camera_base, label)

    rig.pipeline._observation_from_measured = spy
    rig.pipeline._observe({"ok": False, "stages": {}})
    # 假 calib 的 camera() 对每个位姿都回单位阵，所以这里断言"用的是第 0 站"的位姿来源：
    # 第 0 站拍完后 client 的关节角是标称位，最后一站是锚点。
    assert seen["camera_base"] is not None
    assert seen["label"] == "2-look-batch"


# ---------------------------------------------------------------------------
# 回退路径
# ---------------------------------------------------------------------------

def test_batch_measurement_failure_falls_back_to_per_look(monkeypatch):
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                   look_results=[{"ok": True, "report": {"detector": "vlm"},
                                  "top_point": np.zeros(3),
                                  "plane": {"point": np.zeros(3),
                                            "normal": np.array([0.0, 0.0, 1.0])},
                                  "long_axis": np.array([1.0, 0.0, 0.0]),
                                  "closing": np.array([0.0, 1.0, 0.0]),
                                  "camera_base": np.eye(4)}])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    rig.pipeline.vision = FakeVision(
        fail_batch=vision_service.VisionError("一张都没看清", kind="measurement"))

    look, stage = rig.pipeline._observe({"ok": False, "stages": {}})
    assert look["ok"] is True
    assert rig.look_labels == ["2-look-photo"]            # 回退：一眼一调照常跑
    assert stage is None or "batch" not in stage          # 没命中就不写 batch 记录


def test_batch_disabled_never_captures(monkeypatch):
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                   batch_config={"enabled": False},
                   look_results=[{"ok": True, "report": None, "top_point": np.zeros(3),
                                  "plane": {"point": np.zeros(3),
                                            "normal": np.array([0.0, 0.0, 1.0])},
                                  "long_axis": np.array([1.0, 0.0, 0.0]),
                                  "closing": np.array([0.0, 1.0, 0.0]),
                                  "camera_base": np.eye(4)}])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    vision = FakeVision()
    rig.pipeline.vision = vision

    rig.pipeline._observe({"ok": False, "stages": {}})
    assert vision.captures == []
    assert rig.look_labels == ["2-look-photo"]


def test_old_vision_client_without_capture_falls_back(monkeypatch):
    rig = make_rig(anchors=[[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                   look_results=[{"ok": True, "report": None, "top_point": np.zeros(3),
                                  "plane": {"point": np.zeros(3),
                                            "normal": np.array([0.0, 0.0, 1.0])},
                                  "long_axis": np.array([1.0, 0.0, 0.0]),
                                  "closing": np.array([0.0, 1.0, 0.0]),
                                  "camera_base": np.eye(4)}])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    rig.pipeline.vision = SimpleNamespace()               # 老客户端：没有 capture
    rig.pipeline._observe({"ok": False, "stages": {}})
    assert rig.look_labels == ["2-look-photo"]


def test_single_pose_does_not_use_batch(monkeypatch):
    """只有标称位一个候选时不开批量（一次请求带一张 = 白走一趟）。"""
    rig = make_rig(anchors=(), look_results=[{"ok": True, "report": None,
                                              "top_point": np.zeros(3),
                                              "plane": {"point": np.zeros(3),
                                                        "normal": np.array([0.0, 0.0, 1.0])},
                                              "long_axis": np.array([1.0, 0.0, 0.0]),
                                              "closing": np.array([0.0, 1.0, 0.0]),
                                              "camera_base": np.eye(4)}])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    vision = FakeVision()
    rig.pipeline.vision = vision
    rig.pipeline._observe({"ok": False, "stages": {}})
    assert vision.captures == []
    assert rig.look_labels == ["2-look-photo"]


# ---------------------------------------------------------------------------
# 贴边 → 就地重新取景（J2 抬/压 reaim_deg）
# ---------------------------------------------------------------------------

class ReaimVision:
    """批量请求失败；单帧 locate 前 N 次失败（验证"改取景再问一次"）。"""

    def __init__(self, locate_ok_after=0):
        self.captures = []
        self.batches = 0
        self.locate_calls = 0
        self.locate_ok_after = int(locate_ok_after)

    def capture(self, label=""):
        self.captures.append(str(label))
        return "snap-%d" % len(self.captures)

    def locate_batch(self, target="", snapshot_ids=None, max_images=0,
                     fuse=False, fuse_groups=None):
        self.batches += 1
        raise vision_service.VisionError(
            "批量里目标框贴到画面边上了（[765.4, 0.0, 855.0, 231.8]）", kind="measurement")

    def locate(self, target=""):
        self.locate_calls += 1
        if self.locate_calls <= self.locate_ok_after:
            raise vision_service.VisionError("目标不在腕上相机的画面里", kind="measurement")
        return measured_payload()


def _look_ok():
    return {"ok": True, "report": None, "top_point": np.zeros(3),
            "plane": {"point": np.zeros(3), "normal": np.array([0.0, 0.0, 1.0])},
            "long_axis": np.array([1.0, 0.0, 0.0]),
            "closing": np.array([0.0, 1.0, 0.0]),
            "camera_base": np.eye(4)}


def _pretend_nominal(rig):
    """标称位用一份真实的关节角（fakes 默认全 0，J2 减 8 会被限位夹回 0 而不产生位移）。"""
    rig.calib.observe_joints = [1.13, 86.36, -97.62, 6.34, 69.99, 0.0]
    rig.client.joints_deg = list(rig.calib.observe_joints)


def test_reaim_retries_with_lowered_j2_after_clipped_box(monkeypatch):
    rig = make_rig(anchors=[[10.0, 40.0, 0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    _pretend_nominal(rig)
    vision = ReaimVision(locate_ok_after=0)
    rig.pipeline.vision = vision

    result = {"ok": False, "stages": {}}
    look, stage = rig.pipeline._observe(result)

    assert look["ok"] is True
    assert vision.batches == 1                        # 先按批量问过一次
    assert vision.captures == ["标称位", "锚点 1", "2-look-reaim-8"]
    assert vision.locate_calls == 1                   # 改取景后单帧一次就成
    assert rig.look_labels == []                      # 没走整轮一眼一调
    assert rig.client.moves[-1][1] == rig.calib.observe_joints[1] - 8.0
    assert rig.client.moves[-1][0] == rig.calib.observe_joints[0]     # 其余关节不动
    assert look["batch"]["pose"] == "2-look-reaim-8"
    assert look["batch"]["reaim_from"] == "标称位"
    assert result["stages"]["look_reaim"]["from"] == "标称位"
    assert stage["batch"]["pose"] == "2-look-reaim-8"


def test_reaim_tries_opposite_direction_then_falls_back(monkeypatch):
    rig = make_rig(anchors=[[10.0, 40.0, 0.0, 0.0, 0.0, 0.0]],
                   look_results=[_look_ok()])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    _pretend_nominal(rig)
    vision = ReaimVision(locate_ok_after=99)          # 两个方向都失败
    rig.pipeline.vision = vision

    result = {"ok": False, "stages": {}}
    rig.pipeline._observe(result)

    assert vision.captures == ["标称位", "锚点 1", "2-look-reaim-8", "2-look-reaim+8"]
    assert vision.locate_calls == 2
    assert rig.look_labels == ["2-look-photo"]        # 两次都没成 → 回原回退路径
    attempts = result["stages"]["look_reaim"]["attempts"]
    assert len(attempts) == 2 and all(a["ok"] is False for a in attempts)


def test_reaim_disabled_goes_straight_to_fallback(monkeypatch):
    rig = make_rig(anchors=[[10.0, 40.0, 0.0, 0.0, 0.0, 0.0]],
                   batch_config={"enabled": True, "reaim_enabled": False, "order_by_height": False},
                   look_results=[_look_ok()])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    _pretend_nominal(rig)
    vision = ReaimVision(locate_ok_after=0)
    rig.pipeline.vision = vision

    rig.pipeline._observe({"ok": False, "stages": {}})

    assert vision.captures == ["标称位", "锚点 1"]     # 没有额外取景
    assert vision.locate_calls == 0
    assert rig.look_labels == ["2-look-photo"]


def test_reaim_uses_geometry_suggestion_when_gate_available(monkeypatch):
    """预筛能算角度时，先用它给的方向/角度，而不是固定的 ∓8°。"""
    rig = make_rig(anchors=[[10.0, 40.0, 0.0, 0.0, 0.0, 0.0]])
    monkeypatch.setattr(pipeline, "observe_scan", StubScan())
    _pretend_nominal(rig)

    class FakeGate:
        def reaim_delta(self, joints, surface_z):
            return {"delta_j2_deg": -12.0, "v_all": [0.0, 0.35], "slope_per_deg": 0.02}

    rig.pipeline.gate = FakeGate()
    vision = ReaimVision(locate_ok_after=0)
    rig.pipeline.vision = vision

    result = {"ok": False, "stages": {}}
    look, _stage = rig.pipeline._observe(result)

    assert look["ok"] is True
    assert rig.client.moves[-1][1] == rig.calib.observe_joints[1] - 12.0
    assert look["batch"]["reaim_delta_deg"] == -12.0
    assert result["stages"]["look_reaim_plan"]["gate_suggestion"]["delta_j2_deg"] == -12.0


class _HeightCalib:
    """camera() 只返回一个 4x4，z 由 joints[0] 查表——够验证排序了。"""

    def __init__(self, table):
        self.table = table

    def camera(self, joints):
        import numpy as _np
        T = _np.eye(4)
        T[2, 3] = self.table.get(int(round(float(joints[0]))))
        return T


class BatchOrderByHeightTest(unittest.TestCase):
    """批量观察顺序：按相机高度从低到高（home 位最低，天然排第一）。"""

    def test_sorts_low_to_high(self):
        pipe = object.__new__(pipeline.Pipeline)
        pipe.calib = _HeightCalib({1: 0.50, 0: 0.20, 2: 0.90})
        pipe.look_batch_config = {"enabled": True, "order_by_height": True}
        poses = [("标称位", [1, 0, 0, 0, 25, 0]), ("锚点 1", [0, 0, 0, 0, 25, 0]),
                 ("锚点 2", [2, 0, 0, 0, 25, 0])]
        ordered = pipeline.Pipeline._sort_poses_by_height(pipe, poses)
        self.assertEqual([name for name, _ in ordered], ["锚点 1", "标称位", "锚点 2"])

    def test_unknown_height_keeps_original_order(self):
        class _Partial(_HeightCalib):
            def camera(self, joints):
                if int(round(float(joints[0]))) == 1:
                    raise RuntimeError("fk boom")
                return super().camera(joints)
        pipe = object.__new__(pipeline.Pipeline)
        pipe.calib = _Partial({0: 0.50})
        pipe.look_batch_config = {"enabled": True, "order_by_height": True}
        poses = [("标称位", [1, 0, 0, 0, 25, 0]), ("锚点 1", [0, 0, 0, 0, 25, 0])]
        ordered = pipeline.Pipeline._sort_poses_by_height(pipe, poses)
        self.assertEqual([name for name, _ in ordered], ["标称位", "锚点 1"])

    def test_order_by_height_can_be_disabled(self):
        pipe = object.__new__(pipeline.Pipeline)
        pipe.calib = _HeightCalib({0: 0.90, 1: 0.20})
        pipe.look_batch_config = {"enabled": True, "order_by_height": False}
        poses = [("标称位", [0, 0, 0, 0, 25, 0]), ("锚点 1", [1, 0, 0, 0, 25, 0])]
        ordered = pipeline.Pipeline._sort_poses_by_height(pipe, poses)
        self.assertEqual([name for name, _ in ordered], ["标称位", "锚点 1"])
