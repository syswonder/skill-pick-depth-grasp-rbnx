"""下爪前夹爪满开校验（pipeline.ensure_gripper_open）的离线用例。

半开的指头比物体宽不了多少，下爪时会蹭到物体顶面。真机回读比命令低约 2.6 mm
（102 mm 命令、100 mm 行程、回读 99.4 mm），所以判据留 5 mm 容差；不满就补开
一次，还不行就作废这一轮。
"""

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parents[1]
GRASP_DIR = PKG_DIR / "grasp_skill"
for _path in (str(GRASP_DIR), str(PKG_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from grasp_skill import pipeline  # noqa: E402

TARGET = 0.102          # 清单里的满开口
FULL_READBACK = 0.0994  # 真机满开时的实际回读


class FakeGripperClient:
    """只实现 state()/gripper() 的夹爪客户端；after 是补开后能到的开口。"""

    def __init__(self, opening, after=None, error=None):
        self.opening = opening
        self.after = after
        self.error = error
        self.calls = 0

    def state(self):
        return {"gripper_m": self.opening}

    def gripper(self, target):
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        if self.after is not None:
            self.opening = self.after
        return self.opening


def test_full_open_does_not_recommand():
    client = FakeGripperClient(FULL_READBACK)
    record = pipeline.ensure_gripper_open(client, TARGET)
    assert record["ok"] is True
    assert record["retried"] is False
    assert client.calls == 0
    assert record["before_mm"] == 99.4
    assert record["after_mm"] == 99.4
    assert record["min_mm"] == 97.0


def test_partial_open_retries_once_and_records_both_values():
    client = FakeGripperClient(0.056, after=FULL_READBACK)
    record = pipeline.ensure_gripper_open(client, TARGET)
    assert record["ok"] is True
    assert record["retried"] is True
    assert client.calls == 1
    assert record["before_mm"] == 56.0
    assert record["after_mm"] == 99.4


def test_still_partial_after_retry_fails_and_keeps_reading():
    client = FakeGripperClient(0.056, after=0.056)
    record = pipeline.ensure_gripper_open(client, TARGET)
    assert record["ok"] is False
    assert record["retried"] is True
    assert record["before_mm"] == 56.0
    assert record["after_mm"] == 56.0


def test_retry_error_is_reported_not_raised():
    client = FakeGripperClient(0.056, error="关节状态没回来")
    record = pipeline.ensure_gripper_open(client, TARGET)
    assert record["ok"] is False
    assert record["retried"] is True
    assert "关节状态没回来" in record["error"]
    assert record["after_mm"] is None
