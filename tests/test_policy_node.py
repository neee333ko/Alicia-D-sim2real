"""policy_node 纯逻辑测试：不建 DDS、不加载模型，只测控制循环和状态处理。

`PolicyNode.__init__` 会加载 checkpoint、起推理线程、建 ROS 接口，代价高且要
真环境。这里用 `object.__new__` 绕过它，只注入被测函数真正用到的字段，
和 test_orchestrator.py 的做法一致。

跑法（容器内，需要 ROS + torch + alicia_interfaces）：

    source /opt/ros/humble/setup.bash
    source ros2_ws/install/setup.bash
    pytest tests/test_policy_node.py -q
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_SRC = os.path.join(ROOT, "ros2_ws", "src", "policy_node")
if POLICY_SRC not in sys.path:
    sys.path.insert(0, POLICY_SRC)

# 宿主上没有 ROS / torch，直接跳过而不是报一堆 ImportError
pytest.importorskip("rclpy", reason="需要 ROS 2 环境，请在容器内运行")
policy_node = pytest.importorskip(
    "policy_node", reason="需要 rclpy / torch / alicia_interfaces"
)


class FakeLogger:
    """记录日志，避免依赖真实 Node 的 get_logger。"""

    def __init__(self):
        self.records: list[tuple[str, str]] = []

    def info(self, msg, **kwargs):
        self.records.append(("info", msg))

    def warn(self, msg, **kwargs):
        self.records.append(("warn", msg))

    def error(self, msg, **kwargs):
        self.records.append(("error", msg))

    def debug(self, msg, **kwargs):
        self.records.append(("debug", msg))


class FakePublisher:
    """只收集发布出去的数据，不碰 DDS。"""

    def __init__(self):
        self.msgs: list[list[float]] = []

    def publish(self, msg):
        self.msgs.append([float(v) for v in msg.data])


class FakeDataPublisher:
    """收集 String 消息的 data 字段。"""

    def __init__(self):
        self.data: list[str] = []

    def publish(self, msg):
        self.data.append(msg.data)


@pytest.fixture
def node():
    """裸 PolicyNode：只注入控制循环和状态处理用到的字段。"""
    n = object.__new__(policy_node.PolicyNode)
    n.log = FakeLogger()
    n.get_logger = lambda: n.log
    n.running = True
    n.queue = deque()
    n.last_action = None
    n.hold_since = None
    n.pub_cmd = FakePublisher()
    n.in_flight = False
    n.in_flight_since = 0.0
    # 默认刚请求过 chunk，避免控制循环顺手触发推理请求
    n.last_chunk_t = time.monotonic()
    n.last_chunk_dur = 1.0
    n._req_event = threading.Event()
    n.state = "idle"
    n.pub_status = FakeDataPublisher()
    n._goal_active = False
    return n


# ---------------------------------------------------------------- 控制循环
def test_control_tick_publishes_queued_action(node):
    """队列里有动作时，每拍取一条发出去，并记成 last_action。"""
    node.queue.extend([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    node._control_tick()

    assert node.pub_cmd.msgs == [[0.1, 0.2, 0.3]]
    assert node.last_action == [0.1, 0.2, 0.3]
    assert list(node.queue) == [[0.4, 0.5, 0.6]]
    assert node.hold_since is None


def test_control_tick_holds_last_action_then_stops(node):
    """队列空时先保持最后一个动作，超过 HOLD_TIMEOUT 后停发。"""
    node.last_action = [0.7] * 7

    node._control_tick()
    assert node.pub_cmd.msgs == [[0.7] * 7]
    assert node.hold_since is not None

    node.hold_since = time.monotonic() - policy_node.HOLD_TIMEOUT - 0.05
    node._control_tick()
    assert len(node.pub_cmd.msgs) == 1


def test_control_tick_does_nothing_when_idle(node):
    """没在跑试次时，即使队列里有动作也不发。"""
    node.running = False
    node.queue.append([0.1] * 7)

    node._control_tick()

    assert node.pub_cmd.msgs == []
    assert len(node.queue) == 1


def test_maybe_request_pacing(node):
    """未到周期不请求；到了周期才置事件并标记 in_flight。"""
    now = time.monotonic()
    node.last_chunk_dur = 1.0              # 周期 = 1.0 - 0.12 = 0.88s

    node.last_chunk_t = now - 0.5
    node._maybe_request(now)
    assert not node._req_event.is_set()
    assert node.in_flight is False

    node.last_chunk_t = now - 0.95
    node._maybe_request(now)
    assert node._req_event.is_set()
    assert node.in_flight is True


def test_maybe_request_timeout_clears_in_flight(node):
    """请求超时没回应就清掉 in_flight，否则推理线程挂掉后永远不再请求。"""
    now = time.monotonic()
    node.in_flight = True
    node.in_flight_since = now - policy_node.REQUEST_TIMEOUT - 0.1
    node.last_chunk_t = now               # 周期没到，不会立刻重发

    node._maybe_request(now)

    assert node.in_flight is False
    assert any(level == "warn" for level, _ in node.log.records)


def test_publish_status_readiness(node):
    """readiness 只在非 error 态为真；字段名要和 /sim/status 对齐。"""
    node.publish_status()
    payload = json.loads(node.pub_status.data[-1])
    assert payload["node"] == "policy"
    assert payload["liveness"] is True
    assert payload["readiness"] is True
    assert payload["state"] == "idle"

    node.state = "error"
    node.publish_status()
    assert json.loads(node.pub_status.data[-1])["readiness"] is False


def test_on_run_goal_rejects_second(node):
    """同一时刻只允许一个试次，避免两个控制循环同时发指令。"""
    assert node._on_run_goal(None) == policy_node.GoalResponse.ACCEPT
    assert node._goal_active is True
    assert node._on_run_goal(None) == policy_node.GoalResponse.REJECT


def test_on_run_cancel_stops(node):
    """取消一律接受，并立刻停止下发动作。"""
    node.running = True
    assert node._on_run_cancel(None) == policy_node.CancelResponse.ACCEPT
    assert node.running is False
