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
    n.hold_frames = 0
    n.frame_seq = 0
    n.frame_t = time.monotonic()
    n.pub_cmd = FakePublisher()
    n.in_flight = False
    n.in_flight_since = 0.0
    n.lock = threading.Lock()
    n._req_event = threading.Event()
    n.state = "idle"
    n.pub_status = FakeDataPublisher()
    n._goal_active = False
    # 相机健康统计：fixture 默认两路都是"刚收到"，readiness 才可能为真
    n.img_stale = 0.5
    n.img_t = {"front": time.monotonic(), "wrist": time.monotonic()}
    n.img_count = {"front": 30, "wrist": 30}
    n.fps = {"front": 30.0, "wrist": 30.0}
    n._fps_t = time.monotonic()
    n._fps_prev = {"front": 0, "wrist": 0}
    return n


# ---------------------------------------------------------------- 控制循环
def test_step_once_publishes_queued_action(node):
    """队列里有动作时，每来一帧取一条发出去，并记成 last_action。"""
    node.queue.extend([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    node._step_once()

    assert node.pub_cmd.msgs == [[0.1, 0.2, 0.3]]
    assert node.last_action == [0.1, 0.2, 0.3]
    assert list(node.queue) == [[0.4, 0.5, 0.6]]
    assert node.hold_frames == 0


def test_step_once_holds_last_action_then_stops(node):
    """队列空时保持最后一个动作，超过 HOLD_FRAMES 帧后停发。"""
    node.last_action = [0.7] * 7

    for _ in range(policy_node.HOLD_FRAMES):
        node._step_once()
    assert node.pub_cmd.msgs == [[0.7] * 7] * policy_node.HOLD_FRAMES

    node._step_once()
    assert len(node.pub_cmd.msgs) == policy_node.HOLD_FRAMES


def test_watchdog_does_not_publish_when_idle(node):
    """看门狗只告警，不下发动作；空闲时连告警都没有。"""
    node.running = False
    node.queue.append([0.1] * 7)

    node._control_tick()

    assert node.pub_cmd.msgs == []
    assert len(node.queue) == 1
    assert node.log.records == []


def test_watchdog_warns_when_frames_stall(node):
    """试次在跑但长时间没有新帧时要告警，否则只能等 orchestrator 超时。"""
    node.frame_t = time.monotonic() - policy_node.WATCHDOG_S - 0.1

    node._control_tick()

    assert node.pub_cmd.msgs == []
    assert any(level == "warn" for level, _ in node.log.records)


def test_on_state_advances_frame_and_consumes_action(node, monkeypatch):
    """每条 /joint_states 推进一帧，并且在跑试次时消费一步动作。"""
    from sensor_msgs.msg import JointState

    node.state_buf = deque(maxlen=5)
    node._stamp_warned = False
    steps = []
    monkeypatch.setattr(node, "_step_once", lambda: steps.append(1))

    msg = JointState()
    msg.header.stamp.sec = 123
    msg.position = [0.1] * 7

    node.running = False
    node._on_state(msg)
    assert node.frame_seq == 1
    assert steps == []
    assert node.state_buf[-1][2] == 1

    node.running = True
    node._on_state(msg)
    assert node.frame_seq == 2
    assert steps == [1]


def test_maybe_request_by_remaining_frames(node):
    """队列剩得比提前量多就不请求；降到提前量才置事件并标记 in_flight。"""
    node.queue.extend([[0.0] * 7] * (policy_node.REQUEST_LEAD_FRAMES + 1))

    node._maybe_request()
    assert not node._req_event.is_set()
    assert node.in_flight is False

    node.queue.popleft()                    # 剩 REQUEST_LEAD_FRAMES 帧
    node._maybe_request()
    assert node._req_event.is_set()
    assert node.in_flight is True


def test_maybe_request_timeout_clears_in_flight(node):
    """请求超时没回应就清掉 in_flight，否则推理线程挂掉后永远不再请求。"""
    node.in_flight = True
    node.in_flight_since = time.monotonic() - policy_node.REQUEST_TIMEOUT - 0.1
    # 队列还很充足：超时清掉后不该立刻又发一次请求
    node.queue.extend([[0.0] * 7] * (policy_node.REQUEST_LEAD_FRAMES + 2))

    node._maybe_request()

    assert node.in_flight is False
    assert not node._req_event.is_set()
    assert any(level == "warn" for level, _ in node.log.records)


def test_publish_status_readiness(node):
    """readiness = 非 error 且两路图像都在 img_stale_s 内更新过。"""
    node.publish_status()
    payload = json.loads(node.pub_status.data[-1])
    assert payload["node"] == "policy"
    assert payload["liveness"] is True
    assert payload["readiness"] is True
    assert payload["state"] == "idle"
    assert payload["has_images"] is True

    # 图像停了：就绪必须变 false，把"相机没起/掉线"提前暴露出来
    node.img_t = {"front": 0.0, "wrist": 0.0}
    node.publish_status()
    assert json.loads(node.pub_status.data[-1])["readiness"] is False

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
