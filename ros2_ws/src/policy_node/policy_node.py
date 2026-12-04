#!/usr/bin/env python3
"""policy_node.py — 把 lerobot 的策略包成 ROS 2 节点。

职责：收到 /policy/run_once 的 goal 后自己驱动整个试次——每收到一条新的
/joint_states（sim 的一个渲染帧）就从队列里取一步动作发 /joint_commands，
队列快空时用缓存的最新观测推理一次补上。推理、时序、队列都在本节点内完成。

一个 goal 就是一个试次：策略不知道任务何时成功，由 orchestrator 根据
success_detector 的结论（或超时）cancel。Action 返回值只表示执行怎么收尾，
任务成败以 detector 为准。

换 ACT → SmolVLA 只改 policy_path 和 policy_type。

话题
  订阅  /camera/front/image_raw, /camera/wrist/image_raw
        /joint_states, /task/instruction
  发布  /joint_commands        (std_msgs/Float64MultiArray, 7 维)
        /policy/status         (std_msgs/String, JSON 心跳)
  动作  /policy/run_once       (alicia_interfaces/RunOnce)

时间基准：以帧为准，不以墙钟为准。一帧 = 一条 /joint_states = sim 的一次
渲染 = 1/30 秒仿真时间（sim_app 每帧走 2×1/60 物理步）。chunk 里每一步
代表一帧；推理回来时已经过了 k 帧，从第 k 步开始播。墙钟帧率会随负载在
13~30Hz 之间变，那只是仿真时间走得快慢，不改变「一帧一步」的语义——采集
数据也是按「相邻两帧 = state/action」记录的。

观测对齐：三路各缓存 5 帧，时间戳一律用 header.stamp（采集时刻，不是收到
时刻）。推理时以最新图像为锚，找关节状态里离它最近的一帧，两者相差不超过
一帧（33ms）就算同一时刻；找不到就跳过这次请求，下一拍再要。

前置：本文件不需要 colcon，直接 python3 跑。
      checkpoint 目录里必须有 lerobot 自己的 config.json 和 stats。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque

import numpy as np
import rclpy
import torch
from alicia_interfaces.action import RunOnce
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String

ACTION_DIM = 7

# 控制循环参数。节拍以「帧」为单位：一帧 = 一条 /joint_states = 一次 sim 渲染
# = 1/30 秒仿真时间。墙钟帧率随负载在 13~30Hz 之间变，只影响慢放快放，不改变
# 「一帧一步」的语义。
DT = 1.0 / 30.0            # 仿真帧时长（watchdog 定时器的检查周期）
REQUEST_TIMEOUT = 0.5      # 推理请求多久没回应算丢（墙钟，防推理卡死）
REQUEST_LEAD_FRAMES = 8    # 队列剩多少帧时提前要下一段，覆盖推理延迟
HOLD_FRAMES = 15           # 队列空后最多保持最后一个动作多少帧，超过就停发
WATCHDOG_S = 0.5           # 多久没有新帧就告警（sim 卡死或桥接断流）
# 夹爪开/合二值化阈值：数据集的 action 记的是「下一帧实际到达的位置」，
# 闭合时被方块挡住记成 ~0.48 而不是专家的 0.0。直接下发这个位置只是贴住
# 方块、没有夹持力，抬升时会滑落。低于阈值的闭合统一还原成 0.0（夹紧）。
GRIPPER_CLOSE_THRESHOLD = 0.7

# 按类型拿策略类。加新模型只改这张表，不动别的代码。
_POLICY_CLASSES = {
    "act": ("lerobot.policies.act.modeling_act", "ACTPolicy"),
    "smolvla": ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
    "pi0": ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
}


def _policy_class(policy_type: str):
    import importlib

    mod, cls = _POLICY_CLASSES.get(policy_type, (None, None))
    if mod is None:
        raise ValueError(f"不支持的 policy_type={policy_type}，可选：{list(_POLICY_CLASSES)}")
    return getattr(importlib.import_module(mod), cls)


def _img_to_numpy(msg: Image) -> np.ndarray:
    """sensor_msgs/Image → HWC uint8。不用 cv_bridge，省掉一套 OpenCV。"""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ("rgb8", "bgr8"):
        img = buf.reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            img = img[:, :, ::-1]
    elif msg.encoding in ("mono8", "8UC1"):
        img = np.repeat(buf.reshape(msg.height, msg.width, 1), 3, axis=2)
    else:
        raise ValueError(f"不支持的图像编码：{msg.encoding}")
    return np.ascontiguousarray(img)


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        cb = ReentrantCallbackGroup()      # 推理期间不能把订阅堵死

        # ---- 参数 ----------------------------------------------------------
        self.declare_parameter("policy_path", "")
        self.declare_parameter("policy_type", "act")        # act | smolvla
        self.declare_parameter("device", "cuda")
        self.declare_parameter("front_key", "observation.images.front")
        self.declare_parameter("wrist_key", "observation.images.wrist")
        self.declare_parameter("state_key", "observation.state")
        self.declare_parameter("max_obs_age_s", 0.25)       # 对齐后整体太旧就不推理
        self.declare_parameter("align_tol_s", 1.0 / 30.0)   # 三路之间允许的时间差：一帧
        self.declare_parameter("buffer_len", 5)             # 每路缓存几帧
        self.declare_parameter("warmup", True)
        # 两路图像超过这么久没更新就算相机没就绪：readiness 会变 false，
        # orchestrator 开跑前就能发现"相机没起/掉线"，不用等试次超时。
        self.declare_parameter("img_stale_s", 0.5)

        p = self.get_parameter
        self.policy_path = p("policy_path").value
        self.policy_type = p("policy_type").value
        self.device = p("device").value
        self.front_key = p("front_key").value
        self.wrist_key = p("wrist_key").value
        self.state_key = p("state_key").value
        self.max_obs_age = float(p("max_obs_age_s").value)
        self.align_tol = float(p("align_tol_s").value)
        self.buffer_len = int(p("buffer_len").value)
        self.img_stale = float(p("img_stale_s").value)
        if not self.policy_path:
            raise ValueError("必须指定 policy_path")

        # ---- 观测缓存 ------------------------------------------------------
        # 每路保留最近 buffer_len 帧，存 (stamp, 数据)。stamp 来自 header.stamp，
        # 是采集时刻；用收到时刻对齐会把 USB 传输和调度的抖动算进观测里。
        self.lock = threading.Lock()
        self.front_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.buffer_len)
        self.wrist_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.buffer_len)
        self.state_buf: deque[tuple[float, list[float], int]] = deque(
            maxlen=self.buffer_len
        )
        self.instruction = ""
        self._stamp_warned = False

        # ---- 相机健康统计 --------------------------------------------------
        # 两路各自的最近一帧时刻、累计帧数和 5Hz 窗口估算的帧率。policy 本来
        # 就在收图像，顺手统计比再起一个"订阅图像只为数帧"的节点省一份带宽。
        self.img_t = {"front": 0.0, "wrist": 0.0}
        self.img_count = {"front": 0, "wrist": 0}
        self.fps = {"front": 0.0, "wrist": 0.0}
        self._fps_t = time.monotonic()
        self._fps_prev = {"front": 0, "wrist": 0}

        # ---- 模型 ----------------------------------------------------------
        self._load_policy()
        if bool(p("warmup").value):
            self._warmup()

        # ---- ROS 接口 ------------------------------------------------------
        # 图像 best_effort：丢一帧无所谓，reliable 会在拥塞时把相机节点堵住
        qos_img = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.buffer_len,
        )
        # 关节状态 reliable：小消息，丢不起
        qos_state = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=self.buffer_len,
        )
        # 任务指令：transient_local（相当于 latched），后启动的节点也能拿到最后一条。
        # 发布方也必须用同样的 durability，否则匹配不上。
        qos_task = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.sub_front = self.create_subscription(
            Image, "/camera/front/image_raw", lambda m: self._on_image(m, "front"), qos_img,
            callback_group=cb,
        )
        self.sub_wrist = self.create_subscription(
            Image, "/camera/wrist/image_raw", lambda m: self._on_image(m, "wrist"), qos_img,
            callback_group=cb,
        )
        self.sub_state = self.create_subscription(
            JointState, "/joint_states", self._on_state, qos_state, callback_group=cb
        )
        self.sub_task = self.create_subscription(
            String, "/task/instruction", self._on_task, qos_task, callback_group=cb
        )

        # ---- 执行接口 ------------------------------------------------------
        # 一个试次一个 goal：策略拿到 goal 就开始按帧发动作，直到 orchestrator
        # 在 detector 给出结论后 cancel。
        self.running = False
        self._goal_active = False
        self.queue: deque[list[float]] = deque()
        self.last_action = None
        self.hold_frames = 0            # 队列空着、连续保持了多少帧
        self.frame_seq = 0              # 每收到一条 /joint_states +1，就是 sim 的帧号
        self.frame_t = 0.0              # 最近一帧的到达时刻（墙钟），给 watchdog 用
        self.in_flight = False
        self.in_flight_since = 0.0
        self.pub_cmd = self.create_publisher(Float64MultiArray, "/joint_commands", 10)
        self.ac_server = ActionServer(
            self,
            RunOnce,
            "/policy/run_once",
            execute_callback=self._on_run_execute,
            goal_callback=self._on_run_goal,
            cancel_callback=self._on_run_cancel,
            callback_group=cb,
        )
        self.create_timer(DT, self._control_tick, callback_group=cb)

        # ---- 状态 ----------------------------------------------------------
        # 5Hz 心跳：orchestrator 的 wait_ready 靠 liveness/readiness 判断能不能
        # 开跑，字段和 /sim/status、/detector/status 保持一致。
        self.state = "idle"          # idle / running / error
        # 状态用 TRANSIENT_LOCAL：orchestrator 可能晚于本节点启动，用默认
        # VOLATILE 时订阅端拿不到已发布的历史消息，就绪检查会一直 no_status。
        self.pub_status = self.create_publisher(
            String,
            "/policy/status",
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )
        self.create_timer(0.2, self.publish_status, callback_group=cb)

        # ---- 推理线程 ------------------------------------------------------
        # 推理和订阅分离：一次 200ms 的推理不能把图像回调堵住
        self._req_event = threading.Event()
        self._stop = False
        self._worker = threading.Thread(target=self._infer_loop, daemon=True)
        self._worker.start()

        self.n_ok = 0
        self.n_skip = 0
        self.get_logger().info(
            f"policy_node 就绪：{self.policy_path}（{self.policy_type}，{self.device}），"
            f"chunk_size={self.chunk_size}"
        )

    # ------------------------------------------------------------------ 模型
    def _load_policy(self):
        """不走 lerobot.policies.factory：那个模块顶层 import gymnasium，
        而 gymnasium 是训练/环境依赖，推理镜像里不装。直接按类型取策略类和
        processor 管道，等价但少一堆依赖。
        """
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )

        policy_cls = _policy_class(self.policy_type)
        self.policy = policy_cls.from_pretrained(self.policy_path)
        self.policy.to(self.device)
        self.policy.eval()

        # 归一化统计在 checkpoint 的 policy_preprocessor.json /
        # policy_postprocessor.json 里（lerobot 0.3.4 的固定命名）。少一个文件就
        # 直接报错退出——不要静默跳过归一化，那会让策略输出整个错尺度。
        self.pre = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.policy_path,
            config_filename="policy_preprocessor.json",
            to_transition=batch_to_transition,
            to_output=transition_to_batch,
        )
        self.post = PolicyProcessorPipeline.from_pretrained(
            pretrained_model_name_or_path=self.policy_path,
            config_filename="policy_postprocessor.json",
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        )
        self.chunk_size = int(self.policy.config.chunk_size)

    def _warmup(self):
        """第一次推理慢好几倍（CUDA 上下文、kernel 编译），先跑一次假的。"""
        try:
            with torch.no_grad():
                zeros = self._dummy_batch()
                _ = self.policy.predict_action_chunk(zeros)
            self.get_logger().info("warmup 完成")
        except Exception as e:                       # noqa: BLE001
            self.get_logger().warn(f"warmup 失败（不影响运行，首次推理会慢）：{e}")

    def _dummy_batch(self):
        h, w = self._image_hw()
        batch = {
            self.front_key: torch.zeros(1, 3, h, w, device=self.device),
            self.wrist_key: torch.zeros(1, 3, h, w, device=self.device),
            self.state_key: torch.zeros(1, ACTION_DIM, device=self.device),
        }
        return self.pre(batch)

    def _image_hw(self):
        """从策略的图像输入特征里取 (H, W)。

        lerobot 的 `image_features` 值是 PolicyFeature dataclass（字段 `.shape`），
        不是元组；直接 `len(feat)` 会抛 "has no len()"。这个异常发生在每次推理
        取尺寸时，结果是一条动作都发不出去——warmup 里的失败只告警不退出，所以
        必须在这里取对。
        """
        feats = getattr(self.policy.config, "image_features", None) or {}
        for feat in feats.values():
            shape = getattr(feat, "shape", feat)
            if len(shape) == 3:
                return int(shape[1]), int(shape[2])
        return 720, 1280

    # ------------------------------------------------------------------ 回调
    def _stamp_of(self, msg) -> float:
        """header.stamp → 秒。没填就退回到到达时刻，并告警一次。"""
        st = msg.header.stamp
        t = float(st.sec) + float(st.nanosec) * 1e-9
        if t <= 0.0:
            if not self._stamp_warned:
                self._stamp_warned = True
                self.get_logger().warn(
                    "消息没有 header.stamp，退回用到达时刻对齐；"
                    "请让 camera_node / driver_node 填上采集时刻"
                )
            return time.time()
        return t

    def _on_image(self, msg: Image, which: str):
        try:
            img = _img_to_numpy(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        t = self._stamp_of(msg)
        with self.lock:
            if which == "front":
                self.front_buf.append((t, img))
            else:
                self.wrist_buf.append((t, img))
            self.img_t[which] = time.monotonic()
            self.img_count[which] += 1

    def _on_state(self, msg: JointState):
        """一条新的 /joint_states 就是 sim 前进了一帧，同时驱动控制。

        缓存这一帧给推理对齐用；如果试次在跑，再消费一步动作。帧率高低只决定
        仿真时间走得快慢，不改变「一帧一步」的语义——训练数据就是这么记的。
        """
        if len(msg.position) < ACTION_DIM:
            return
        t = self._stamp_of(msg)
        with self.lock:
            self.frame_seq += 1
            self.state_buf.append(
                (t, [float(v) for v in msg.position[:ACTION_DIM]], self.frame_seq)
            )
        self.frame_t = time.monotonic()
        if self.running:
            self._step_once()

    def _on_task(self, msg: String):
        with self.lock:
            self.instruction = msg.data

    def publish_status(self):
        """5Hz 发 /policy/status，供 orchestrator 就绪检查。

        liveness 恒 true：这条消息能发出来就说明节点活着。readiness 表示能不能
        接活——模型已加载、没进错误态，且两路图像都在 img_stale_s 内更新过。
        最后一条把"相机没起/掉线"提前暴露出来，否则试次只能跑满超时才失败。
        state 给 idle/running，fps_* / img_age_s 是真机上排查相机问题的第一手数据。
        """
        now = time.monotonic()
        with self.lock:
            dt = now - self._fps_t
            for name in ("front", "wrist"):
                if dt > 0:
                    self.fps[name] = (self.img_count[name] - self._fps_prev[name]) / dt
                self._fps_prev[name] = self.img_count[name]
            img_t = dict(self.img_t)
        self._fps_t = now

        ages = [now - t for t in img_t.values()]
        has_images = all(age <= self.img_stale for age in ages)
        payload = {
            "node": "policy",
            "liveness": True,
            "readiness": self.state != "error" and has_images,
            "state": self.state,
            "stamp": time.time(),
            "has_images": has_images,
            "fps_front": round(self.fps["front"], 1),
            "fps_wrist": round(self.fps["wrist"], 1),
            "img_age_s": round(min(max(ages), 999.0), 3),
        }
        self.pub_status.publish(String(data=json.dumps(payload)))

    # -------------------------------------------------------------- 执行接口
    def _on_run_goal(self, _goal_request) -> GoalResponse:
        """只接受单 goal：两个控制循环同时发 /joint_commands 会互相打架。"""
        if self._goal_active:
            self.get_logger().warn("已有策略试次在跑，拒绝新 goal")
            return GoalResponse.REJECT
        self._goal_active = True
        return GoalResponse.ACCEPT

    def _on_run_cancel(self, _goal_handle) -> CancelResponse:
        """取消一律接受：判定成功或到点后必须马上停，不接受就会多跑动作。"""
        self.running = False
        self.get_logger().info("收到取消请求，停止下发动作")
        return CancelResponse.ACCEPT

    def _on_run_execute(self, goal_handle):
        """执行一次策略试次，一直跑到被取消。

        策略自己不知道任务何时完成，所以这里不设内部终止条件：成功/超时由
        detector 判定、orchestrator 取消。取消被接受后本回调返回，Action 的
        结果是 CANCELED，但任务成败以 detector 为准。
        """
        t0 = time.monotonic()
        # 新试次清空上一条遗留的动作和计时，避免旧 chunk 在第一帧被执行
        self.queue.clear()
        self.last_action = None
        self.hold_frames = 0
        self.frame_t = time.monotonic()
        self.in_flight = False
        self.running = True
        self.state = "running"
        self.get_logger().info(f"策略试次开始 id={goal_handle.request.id}")
        try:
            while rclpy.ok() and self.running and not goal_handle.is_cancel_requested:
                time.sleep(0.02)
        finally:
            self.running = False
            self.state = "idle"
            self._goal_active = False
        canceled = goal_handle.is_cancel_requested
        if canceled:
            goal_handle.canceled()
        result = RunOnce.Result()
        result.success = False
        result.message = "canceled" if canceled else "stopped"
        result.duration_s = round(time.monotonic() - t0, 2)
        self.get_logger().info(
            f"策略试次结束 id={goal_handle.request.id}：{result.message}，{result.duration_s}s"
        )
        return result

    # -------------------------------------------------------------- 控制循环
    def _control_tick(self):
        """帧驱动下的看门狗：只告警，不下发动作。

        动作已经由 `_on_state` 按帧消费。这里留一个定时器是为了发现
        「试次在跑但好久没有新帧」的情况（sim 卡死、桥接断流），否则试次
        会静默拖到 orchestrator 超时，看不出原因。
        """
        if not self.running:
            return
        if time.monotonic() - self.frame_t > WATCHDOG_S:
            self.get_logger().warn(
                f"{WATCHDOG_S:.1f}s 没有新的 /joint_states，控制已停",
                throttle_duration_sec=1.0,
            )

    def _step_once(self):
        """消费一帧：有队列就发队首，队列空就保持上一条，保持太久停发。

        由 `_on_state` 每来一帧调用一次，所以队列长度天然就是「还能领先
        多少帧」。保持上限用帧数而不是秒数，和整个节拍保持同一单位。
        """
        with self.lock:
            action = self.queue.popleft() if self.queue else None
        if action is not None:
            self.last_action = action
            self.hold_frames = 0
            self._publish_cmd(action)
        elif self.last_action is not None and self.hold_frames < HOLD_FRAMES:
            self.hold_frames += 1
            self._publish_cmd(self.last_action)
        self._maybe_request()

    def _publish_cmd(self, action):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in action]
        self.pub_cmd.publish(msg)

    def _maybe_request(self):
        """按剩余帧数要 chunk，不按墙钟。

        推理延迟用帧衡量：队列剩不到 REQUEST_LEAD_FRAMES 帧就请求，保证新
        chunk 在当前段播完前到达。请求在飞的超时仍用墙钟，只用来发现推理
        卡死（它不该依赖仿真快慢）。
        """
        if self.in_flight:
            if time.monotonic() - self.in_flight_since > REQUEST_TIMEOUT:
                self.in_flight = False
                self.get_logger().warn("推理请求无回应", throttle_duration_sec=1.0)
            else:
                return
        if len(self.queue) <= REQUEST_LEAD_FRAMES:
            self._req_event.set()
            self.in_flight = True
            self.in_flight_since = time.monotonic()

    # ------------------------------------------------------------------ 推理
    def _infer_loop(self):
        while not self._stop:
            if not self._req_event.wait(timeout=0.1):
                continue
            self._req_event.clear()
            try:
                self._infer_once()
            except Exception as e:                   # noqa: BLE001
                self.get_logger().error(f"推理失败：{e}", throttle_duration_sec=2.0)

    def _infer_once(self):
        aligned = self._pick_aligned()
        if aligned is None:
            self._skip(
                f"{self.buffer_len} 帧里找不到相差 ≤ {self.align_tol * 1000:.0f}ms 的一组观测"
            )
            return
        obs_t, front, wrist, state, obs_seq = aligned
        # 记录推理开始时刻：obs_t 是观测采集时刻，和它一减就是观测滞后；
        # 加推理耗时才是这段 chunk 真正"已经过去"的时间。
        t0_mono = time.monotonic()
        t0_ros = self.get_clock().now().nanoseconds * 1e-9

        h, w = self._image_hw()
        batch = {
            self.front_key: _to_tensor(front, h, w, self.device),
            self.wrist_key: _to_tensor(wrist, h, w, self.device),
            self.state_key: torch.tensor([state], dtype=torch.float32, device=self.device),
        }

        with torch.no_grad():
            batch = self.pre(batch)
            actions = self.policy.predict_action_chunk(batch)   # [1, chunk, 7]
            actions = self.post(actions)

        chunk = actions[0].detach().to("cpu").numpy()
        if chunk.shape[1] != ACTION_DIM:
            # SmolVLA / π0 会 pad 到 32 维，必须切掉；切错一位动作就全乱
            chunk = chunk[:, :ACTION_DIM]
        if chunk.shape != (self.chunk_size, ACTION_DIM):
            self._skip(f"输出形状异常 {chunk.shape}，期望 ({self.chunk_size}, {ACTION_DIM})")
            return

        # 夹爪二值化：闭合（预测值低于阈值）下发 0.0 而不是「贴住物体」的位置，
        # 否则位置伺服没有位置误差，夹持力接近 0。示教里专家全程下发 0.0。
        chunk[:, 6] = np.where(chunk[:, 6] >= GRIPPER_CLOSE_THRESHOLD, 1.0, 0.0)

        # 直接装进控制队列，不经 DDS 转一圈。从哪一步开始消费由「已经过了
        # 几帧」决定，而不是过了几秒：
        #   k = 当前帧号 − 观测那一帧的帧号
        # 推理期间机器人按旧队列继续走，走掉几帧就从新 chunk 的第几步开始，
        # 否则会把已经过时的动作重放一遍。用帧号也天然兼容 sim 帧率变化。
        infer_s = time.monotonic() - t0_mono
        obs_age = t0_ros - obs_t
        k = max(0, min(self.frame_seq - obs_seq, self.chunk_size))
        with self.lock:
            dropped = len(self.queue)
            self.queue = deque(row.astype(float).tolist() for row in chunk[k:])
        self.hold_frames = 0
        self.in_flight = False
        self.n_ok += 1
        # 评测一次只推理几次，每次都打：k、旧队列被丢弃多少、观测亮度、
        # 当前状态和即将执行的第一条动作。闭环出问题时这几项能直接定位。
        first = chunk[min(k, len(chunk) - 1)]
        self.get_logger().info(
            f"推理 #{self.n_ok}: k={k} 帧 丢弃旧队列={dropped} 新队列={len(self.queue)} "
            f"obs帧={obs_seq} 当前帧={self.frame_seq} "
            f"观测滞后={obs_age * 1000:.0f}ms 推理={infer_s * 1000:.0f}ms "
            f"front均值={float(front.mean()):.1f} "
            f"state={np.round(state, 3).tolist()} cmd={np.round(first, 3).tolist()}"
        )

    def _pick_aligned(self):
        """从三路缓存里挑一组时间对齐的观测。

        以图像为锚（图像最贵、也不能插值），从最新的一帧往前试，找到第一组
        关节状态离锚点不超过 align_tol 的组合。整体太旧（超过 max_obs_age）也算失败，
        那说明某一路已经断流了。

        返回 (obs_t, front, wrist, state, obs_frame_seq)：帧号用来算推理期间
        又过去了多少帧，从而决定新 chunk 从第几步开始播。
        """
        with self.lock:
            fronts = list(self.front_buf)
            wrists = list(self.wrist_buf)
            states = list(self.state_buf)

        if not fronts or not wrists or not states:
            return None

        now = time.time()
        for t_img, img in reversed(fronts):
            if now - t_img > self.max_obs_age:
                return None                      # 连最新的都过期了，别往前找了
            wrist_item = _closest(wrists, t_img, self.align_tol)
            state_item = _closest(states, t_img, self.align_tol)
            if wrist_item is not None and state_item is not None:
                return t_img, img, wrist_item[1], state_item[1], state_item[2]
        return None

    def _skip(self, why: str):
        self.n_skip += 1
        self.get_logger().warn(f"跳过推理：{why}", throttle_duration_sec=2.0)

    def shutdown(self):
        self._stop = True
        self._req_event.set()
        self._worker.join(timeout=2.0)


def _closest(buf, t_anchor: float, tol: float):
    """在 (stamp, ...) 缓存里找离 t_anchor 最近的一条，超出 tol 返回 None。

    返回整条记录而不是数据本身：关节缓存是 (stamp, 位置, 帧号)，调用方要
    拿帧号算「观测之后又过了几帧」。
    """
    best, best_d = None, 1e9
    for item in buf:
        d = abs(item[0] - t_anchor)
        if d < best_d:
            best, best_d = item, d
    return best if best_d <= tol else None


def _to_tensor(img: np.ndarray, h: int, w: int, device: str) -> torch.Tensor:
    """HWC uint8 → 1×3×H×W float32（0~1）。和 lerobot 训练时完全一致的格式。"""
    t = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    if t.shape[-2] != h or t.shape[-1] != w:
        t = torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
    return t.to(device)


def main():
    rclpy.init()
    node = PolicyNode()
    exe = MultiThreadedExecutor(num_threads=4)
    exe.add_node(node)
    try:
        exe.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
