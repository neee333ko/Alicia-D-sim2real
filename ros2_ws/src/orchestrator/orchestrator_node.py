#!/usr/bin/env python3
"""orchestrator_node.py — 整个流程的调度中心。

一个地方控制顺序：摆物体+复位 → 开窗 → 让专家动 → 等判定 → 关窗 → 记账。
录制和判定不归它管：两个节点订阅 /orch/trial 自己开窗收尾。

模式
  expert  仿真里用脚本专家批量生成数据（本期实现）
  eval    仿真里跑策略评测：/sim/place 摆方块并复位，策略动作驱动同一个 sim
  eval_real 真机跑策略评测：/arm/home 复位，方块人工摆放（/orch/continue），
            成功与否也由人打标（/orch/success | /orch/failure）

启动时会先 ping 各个必需服务，缺一个就退出，不会带病跑一整轮。（diff 测试：改动这一行）

启动时不会自动开跑，等外部调用 /orch/start；/orch/stop 跑完当前试次退出，/orch/abort 立即中断。

下游状态（liveness + readiness）
  每个被调度的节点自己发布状态，orchestrator 只订阅、不 ping：
    /sim/status  /expert/status  /recorder/status  /detector/status
  std_msgs/String，JSON，transient_local，keep_last 1：
    {"node": "recorder", "liveness": true, "readiness": true,
     "state": "idle", "stamp": 1699999999.0, "detail": ""}
  约定：状态变化时立刻发一次，其余时间周期发（建议 1Hz）；stamp 用 time.time()。
  orchestrator 在每个试次开始前检查四路：超过 status_timeout_s 没更新算失联，
  liveness 为 false 算失活，readiness 为 false 算没准备好，任何一项不过就跳过该试次。

试次边界（一对多事件，depth=10）
  /orch/trial  {"id": 7, "event": "begin"} / {"id": 7, "event": "end"}
  recorder 和 detector 都订阅它，各自开窗、自己收尾，orchestrator 不再逐个调用。
  recorder 由此承担一个义务：readiness 为 true 时必须能接住下一条 begin，
  收到 begin 后立刻切到 state="recording"，end 后回到 "idle" 并 flush。

    python3 orchestrator_node.py --ros-args -p mode:=expert -p dry_run:=true
    ros2 service call /orch/start std_srvs/srv/Trigger
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time

import rclpy
import yaml
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from alicia_interfaces.action import RunOnce
from alicia_interfaces.srv import Place, Setup


def build_eval_trials(task: dict, rng: random.Random) -> list[dict]:
    """把 eval 配置展开成有序的评测试次清单。

    stage0/1/2 各跑 trials_per_variant 次，位置在 spawn.cube.center 周围按
    该 stage 的半宽随机，朝向按该 stage 的 cube_yaw_deg 随机。stage0 半宽
    和朝向幅度都为 0，等价于固定位姿——这正是要复现的采集配置。

    输入：已解析的 task 字典、外部传入的 Random（便于评测复现和单测）。
    输出：试次列表，每项含 id / stage / x / y / z / yaw（弧度，与 /sim/place 对齐）。
    依赖：task.yaml 的 eval.variants、eval.trials_per_variant、spawn.*，无 ROS 依赖。
    """
    config = task.get("eval") or {}
    variants = int(config.get("variants", 0))
    per_variant = int(config.get("trials_per_variant", 0))
    if variants <= 0 or per_variant <= 0:
        raise ValueError("eval.variants 和 eval.trials_per_variant 必须大于 0")

    spawn = task["spawn"]
    cube = spawn["cube"]
    center_x, center_y, center_z = (float(v) for v in cube["center"])
    base_yaw = math.radians(float(cube.get("yaw_deg", 0.0)))
    randomization = spawn.get("randomization") or {}

    trials = []
    for index in range(variants):
        name = f"stage{index}"
        if name not in randomization:
            raise ValueError(f"eval 需要 {name} 的随机参数，task.yaml 里没有")
        stage = randomization[name]
        half_x = float(stage.get("cube_x", 0.0))
        half_y = float(stage.get("cube_y", 0.0))
        yaw_amp = math.radians(float(stage.get("cube_yaw_deg", 0.0)))
        for value in (half_x, half_y, yaw_amp):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} 的半宽/朝向幅度必须是非负有限值：{stage}")

        for _ in range(per_variant):
            trials.append(
                {
                    "id": len(trials) + 1,
                    "stage": name,
                    "x": center_x + (rng.uniform(-half_x, half_x) if half_x else 0.0),
                    "y": center_y + (rng.uniform(-half_y, half_y) if half_y else 0.0),
                    "z": center_z,
                    "yaw": base_yaw
                    + (rng.uniform(-yaw_amp, yaw_amp) if yaw_amp else 0.0),
                }
            )
    return trials


def build_real_trials(task: dict) -> list[dict]:
    """真机评测的试次清单：方块人工摆放，没有 stage 随机。

    位置只用于日志和记录（人摆的实际位置以视觉判定为准），次数取
    task.eval_real.trials，默认 1。

    输入：已解析的 task 字典。
    输出：试次列表，每项含 id/stage/x/y/z/yaw，与仿真试次字段一致。
    依赖：task.spawn.cube，无 ROS 依赖。
    """
    cfg = task.get("eval_real") or {}
    count = int(cfg.get("trials", 1))
    if count <= 0:
        raise ValueError("eval_real.trials 必须大于 0")
    cube = task["spawn"]["cube"]
    center = [float(v) for v in cube["center"]]
    yaw = math.radians(float(cube.get("yaw_deg", 0.0)))
    return [
        {
            "id": index + 1,
            "stage": "real",
            "x": center[0],
            "y": center[1],
            "z": center[2],
            "yaw": yaw,
        }
        for index in range(count)
    ]


class Orchestrator(Node):
    def __init__(self):
        super().__init__("orchestrator")

        self.declare_parameter("mode", "expert")
        self.declare_parameter("task_file", "/ws/task.yaml")
        self.declare_parameter("dry_run", False)
        self.declare_parameter("out_dir", "/ws/logs")
        self.declare_parameter("status_timeout_s", 3.0)
        self.declare_parameter("ready_wait_s", 3.0)
        # 真机评测：等复位的上限、等人工摆方块的上限、判定「停稳」的角度阈值
        self.declare_parameter("home_timeout_s", 30.0)
        self.declare_parameter("place_timeout_s", 600.0)
        self.declare_parameter("still_eps_rad", 0.01)

        p = self.get_parameter
        self.mode = p("mode").value
        self.task_file = p("task_file").value
        self.dry_run = bool(p("dry_run").value)
        self.out_dir = p("out_dir").value
        self.status_timeout = float(p("status_timeout_s").value)
        self.ready_wait = float(p("ready_wait_s").value)
        self.home_timeout = float(p("home_timeout_s").value)
        self.place_timeout = float(p("place_timeout_s").value)
        self.still_eps = float(p("still_eps_rad").value)

        if not os.path.isfile(self.task_file):
            raise FileNotFoundError(f"找不到任务文件：{self.task_file}")
        with open(self.task_file, encoding="utf-8") as f:
            self.task = yaml.safe_load(f)

        if self.mode not in ("expert", "eval", "eval_real"):
            self.get_logger().error(
                f"未知 mode={self.mode}，只支持 expert / eval / eval_real"
            )
            raise SystemExit(2)

        cfg = self.task.get("expert", {})
        self.count = int(cfg.get("count", 10))
        self.radius = float(cfg.get("radius_m", 0.03))
        self.rounds = int(cfg.get("rounds_per_position", 5))
        self.trial_timeout = float(cfg.get("trial_timeout_s", 20.0))
        self.cube_z = float(self.task["spawn"]["cube"]["center"][2])
        self.base = [float(v) for v in self.task["spawn"]["cube"]["center"][:2]]
        # 方块朝向随机幅度（弧度）：stage0.cube_yaw_deg 是 ± 幅度，0 表示不随机。
        # 每轮独立采样，专家按真值 yaw 转腕部对齐抓取。
        rand = (self.task.get("spawn") or {}).get("randomization", {})
        stage0 = rand.get("stage0", {})
        self.yaw_amp = math.radians(float(stage0.get("cube_yaw_deg", 0.0)))
        # 随机区半宽：stage0.cube_x/cube_y 是相对 spawn.cube.center 的半宽，
        # 缺省回落到 expert.radius_m；两者都为 0 即固定位姿。
        self.half_xy = (
            float(stage0.get("cube_x", self.radius)),
            float(stage0.get("cube_y", self.radius)),
        )
        self.rng = random.Random()
        if self.mode == "eval_real":
            # 真机没有自动判定，等人按成功/失败；给足观察时间
            real = self.task.get("eval_real") or {}
            self.trial_timeout = float(real.get("judge_timeout_s", 30.0))
        elif self.mode == "eval":
            # 判定器自己在 episode.timeout_s 后会给出失败结论；这里多留 5s 只做
            # 兜底，避免两边同时超时、谁先到不确定。
            episode = self.task.get("episode") or {}
            self.trial_timeout = float(episode.get("timeout_s", 15.0)) + 5.0

        self.abort = False
        self.busy = False
        self.state_lock = threading.Lock()
        self.running = False
        self.stop_requested = False
        self.run_thread: threading.Thread | None = None
        self.last_result: dict | None = None
        self.current_trial: int | None = None
        self.status_lock = threading.Lock()
        self.status: dict[str, dict] = {}
        self.result_event = threading.Event()

        cb = ReentrantCallbackGroup()

        # ---- 客户端（控制走服务） -------------------------------------------
        self.cli_setup = self.create_client(Setup, "/sim/setup", callback_group=cb)
        # 摆方块和机械臂复位是同一个"准备下一条试次"动作，合在这个服务里原子完成
        self.cli_place = self.create_client(Place, "/sim/place", callback_group=cb)
        # 真机没有 sim 服务，复位走 driver 的 /arm/home（非阻塞，靠 /joint_states 等停稳）
        self.cli_home = self.create_client(Trigger, "/arm/home", callback_group=cb)

        # 专家是长动作：要进度、要能取消，所以走 action 而不是服务
        self.ac_expert = ActionClient(self, RunOnce, "/expert/run_once", callback_group=cb)
        # 评测走策略 Action：一次试次一个 goal，取消即停。复用 RunOnce，区别是
        # 策略不会自己结束，由 orchestrator 根据判定/超时主动 cancel。
        self.ac_policy = ActionClient(self, RunOnce, "/policy/run_once", callback_group=cb)

        # ---- 反馈走话题 ------------------------------------------------------
        # 状态要能追上后启动的订阅者；事件要防止被连续的 begin/end 挤掉，所以深度不同。
        # 对方的 QoS 必须一致，否则不匹配、根本收不到。
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        events = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.pub_trial = self.create_publisher(String, "/orch/trial", events)
        self.create_subscription(String, "/orch/result", self.on_result, 10, callback_group=cb)

        # ---- 下游状态（订阅，不主动 ping） -----------------------------------
        # 采集盯 expert 且必须有 recorder（数据要落盘）；评测只看执行者和判定器，
        # recorder 可选——不做录像时不该因为缺它而判整轮未就绪。
        # 真机没有 sim_app，也没有自动判定（人打标），只看 policy 一路。
        if self.mode == "eval":
            self.status_order = ("sim", "detector", "policy")
        elif self.mode == "eval_real":
            self.status_order = ("driver", "policy")
        else:
            self.status_order = ("sim", "expert", "recorder", "detector")
        for name in self.status_order:
            self.create_subscription(
                String,
                f"/{name}/status",
                lambda msg, n=name: self.on_status(n, msg),
                latched,
                callback_group=cb,
            )
            self.status[name] = {}

        self.create_service(Trigger, "/orch/start", self.on_start, callback_group=cb)
        self.create_service(Trigger, "/orch/stop", self.on_stop, callback_group=cb)
        self.create_service(Trigger, "/orch/abort", self.on_abort, callback_group=cb)

        # ---- 真机专用 --------------------------------------------------------
        # 复位是异步长动作，orchestrator 靠 /joint_states 判断它停稳了没有。
        self.js_lock = threading.Lock()
        self.joint_state = None
        self.joint_state_t = 0.0
        self.continue_event = threading.Event()
        self.judge_event = threading.Event()
        self.judge_ok = False
        if self.mode == "eval_real":
            self.create_subscription(
                JointState, "/joint_states", self.on_joint_state, 10, callback_group=cb
            )
            # 人工摆好方块后按一下：不复位、不重排，只是放行当前试次
            self.create_service(Trigger, "/orch/continue", self.on_continue, callback_group=cb)
            # 真机没有自动判定：人看结果，按「成功」或「失败」结束当前试次
            self.create_service(
                Trigger, "/orch/success",
                lambda _q, r: self.on_judge(True, r), callback_group=cb,
            )
            self.create_service(
                Trigger, "/orch/failure",
                lambda _q, r: self.on_judge(False, r), callback_group=cb,
            )

        self.required = {} if self.mode == "eval_real" else {
            "sim.setup": self.cli_setup,
            "sim.place": self.cli_place,
        }

    # ---------------------------------------------------------------- 回调
    def on_expert_feedback(self, msg):
        """专家进度回调。只做限流日志，进度不参与调度决策。"""
        fb = msg.feedback
        self.get_logger().info(
            f"专家进度 {fb.phase} {fb.progress * 100:.0f}%",
            throttle_duration_sec=2.0,
        )

    def on_status(self, node_name: str, msg: String):
        """收下一路下游状态。

        node 以话题名为准，不信消息里的 node 字段——发布方写错名字不该让状态串到别人身上。
        """
        try:
            data = json.loads(msg.data)
        except ValueError:
            self.get_logger().error(
                f"/{node_name}/status 解析失败：{msg.data}", throttle_duration_sec=5.0
            )
            return
        data["node"] = node_name
        with self.status_lock:
            self.status[node_name] = data

    def on_result(self, msg: String):
        """只接受当前试次的结论。

        判定是异步的：某个试次超时后，detector 才发出的旧结论如果被收下，
        会把下一个试次的 result_event 叫醒，结论就张冠李戴了。
        """
        try:
            data = json.loads(msg.data)
        except ValueError:
            data = {"success": False, "reason": "bad_json"}
        if data.get("id") != self.current_trial:
            self.get_logger().warn(
                f"丢弃非当前试次的结论：id={data.get('id')}，当前 {self.current_trial}",
                throttle_duration_sec=2.0,
            )
            return
        self.last_result = data
        self.result_event.set()

    def on_joint_state(self, msg: JointState):
        """缓存最新关节角，真机复位时用它判断机械臂停稳了没有。"""
        if len(msg.position) < 6:
            return
        with self.js_lock:
            self.joint_state = [float(v) for v in msg.position[:6]]
            self.joint_state_t = time.monotonic()

    def on_continue(self, _req, resp):
        """人工确认：方块已摆好，放行当前试次。只在 eval_real 用。"""
        if self.mode != "eval_real":
            resp.success = False
            resp.message = "只有 eval_real 模式需要 continue"
            return resp
        self.continue_event.set()
        resp.success = True
        resp.message = "continue"
        self.get_logger().info("收到人工确认，开始当前试次")
        return resp

    def on_judge(self, ok: bool, resp):
        """人工判定：/orch/success 或 /orch/failure。只在 eval_real 用。"""
        if self.mode != "eval_real":
            resp.success = False
            resp.message = "只有 eval_real 模式需要人工判定"
            return resp
        self.judge_ok = ok
        self.judge_event.set()
        resp.success = True
        resp.message = "success" if ok else "failure"
        self.get_logger().info(f"收到人工判定：{'成功' if ok else '失败'}")
        return resp

    def on_start(self, _req, resp):
        """开始一轮编排。已经在跑就拒绝，避免两个线程同时驱动同一批服务。"""
        with self.state_lock:
            if self.running:
                resp.success = False
                resp.message = "已经在运行，先 /orch/stop 或 /orch/abort"
                return resp
            self.running = True
            self.abort = False
            self.stop_requested = False
            target = self.run if self.mode == "expert" else self._run_eval
            self.run_thread = threading.Thread(target=target, daemon=True)
        self.run_thread.start()
        self.get_logger().info("收到开始请求，编排线程已启动")
        resp.success = True
        resp.message = "started"
        return resp

    def on_stop(self, _req, resp):
        """优雅停止：只置标志，让循环跑完当前试次后自己退出。

        不打断正在等判定的试次，所以不会留下半截 episode；汇总照常写出。
        """
        with self.state_lock:
            if not self.running:
                resp.success = False
                resp.message = "没有在运行"
                return resp
            self.stop_requested = True
        self.get_logger().warn("收到停止请求：当前试次跑完后退出")
        resp.success = True
        resp.message = "stopping after current trial"
        return resp

    def on_abort(self, _req, resp):
        """立即中止：置标志并唤醒等判定的线程，不等当前试次跑完。"""
        with self.state_lock:
            if not self.running:
                resp.success = False
                resp.message = "没有在运行"
                return resp
            self.abort = True
        # run_trial 可能正卡在 result_event.wait 上，不唤醒就要等到 trial_timeout
        self.result_event.set()
        self.get_logger().warn("收到中止请求：当前试次作废")
        resp.success = True
        resp.message = "abort requested"
        return resp

    # ---------------------------------------------------------------- 状态检查
    def check_ready(self) -> list[str]:
        """返回没就绪的节点及原因；空列表表示可以开跑。

        失联、失活、没准备好是三种不同故障，分开报，别都归成"没状态"。
        """
        if self.dry_run:
            return []
        now = time.time()
        with self.status_lock:
            snapshot = {k: dict(v) for k, v in self.status.items()}
        problems = []
        for name in self.status_order:
            st = snapshot.get(name) or {}
            if not st:
                problems.append(f"{name}: no_status")
                continue
            age = now - float(st.get("stamp", 0.0))
            if age > self.status_timeout:
                problems.append(f"{name}: stale {age:.1f}s")
            elif not st.get("liveness", False):
                problems.append(f"{name}: not alive")
            elif not st.get("readiness", False):
                problems.append(f"{name}: not ready ({st.get('state', '?')})")
        return problems

    def wait_ready(self, timeout: float) -> list[str]:
        """等到所有下游就绪，返回仍未就绪的原因；空列表表示可以开跑。

        等状态而不是 sleep：recorder 收到 end 后要关文件，耗时不确定，
        固定等待要么不够、要么白等。abort 时不空等，立刻返回。
        """
        deadline = time.monotonic() + timeout
        while True:
            problems = self.check_ready()
            if not problems or self.abort or time.monotonic() >= deadline:
                return problems
            time.sleep(0.05)

    # ---------------------------------------------------------------- 前置检查
    def check_nodes(self) -> bool:
        """确认依赖的节点都在。缺一个就退出，不要带着半个系统跑 200 条。

        服务走 wait_for_service，action 走 wait_for_server，两者是两套发现机制，
        漏掉后者会出现"服务都在但专家根本没启动"的情况。
        """
        missing = []
        for name, cli in self.required.items():
            if not cli.wait_for_service(timeout_sec=2.0):
                missing.append(name)
        action_name = "policy.run_once" if self.mode in ("eval", "eval_real") else "expert.run_once"
        action_client = self.ac_policy if self.mode in ("eval", "eval_real") else self.ac_expert
        if not action_client.wait_for_server(timeout_sec=2.0):
            missing.append(action_name)
        if missing:
            if self.dry_run:
                self.get_logger().warn(f"dry_run：缺少 {missing}，用空操作代替")
                return True
            self.get_logger().error(f"缺少必需服务/动作：{missing}，中止")
            return False
        self.get_logger().info(f"前置检查通过：{list(self.required) + [action_name]}")
        return True

    # ---------------------------------------------------------------- 服务调用
    def _wait_future(self, fut, timeout: float) -> bool:
        """等一个 future 完成。超时或收到 abort 都返回 False。

        用轮询而不是阻塞 wait，/orch/abort 才能立刻生效；
        abort 之后调用方负责善后（服务没法取消，action 要发 cancel）。
        """
        deadline = time.monotonic() + timeout
        while not fut.done():
            if self.abort:
                return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def call(self, cli, name: str, req=None, timeout: float = 10.0) -> bool:
        """同步调用一个服务。req 为空时按 Trigger 发空请求。

        返回 True 表示服务端已经完成动作，不是"命令已接收"。
        等待期间会响应 abort：置位后立刻放弃等待并返回 False；但 ROS 超时/放弃
        都不会取消服务端执行，那边可能还在动，所以调用方要按"状态未知"处理。
        """
        if self.dry_run and not cli.service_is_ready():
            self.get_logger().info(f"[dry_run] {name}")
            return True
        if req is None:
            # 按客户端自己的类型造空请求：Trigger 只是本项目里 reset 的那种，
            # 写死成 Trigger 的话，给 Place 客户端发请求会直接 TypeError
            req = cli.srv_type.Request()
        fut = cli.call_async(req)
        deadline = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < deadline:
            if self.abort:
                self.get_logger().warn(f"{name} 等待中被中止，服务端可能仍在执行")
                return False
            time.sleep(0.01)
        if not fut.done():
            self.get_logger().error(f"{name} 超时（{timeout:.1f}s）")
            return False
        res = fut.result()
        if not res.success:
            self.get_logger().warn(f"{name} 返回失败：{res.message}")
        return bool(res.success)

    def run_expert(self, idx: int, timeout: float = 60.0) -> bool:
        """让专家跑一次，返回它是否成功完成。

        用 action 的意义在这里：abort 时能真的 cancel goal，而不是丢下它继续动。
        """
        if self.dry_run and not self.ac_expert.server_is_ready():
            self.get_logger().info(f"[dry_run] expert.run_once id={idx}")
            return True

        goal = RunOnce.Goal()
        goal.id = idx
        send_fut = self.ac_expert.send_goal_async(goal, feedback_callback=self.on_expert_feedback)
        if not self._wait_future(send_fut, 5.0):
            self.get_logger().error(f"试次 {idx} 专家 goal 发送失败（abort={self.abort}）")
            return False

        goal_handle = send_fut.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error(f"试次 {idx} 专家拒绝了 goal")
            return False

        result_fut = goal_handle.get_result_async()
        if not self._wait_future(result_fut, timeout):
            why = "被中止" if self.abort else f"超过 {timeout:.0f}s"
            self.get_logger().warn(f"试次 {idx} 专家未完成（{why}），发送 cancel")
            # cancel 是协作式的，服务端不响应也拦不住，所以只等 2s 就放过
            self._wait_future(goal_handle.cancel_goal_async(), 2.0)
            return False

        res = result_fut.result().result
        if not res.success:
            self.get_logger().warn(f"试次 {idx} 专家失败：{res.message}")
        return bool(res.success)

    # ---------------------------------------------------------------- 主循环
    def run(self):
        try:
            if not self.check_nodes():
                return 1

            # 一轮只做一次场景初始化：杯子在本轮内不动，不需要每试次同步
            cup = [float(v) for v in self.task["spawn"]["cup"]["center"]]
            if not self.call(
                self.cli_setup,
                "sim.setup",
                Setup.Request(cup_x=cup[0], cup_y=cup[1], cup_z=cup[2]),
                timeout=5.0,
            ):
                self.get_logger().error("场景初始化失败，本轮不跑")
                return 1

            os.makedirs(self.out_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            summary = {
                "mode": self.mode,
                "task": self.task.get("name"),
                "started": stamp,
                "count": self.count,
                "rounds_per_position": self.rounds,
                "trials": [],
            }

            total = self.count * self.rounds
            idx = 0
            for _ in range(self.count):
                x, y = self._sample_xy()
                for r in range(self.rounds):
                    if self.abort or self.stop_requested:
                        break
                    idx += 1
                    # 朝向按轮采样：同一位置多轮也能覆盖不同角度
                    yaw = self.yaw_amp * self.rng.uniform(-1.0, 1.0)
                    self.get_logger().info(
                        f"=== 试次 {idx}/{total}  位置 ({x:.3f}, {y:.3f}) "
                        f"朝向 {math.degrees(yaw):.1f}° 第 {r + 1} 轮"
                    )
                    trial = self.run_trial(idx, x, y, yaw)
                    summary["trials"].append(trial)
                    ok = sum(1 for t in summary["trials"] if t["success"])
                    self.get_logger().info(f"进度：{ok}/{len(summary['trials'])} 成功")
                if self.abort or self.stop_requested:
                    break

            summary["finished"] = time.strftime("%Y%m%d_%H%M%S")
            summary["success"] = sum(1 for t in summary["trials"] if t["success"])
            summary["aborted"] = self.abort
            path = os.path.join(self.out_dir, f"expert_run_{stamp}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            self.get_logger().info(
                f"结束：{summary['success']}/{len(summary['trials'])} 成功，明细 {path}"
            )
            return 0
        finally:
            # 无论正常跑完、被中止还是抛异常，都要放开 running，否则 /orch/start 再也起不来
            with self.state_lock:
                self.running = False
            self.get_logger().info("编排线程退出")

    def _run_eval(self):
        """评测主循环：按 stage0/1/2（仿真）或人工摆放（真机）跑试次并汇总。

        仿真：杯子在本轮内不动，开跑前同步一次；方块和机械臂由 /sim/place 每
        试次复位。真机：每试次先 /arm/home 复位，再等人工摆好方块并按 /orch/continue；
        成功与否等人工按 /orch/success 或 /orch/failure。
        两边共用同一套汇总逻辑：按变体统计成功率，再按 eval.accept 贴结论。
        """
        try:
            if not self.check_nodes():
                return 1

            if self.mode == "eval_real":
                trials = build_real_trials(self.task)
            else:
                trials = build_eval_trials(self.task, self.rng)
                cup = [float(v) for v in self.task["spawn"]["cup"]["center"]]
                if not self.call(
                    self.cli_setup,
                    "sim.setup",
                    Setup.Request(cup_x=cup[0], cup_y=cup[1], cup_z=cup[2]),
                    timeout=5.0,
                ):
                    self.get_logger().error("场景初始化失败，本轮不跑")
                    return 1

            os.makedirs(self.out_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            summary = {
                "mode": self.mode,
                "task": self.task.get("name"),
                "started": stamp,
                "trials": [],
                "variants": {},
            }

            results = []
            for trial in trials:
                if self.abort or self.stop_requested:
                    break
                if self.mode == "eval_real":
                    self.get_logger().info(
                        f"=== 真机评测 {trial['id']}/{len(trials)}（方块人工摆放）"
                    )
                    results.append(self.run_trial_real(trial))
                else:
                    self.get_logger().info(
                        f"=== 评测 {trial['id']}/{len(trials)} {trial['stage']} "
                        f"位置 ({trial['x']:.3f}, {trial['y']:.3f}) "
                        f"朝向 {math.degrees(trial['yaw']):.1f}°"
                    )
                    results.append(self.run_trial_eval(trial))
                ok = sum(1 for t in results if t["success"])
                self.get_logger().info(f"进度：{ok}/{len(results)} 成功")

            accept = (self.task.get("eval") or {}).get("accept") or {}
            too_easy = float(accept.get("too_easy", 1.0))
            too_hard = float(accept.get("too_hard", 0.0))
            variants = {}
            for name in sorted({t["stage"] for t in results}):
                group = [t for t in results if t["stage"] == name]
                good = sum(1 for t in group if t["success"])
                rate = good / len(group) if group else 0.0
                if rate > too_easy:
                    verdict = "too_easy"
                elif rate < too_hard:
                    verdict = "too_hard"
                else:
                    verdict = "usable"
                variants[name] = {
                    "trials": len(group),
                    "success": good,
                    "rate": round(rate, 4),
                    "verdict": verdict,
                }
                self.get_logger().info(
                    f"{name}: {good}/{len(group)} ({rate:.0%}) → {verdict}"
                )

            summary["trials"] = results
            summary["variants"] = variants
            summary["success"] = sum(1 for t in results if t["success"])
            summary["finished"] = time.strftime("%Y%m%d_%H%M%S")
            summary["aborted"] = self.abort
            path = os.path.join(self.out_dir, f"eval_run_{stamp}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            self.get_logger().info(
                f"评测结束：{summary['success']}/{len(results)} 成功，明细 {path}"
            )
            return 0
        finally:
            with self.state_lock:
                self.running = False
            self.get_logger().info("评测线程退出")

    def _sample_xy(self) -> tuple[float, float]:
        """在随机区内采一个方块平面位置。

        半宽都为 0（stage0）时直接返回中心：固定位姿是训练集的第一步，
        不能引入随机。否则在中心±半宽的矩形里均匀取点。
        """
        if self.half_xy == (0.0, 0.0):
            return self.base[0], self.base[1]
        hx, hy = self.half_xy
        return (
            self.base[0] + self.rng.uniform(-hx, hx),
            self.base[1] + self.rng.uniform(-hy, hy),
        )

    def _trial_msg(self, idx: int, event: str) -> String:
        """构造试次边界事件：begin 表示开始判定/录制，end 表示本试次收尾。"""
        msg = String()
        msg.data = json.dumps({"id": idx, "event": event})
        return msg

    def run_trial(self, idx: int, x: float, y: float, yaw: float = 0.0) -> dict:
        t0 = time.monotonic()
        trial = {
            "id": idx,
            "x": round(x, 4),
            "y": round(y, 4),
            "yaw_deg": round(math.degrees(yaw), 2),
            "success": False,
            "reason": "",
        }

        # 0. 开跑前确认下游都活着且就绪。放在最前面：此时还没有任何副作用，
        #    跳过试次不会留下半截 episode，也不会把脏数据算进统计。
        #    上一个试次的 end 之后 recorder 还要收尾，所以这里等状态而不是固定 sleep。
        problems = self.wait_ready(self.ready_wait)
        if problems:
            trial["reason"] = "not_ready: " + "; ".join(problems)
            self.get_logger().warn(f"试次 {idx} 跳过：{trial['reason']}")
            return trial

        # 1. 摆方块 + 复位机械臂。合成一个服务是为了原子性：拆开会留下
        #    "方块已摆好但机械臂没回零位"的中间态，失败时还要单独善后。
        #    返回 true 表示两者都已完成，不用再额外等待。
        if not self.call(
            self.cli_place,
            "sim.place",
            Place.Request(x=x, y=y, z=self.cube_z, yaw=yaw),
            timeout=10.0,
        ):
            trial["reason"] = "place_failed"
            return trial

        # 2. 开窗 → 3. 专家
        #    先设 current_trial 再发 begin：detector 可能回得很快，id 对不上会被丢掉。
        #    录制由 recorder 自己订阅 begin/end 启停，不在这里调用。
        self.current_trial = idx
        self.result_event.clear()
        self.last_result = None
        self.pub_trial.publish(self._trial_msg(idx, "begin"))

        expert_ok = self.run_expert(idx, timeout=60.0)

        # 4. 等判定结论。专家没跑完就不等了：这时候判"有没有放进杯子"没有意义。
        got = self.result_event.wait(timeout=self.trial_timeout) if expert_ok else False
        if got and self.last_result is not None:
            trial["success"] = bool(self.last_result.get("success"))
            trial["reason"] = self.last_result.get("reason", "")
            trial["detector"] = self.last_result
        elif self.abort:
            trial["reason"] = "aborted"
        elif not expert_ok:
            trial["reason"] = "expert_failed"
        else:
            trial["reason"] = "no_result"

        # 5. 关窗。recorder 收到 end 自己 flush/close；它出了问题，下一个试次的
        #    check_ready 会发现（readiness 不再是 idle），不需要在这里同步等。
        self.pub_trial.publish(self._trial_msg(idx, "end"))
        trial["duration_s"] = round(time.monotonic() - t0, 2)
        return trial

    def run_trial_eval(self, trial: dict) -> dict:
        """仿真试次：等下游就绪 → /sim/place 摆方块并复位 → 交给 _drive_trial。

        入参是 build_eval_trials 产出的试次（含 stage/x/y/z/yaw），原地补
        success/reason/detector/duration_s 后返回。
        """
        idx = trial["id"]
        t0 = time.monotonic()
        trial.setdefault("success", False)
        trial.setdefault("reason", "")

        # 0. 开跑前确认下游都活着，理由同 run_trial：此刻还没有副作用
        problems = self.wait_ready(self.ready_wait)
        if problems:
            trial["reason"] = "not_ready: " + "; ".join(problems)
            self.get_logger().warn(f"试次 {idx} 跳过：{trial['reason']}")
            return trial

        # 1. 摆方块 + 复位机械臂：两者都完成服务才返回 true
        if not self.call(
            self.cli_place,
            "sim.place",
            Place.Request(x=trial["x"], y=trial["y"], z=trial["z"], yaw=trial["yaw"]),
            timeout=10.0,
        ):
            trial["reason"] = "place_failed"
            return trial

        # 2. 之后的开窗/发动作/等结论两边（仿真、真机）完全一样
        return self._drive_trial(trial, t0)

    def run_trial_real(self, trial: dict) -> dict:
        """真机试次：复位 → 等人工摆方块 → 交给策略，后续与仿真共用。

        真机没有 /sim/place：方块由人摆、杯子被视为不动。复位走 /arm/home，
        该服务非阻塞，所以这里靠 /joint_states 判断机械臂是否停稳。
        """
        idx = trial["id"]
        trial.setdefault("success", False)
        trial.setdefault("reason", "")

        problems = self.wait_ready(self.ready_wait)
        if problems:
            trial["reason"] = "not_ready: " + "; ".join(problems)
            self.get_logger().warn(f"试次 {idx} 跳过：{trial['reason']}")
            return trial

        if not self.call(self.cli_home, "arm.home", timeout=10.0):
            trial["reason"] = "home_failed"
            return trial
        if not self._wait_home(self.home_timeout):
            trial["reason"] = "aborted" if self.abort else "home_timeout"
            return trial
        if not self._wait_place(self.place_timeout):
            trial["reason"] = "aborted" if self.abort else "place_timeout"
            return trial

        return self._drive_trial(trial, time.monotonic())

    def _wait_home(self, timeout: float) -> bool:
        """等复位动作结束：一段时间内关节角变化小于 still_eps_rad 即认为停稳。

        不比对目标角度：reset_pose 是相对路径，orchestrator 容器里不一定能解析到
        同一个文件；「动完了」这个判据与路径无关，也不会因为标定值微调而误判。
        """
        time.sleep(0.5)                 # 给 driver 一两个周期真正开始动
        deadline = time.monotonic() + timeout
        last = None
        still_since = None
        while time.monotonic() < deadline:
            if self.abort:
                return False
            with self.js_lock:
                q = list(self.joint_state) if self.joint_state is not None else None
            if q is not None:
                moved = (
                    max(abs(a - b) for a, b in zip(q, last)) if last is not None else float("inf")
                )
                if moved < self.still_eps:
                    if still_since is None:
                        still_since = time.monotonic()
                    elif time.monotonic() - still_since > 0.8:
                        self.get_logger().info("机械臂已停稳")
                        return True
                else:
                    still_since = None
                last = q
            time.sleep(0.1)
        return False

    def _wait_place(self, timeout: float) -> bool:
        """等人工摆好方块并调用 /orch/continue。

        真机上"摆好"没有可靠的外部信号，与其猜，不如让人确认：这比等图像稳定
        更不容易误判（手伸进视野时图像也会"稳定"）。
        """
        self.get_logger().info(
            "机械臂已复位：请把方块摆到杯口下方，摆好后执行 "
            "ros2 service call /orch/continue std_srvs/srv/Trigger"
        )
        self.continue_event.clear()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.abort or self.stop_requested:
                return False
            if self.continue_event.wait(timeout=0.1):
                return True
        return False

    def _drive_trial(self, trial: dict, t0: float) -> dict:
        """开窗 → 发策略 Action → 等判定/超时/中止 → 停策略 → 关窗。

        仿真和真机共用这一段：区别只在开跑前怎么准备（摆位 vs 人工摆放）。

        和专家试次的根本区别：专家跑完固定序列会自己结束，策略不会。所以这里
        不能"先等 action 结束、再等判定"，必须同时盯三件事——结论事件（仿真
        等 detector 的 /orch/result，真机等人按 /orch/success|failure）、策略
        Action 自己异常结束、试次超时/中止。任何一件发生就先停策略，确认停住
        之后才关窗。

        任务成败只看结论：成功之后我们主动 cancel，Action 结果是 CANCELED
        属于正常收尾，不能当成失败。
        """
        idx = trial["id"]

        # 结论来源：仿真等 detector 的 /orch/result，真机等人按 /orch/success|failure
        verdict = self.judge_event if self.mode == "eval_real" else self.result_event

        # 1. 开窗。先设 current_trial 再发 begin：detector 可能回得很快，
        #    结论里的 id 对不上会被直接丢掉。
        self.current_trial = idx
        self.result_event.clear()
        self.judge_event.clear()
        self.last_result = None
        if self.mode == "eval_real":
            self.get_logger().info(
                "试次进行中：看到结果后执行 ros2 service call /orch/success "
                "或 /orch/failure（std_srvs/srv/Trigger）"
            )
        self.pub_trial.publish(self._trial_msg(idx, "begin"))

        # 2. 异步发策略 goal。策略一直跑到被取消，所以不能像专家那样阻塞等结果。
        goal = RunOnce.Goal()
        goal.id = idx
        send_fut = self.ac_policy.send_goal_async(goal)
        handle = send_fut.result() if self._wait_future(send_fut, 5.0) else None
        if handle is None or not handle.accepted:
            self.pub_trial.publish(self._trial_msg(idx, "end"))
            trial["reason"] = "policy_not_started"
            trial["duration_s"] = round(time.monotonic() - t0, 2)
            return trial
        result_fut = handle.get_result_async()

        # 3. 同时等判定 / 策略异常结束 / 超时 / 中止，谁先到算谁
        deadline = time.monotonic() + self.trial_timeout
        while time.monotonic() < deadline:
            if verdict.wait(timeout=0.05):
                break
            if self.abort or result_fut.done():
                break

        if self.mode == "eval_real" and self.judge_event.is_set():
            trial["success"] = bool(self.judge_ok)
            trial["reason"] = "human_success" if self.judge_ok else "human_failure"
        elif self.result_event.is_set() and self.last_result is not None:
            trial["success"] = bool(self.last_result.get("success"))
            trial["reason"] = self.last_result.get("reason", "")
            trial["detector"] = self.last_result
        elif self.abort:
            trial["reason"] = "aborted"
        elif result_fut.done():
            # 策略没等到判定就退出了（推理报错、观测断流、执行层异常）
            res = result_fut.result().result
            message = getattr(res, "message", "") or "no message"
            trial["reason"] = f"policy_stopped: {message}"
        else:
            trial["reason"] = "timeout"

        # 4. 停策略并等它真的停完。取消被接受不等于执行循环退出：必须等 Action
        #    返回 CANCELED（result_fut 完成）。停不下来就置 abort，下一轮不做
        #    复位——机械臂还在动的时候复位是危险的。
        if not result_fut.done():
            handle.cancel_goal_async()
            if not self._wait_future(result_fut, 5.0):
                trial["reason"] += "; policy_stop_unconfirmed"
                self.get_logger().error(f"试次 {idx} 策略停不下来，中止后续试次")
                self.abort = True

        self.pub_trial.publish(self._trial_msg(idx, "end"))
        trial["duration_s"] = round(time.monotonic() - t0, 2)
        return trial


def main():
    rclpy.init()
    node = Orchestrator()

    # 编排循环在主线程跑，rclpy 在后台线程转，这样服务调用可以用阻塞式写法而不会死锁
    exe = MultiThreadedExecutor(num_threads=4)
    exe.add_node(node)
    spin_thread = threading.Thread(target=exe.spin, daemon=True)
    spin_thread.start()

    code = 0
    try:
        # 不再自动开跑：等 /orch/start 触发，节点保持存活
        while rclpy.ok():
            time.sleep(0.2)
    except KeyboardInterrupt:
        # Ctrl-C 等同于 abort：打断当前试次，让编排线程自己收尾
        node.abort = True
        node.result_event.set()
        if node.run_thread is not None:
            node.run_thread.join(timeout=5.0)
        code = 130
    finally:
        exe.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
