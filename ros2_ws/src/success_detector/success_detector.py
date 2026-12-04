#!/usr/bin/env python3
"""success_detector.py — 仿真里判定一次试次是否成功。

这是飞轮的闸门：判定靠人按 y/n，一晚上只能跑几十次；自动判定后一晚上几百次。

只做仿真：判据用 /object/pose 的三维真值，杯口位置、杯口高度、方块边长都是
已知量，比单目图像准，也没有"悬在杯口上方还是在杯里"的歧义。真机评测由人
打标（orchestrator 的 eval_real 直接收人工结论），所以这里不做视觉。

判据（同时成立并保持 hold_s）：
  1. 方块中心到杯口中心的水平距离 <= 杯内径
  2. 方块整体低于杯口：中心 z + 半个边长 <= 杯口 z
  3. 最近 settle_s 秒内水平抖动小于 settle_m（停稳了）
  4. 夹爪已经张开到 open_min 以上（松手了）

话题
  订阅  /joint_states   JointState（只取夹爪开度，第 7 维）
        /object/pose    ObjectPose（仿真真值）
        /orch/trial     String（决定"什么时候判"，试次级）
  发布  /orch/result     String：**试次结论**，每个试次恰好一条，带 id。
        /detector/status  5Hz JSON（stamp/liveness/readiness/state）

语义约定：/orch/result 是唯一出口，一个试次一条。

本节点不提供任何服务：试次开始/结束是一对多事件（recorder 要录、detector 要判），
用话题广播，不用服务挨个调。

配置在 calib/detector.yaml，所有阈值都在那里，改完重启节点即可。

    python3 success_detector.py --ros-args -p config_file:=/calib/detector.yaml
"""

from __future__ import annotations

import json
import math
import os
import time

import rclpy
import yaml
from alicia_interfaces.msg import ObjectPose
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class SuccessDetector(Node):
    def __init__(self):
        super().__init__("success_detector")

        self.declare_parameter("config_file", "/calib/detector.yaml")
        cfg_path = self.get_parameter("config_file").value
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"找不到判定配置：{cfg_path}")
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        ep = self.cfg.get("episode", {})
        self.settle_s = float(ep.get("settle_s", 0.5))
        self.hold_s = float(ep.get("hold_s", 2.0))
        self.timeout_s = float(ep.get("timeout_s", 15.0))

        cup = self.cfg.get("cup", {})
        # 只从配置取杯内径：杯口位置、杯口高度、方块边长都来自 /object/pose
        self.cup_r_m = float(cup.get("radius_m", 0.028))

        cube = self.cfg.get("cube", {})
        self.settle_m = float(cube.get("settle_m", 0.002))

        grip = self.cfg.get("gripper", {})
        self.grip_open_min = float(grip.get("open_min", 0.8))

        # ---- 状态 ----------------------------------------------------------
        self.watching = False
        self.t_start = 0.0
        self.hold_since = None
        self.settle_hist = []          # (t, x, y)
        self.gripper = None
        self.cube_3d = None            # (x, y, z, t)，方块几何中心
        self.cube_edge = None          # 方块边长，判"整体低于杯口"要用
        self.cup_gt = None             # 杯口中心（世界坐标），z 就是杯口高度
        self.dist_m = float("inf")
        self.gt_pose = None
        self.episode_id = -1

        self.pub_result = self.create_publisher(String, "/orch/result", 10)
        # 状态用 latched：orchestrator 后启动也能立刻拿到最后一条
        self.pub_status = self.create_publisher(
            String,
            "/detector/status",
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )

        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.create_subscription(ObjectPose, "/object/pose", self.on_object, 10)
        self.create_subscription(
            String,
            "/orch/trial",
            self.on_episode,
            QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            ),
        )

        # 判定独立成定时器：图像不参与判定，有没有相机都能判
        self.create_timer(1.0 / 30.0, self._evaluate)
        # orchestrator 的 status_timeout_s=3.0，5Hz 足够，也留足网络抖动余量
        self.create_timer(0.2, self._publish_status)

        self.get_logger().info(
            f"success_detector 就绪：杯内径 {self.cup_r_m * 1000:.0f}mm，"
            f"保持 {self.hold_s}s，超时 {self.timeout_s}s"
        )

    # ---------------------------------------------------------------- 回调
    def on_state(self, msg: JointState):
        if len(msg.position) < 7:
            return
        self.gripper = float(msg.position[6])

    def on_episode(self, msg: String):
        """试次生命周期由 orchestrator 广播：
        {"id": 7, "event": "begin"}  /  {"id": 7, "event": "end"}"""
        try:
            data = json.loads(msg.data)
            event = data.get("event")
            ep_id = int(data.get("id", -1))
        except (ValueError, TypeError):
            self.get_logger().error(f"/orch/trial 解析失败：{msg.data}", throttle_duration_sec=5.0)
            return

        if event == "begin":
            self.episode_id = ep_id
            self.watching = True
            self.t_start = time.monotonic()
            self.hold_since = None
            self.settle_hist.clear()
            # 真值缓存也要清：残留的上一试次位置会让新试次开头直接判成功
            self.cube_3d = None
            self.cube_edge = None
            self.cup_gt = None
            self.gt_pose = None
            self.dist_m = float("inf")
            self.get_logger().info(f"开始判断试次 #{ep_id}")
        elif event == "end":
            if self.watching:
                self.watching = False
                self._publish_result(False, "ended_without_success")
        else:
            self.get_logger().warn(f"未知 event：{event}", throttle_duration_sec=5.0)

    def on_object(self, msg: ObjectPose):
        """仿真真值。

        每帧都带杯子和方块：杯子由 /sim/setup 定，方块由 /sim/place 摆，
        所以判据必须用消息里的值，不能用配置文件里写死的坐标。
        """
        c = msg.cube_pose
        self.cube_3d = (c.x, c.y, c.z, time.monotonic())
        self.cube_edge = float(msg.cube_edge_m)
        self.cup_gt = (msg.cup_pose.x, msg.cup_pose.y, msg.cup_pose.z)
        self.gt_pose = (c.x, c.y, c.z)

    # ---------------------------------------------------------------- 判定
    def _evaluate(self):
        if not self.watching:
            return
        now = time.monotonic()
        if now - self.t_start > self.timeout_s:
            self.watching = False
            self._publish_result(False, "timeout")
            return

        if self._check_truth(now) and self.hold_since is not None and now - self.hold_since >= self.hold_s:
            self.watching = False
            self._publish_result(True, "success")

    def _check_truth(self, now: float) -> bool:
        """三维距离 + 高度。

        这是唯一能真正区分"在杯里"和"悬在杯口上方"的判据。杯口位置和方块
        边长都用 /object/pose 的当前值：它们由 /sim/setup、/sim/place 决定，
        写死在配置里换个位置就判错。
        """
        if self.cube_3d is None or self.cup_gt is None or self.cube_edge is None:
            self.dist_m = float("inf")
            return self._fail()
        x, y, z, _t = self.cube_3d
        self.dist_m = math.hypot(x - self.cup_gt[0], y - self.cup_gt[1])
        # 方块**整体**低于杯口才算进去了：中心 + 半个边长 <= 杯口高度。
        # 只比中心的话，卡在杯沿上的方块也会被判成功。
        top = z + self.cube_edge / 2.0
        inside = self.dist_m <= self.cup_r_m and top <= self.cup_gt[2]
        settled = self._settled(now, (x, y), self.settle_m)
        released = self.gripper is not None and self.gripper >= self.grip_open_min
        return self._hold(inside and settled and released, now)

    def _settled(self, now: float, xy, tol: float) -> bool:
        """最近 settle_s 内的位置抖动是否小于 tol。"""
        self.settle_hist.append((now, xy[0], xy[1]))
        while self.settle_hist and now - self.settle_hist[0][0] > self.settle_s:
            self.settle_hist.pop(0)
        if len(self.settle_hist) < 3:
            return False
        xs = [p[1] for p in self.settle_hist]
        ys = [p[2] for p in self.settle_hist]
        return math.hypot(max(xs) - min(xs), max(ys) - min(ys)) <= tol

    def _hold(self, all_ok: bool, now: float) -> bool:
        if all_ok:
            if self.hold_since is None:
                self.hold_since = now
            return True
        self.hold_since = None
        return False

    def _fail(self) -> bool:
        self.hold_since = None
        self.settle_hist.clear()
        return False

    # ---------------------------------------------------------------- 发布
    def _publish_result(self, success: bool, reason: str):
        payload = {
            "id": self.episode_id,
            "success": bool(success),
            "reason": reason,
            "hold_ms": int((time.monotonic() - self.hold_since) * 1000) if self.hold_since else 0,
            "judge": "ground_truth",
            "dist_m": round(self.dist_m, 4) if math.isfinite(self.dist_m) else None,
            "duration_s": round(time.monotonic() - self.t_start, 2),
            "gt_pose": self.gt_pose,
        }
        self.pub_result.publish(String(data=json.dumps(payload)))
        self.get_logger().info(f"试次结束：{payload}")

    def _publish_status(self):
        """给 orchestrator 的就绪检查用：stamp/liveness/readiness/state。

        readiness 只表示"没在判"，可以接下一个试次。真值是否收到放在 has_truth
        里给诊断用，不参与就绪判断——/object/pose 要到 sim_app 起来才有。
        """
        payload = {
            "stamp": time.time(),
            "liveness": True,
            "readiness": not self.watching,
            "state": "judging" if self.watching else "idle",
            "episode": self.episode_id,
            "judge": "ground_truth",
            "has_truth": self.cube_3d is not None,
        }
        self.pub_status.publish(String(data=json.dumps(payload)))


def main():
    rclpy.init()
    node = SuccessDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
