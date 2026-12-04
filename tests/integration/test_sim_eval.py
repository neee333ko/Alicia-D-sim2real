#!/usr/bin/env python3
"""L3-eval：真 Isaac 上的评测全链路（orchestrator mode=eval + policy_node）。

和 test_sim_e2e.py 的区别只有执行者：专家换成训练好的 ACT 策略。

    sim_app（真 Isaac，宿主）──socket── sim_bridge
    orchestrator ──/sim/place──────────→ │
         ├──/policy/run_once──→ policy_node ──/joint_commands──→ │
         └──/orch/result←── success_detector ←────/object/pose

评测不依赖 recorder：orchestrator 在 eval 模式下的就绪检查只看
sim/detector/policy。这里仍拉起 recorder，只为把试次录成视频供比对。

跑法（GPU 空闲、无其他 sim_app）：

    RUN_EVAL=1 EVAL_GPU=2 \
        python3 -m pytest --noconftest tests/integration/test_sim_eval.py -s

默认 skip。单次 4~6 分钟（Isaac 启动 ~90s + 策略加载 ~20s + 1 试次）。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

import sim_harness as h

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "tests" / "integration" / "_artifacts_eval"
RUN_DIR = ART / "run"
LOG_DIR = ART / "logs"
SIM_LOG = ART / "sim_app.log"
SCENE_EVAL = ART / "scene_eval.yaml"
TASK_EVAL = ART / "task_eval.yaml"
DETECTOR_EVAL = ART / "detector_eval.yaml"

PY_ROBOT_SIM = os.environ.get(
    "ROBOT_SIM_PY",
    "/home/tongou.wei/Software/anaconda3/envs/robot_sim/bin/python",
)
DRIVER_IMAGE = "alicia/driver:1.0"
POLICY_IMAGE = "alicia/policy:1.0"
RECORDER_IMAGE = "alicia/recorder:1.0"
C_DRIVER = "alicia_l3_eval_driver"
C_POLICY = "alicia_l3_eval_policy"
C_RECORDER = "alicia_l3_eval_recorder"

# 与 L2 的 177、smoke 的 178、L3 的 179、采集的 181 都错开
DOMAIN = "184"
SIM_TIMEOUT_S = float(os.environ.get("EVAL_SIM_TIMEOUT_S", "240"))

# 默认用 30 集过拟合训练的 checkpoint；换模型时用 EVAL_CKPT 覆盖
CHECKPOINT = Path(
    os.environ.get(
        "EVAL_CKPT",
        str(ROOT / "checkpoints" / "act_v1" / "checkpoints" / "last" / "pretrained_model"),
    )
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_EVAL") != "1",
    reason="评测会真起 Isaac 并加载策略，设置 RUN_EVAL=1 才执行",
)

# ---------------------------------------------------------------- 测试用配置
# 与训练数据完全同分布：stage0 固定位姿，方块 (0.30,-0.12)、杯子 (0.34,0)。
TASK_YAML = """\
name: cube_into_cup
version: 1
frame: world

object:
  cube: {{size: 0.025, mass: 0.020, friction: 0.8, color: [0.02, 0.02, 0.02]}}
  cup: {{top_diameter: 0.060, bottom_diameter: 0.040, inner_diameter: 0.056,
       height: 0.080, mass: 0.050, wall: 0.002, color: [0.85, 0.02, 0.30]}}

spawn:
  cube: {{center: [0.30, -0.12, 0.0125], yaw_deg: 0}}
  cup: {{center: [0.34, 0.00, 0.040], fixed: true}}
  randomization:
    stage0: {{cube_x: 0.0, cube_y: 0.0, cube_yaw_deg: 0}}
    stage1: {{cube_x: 0.045, cube_y: 0.020, cube_yaw_deg: 0}}
    stage2: {{cube_x: 0.090, cube_y: 0.040, cube_yaw_deg: 30}}

# 评测不跑专家，但 sim_expert 节点启动时会读 sequence，给一份完整的最小配置
expert:
  count: 1
  radius_m: 0.0
  rounds_per_position: 1
  trial_timeout_s: 20
  sequence:
    - {{anchor: cube_top, dz: 0.07, grip: 1.0, label: 移动到抓取上方}}
    - {{anchor: cube_top, dz: 0.07, grip: 1.0, yaw: cube, label: 原地旋转对齐}}
    - {{anchor: cube,     dz: 0.00, grip: 1.0, label: 下降到抓取位}}
    - {{anchor: cube,     dz: 0.00, grip: 0.0, label: 闭合夹爪}}
    - {{anchor: cube_top, dz: 0.08, grip: 0.0, label: 抬升}}
    - {{anchor: cup,      dz: 0.04, grip: 0.0, label: 移到杯口上方}}
    - {{anchor: cup,      dz: 0.04, grip: 1.0, label: 松开}}
    - {{anchor: cup,      dz: 0.09, grip: 1.0, label: 撤离}}

robot:
  dof: 6
  joints: [Joint1, Joint2, Joint3, Joint4, Joint5, Joint6]
  joint_units: rad
  gripper: {{open: 1.0, close: 0.0}}
  reset_pose: poses/reset.json
  action_space: joint_position

camera:
  front: {{name: cam_front, resolution: [1280, 720], fps: 30}}
  wrist: {{name: cam_wrist, resolution: [1280, 720], fps: 30}}

success:
  hold_s: 0.5
  settle_s: 0.1
  sim: []
  real: []

episode:
  timeout_s: 15
  fps: 30
  max_steps: 360
  reset_between: true

# 评测只跑 stage0 一档、每档 1 次：集成测试验证链路，不追求统计意义
eval:
  variants: 1
  trials_per_variant: 1
  accept: {{too_easy: 0.90, usable: [0.40, 0.90], too_hard: 0.40}}

data:
  project_root: {root}
  root: {root}/tests/integration/_artifacts_eval/datasets
  demos_dir: demos_eval
  demo_count: 1
  language: "把黑色方块放进杯子里"
"""

DETECTOR_YAML = """\
judge: ground_truth
episode: {settle_s: 0.1, settle_px: 2.0, hold_s: 0.5, timeout_s: 15.0}
cup:
  center_px: [640, 360]
  radius_px: 70.0
  margin_px: 5.0
  radius_m: 0.028
cube:
  ranges_lower: [[0, 120, 60], [170, 120, 60]]
  ranges_upper: [[10, 255, 255], [180, 255, 255]]
  min_area_px: 200
  settle_m: 0.002
gripper:
  open_min: 0.8
"""


def _start_policy() -> None:
    """起 policy_node 容器（需要 GPU 和 policy 镜像）。

    与 driver 容器共享 `--network host --ipc host`：策略订阅 `/joint_states`
    和两路图像、发布 `/joint_commands`，都靠 FastDDS 的 SHM。checkpoint 的
    processor 里写死了 device=cuda，所以不能省 `--gpus`。
    """
    gpu = os.environ.get("EVAL_GPU") or h.pick_gpu()
    h.docker("rm", "-f", C_POLICY)
    cmd = (
        "source /opt/ros/humble/setup.bash && "
        f"source {ROOT}/ros2_ws/install/setup.bash && "
        f"cd {ROOT} && "
        "python3 ros2_ws/src/policy_node/policy_node.py --ros-args "
        f"-p policy_path:={CHECKPOINT} -p device:=cuda "
        # 直接写进挂载目录：rcutils 在非 tty 下会缓冲日志，docker stop 的
        # SIGTERM 不 flush，靠 docker logs 取会整段丢失（之前就是这样瞎跑了两轮）。
        f"> {LOG_DIR}/node_policy.log 2>&1"
    )
    out = h.docker(
        "run",
        "-d",
        "--name",
        C_POLICY,
        "--network",
        "host",
        "--ipc",
        "host",
        "--gpus",
        f"device={gpu}",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"ROS_DOMAIN_ID={DOMAIN}",
        "-e",
        f"FASTRTPS_DEFAULT_PROFILES_FILE={ROOT}/docker/fastdds/profile.xml",
        "-e",
        "PYTHONUNBUFFERED=1",
        # rcutils 默认在非 tty 下缓冲日志，docker stop 的 SIGTERM 不会 flush，
        # 节点日志会整段丢失（这次就是靠它才发现推理报错）。
        "-e",
        "RCUTILS_LOGGING_BUFFERED_STREAM=0",
        "-v",
        f"{ROOT}:{ROOT}",
        "-w",
        str(ROOT),
        POLICY_IMAGE,
        "bash",
        "-lc",
        cmd,
    )
    if out.returncode != 0:
        raise RuntimeError(f"policy 容器启动失败：{out.stderr}")


def _prepare() -> None:
    """清产物、落两份测试配置，交给 harness 生成 scene.yaml。"""
    h.prepare(ROOT, ART, RUN_DIR, SCENE_EVAL, SIM_LOG)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    TASK_EVAL.write_text(
        TASK_YAML.format(root=ROOT), encoding="utf-8"
    )
    DETECTOR_EVAL.write_text(DETECTOR_YAML, encoding="utf-8")


@pytest.fixture(scope="module")
def stack():
    """起 Isaac → driver(eval) → policy，就绪后交给用例。"""
    h.preflight(PY_ROBOT_SIM, DRIVER_IMAGE)
    images = h.docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    have = set((images.stdout or "").split())
    if POLICY_IMAGE not in have:
        pytest.fail(f"镜像不存在：{POLICY_IMAGE}")
    if not CHECKPOINT.is_dir():
        pytest.skip(f"checkpoint 不存在：{CHECKPOINT}，先跑 scripts/train/train_act.py")

    _prepare()
    proc = h.start_sim(PY_ROBOT_SIM, ROOT, SCENE_EVAL, SIM_LOG)
    try:
        h.wait_sim_ready(proc, SIM_LOG, RUN_DIR, SIM_TIMEOUT_S)
        h.start_driver(
            ROOT, TASK_EVAL, DETECTOR_EVAL, LOG_DIR, RUN_DIR, DOMAIN,
            DRIVER_IMAGE, C_DRIVER, mode="eval",
        )
        # recorder 不是评测必需（orchestrator 在 eval 下不等它），拉起来只为
        # 把这次试次录成视频，方便和离线回放/训练数据逐帧对照。
        h.start_recorder(ROOT, TASK_EVAL, DOMAIN, RECORDER_IMAGE, C_RECORDER)
        _start_policy()
        h.wait_until(
            lambda: bool((h.read_status(C_DRIVER, ROOT, "/sim/status") or {}).get("readiness"))
            and bool((h.read_status(C_DRIVER, ROOT, "/detector/status") or {}).get("readiness"))
            and bool((h.read_status(C_DRIVER, ROOT, "/policy/status") or {}).get("readiness"))
            and bool((h.read_status(C_DRIVER, ROOT, "/recorder/status") or {}).get("readiness")),
            timeout=300.0,
            interval=2.0,
            label="sim/detector/policy/recorder 就绪",
        )
        yield
    except BaseException:
        for name in ("orchestrator", "expert", "bridge", "detector"):
            path = LOG_DIR / f"node_{name}.log"
            if path.exists():
                tail = "\n".join(path.read_text(errors="replace").splitlines()[-25:])
                print(f"\n--- {path.name} ---\n{tail}")
        print("\n--- policy ---\n" + h.logs(C_POLICY, 60))
        raise
    finally:
        # 先停策略：它占着 GPU，且必须停止下发 /joint_commands 再收 Isaac
        h.stop_container(C_POLICY, 60)
        # node_policy.log 由容器内重定向直接写进挂载目录，这里不要再覆盖
        h.docker("rm", "-f", C_POLICY)
        # SIGTERM 让 recorder 走 shutdown() → finalize()，把这一试次写成带视频的
        # LeRobot 数据集；用 rm -f 会留下没有 footer 的 parquet。
        h.stop_container(C_RECORDER, 120)
        h.docker("rm", "-f", C_RECORDER)
        videos = sorted((ART / "datasets").rglob("*.mp4"))
        print("录制视频：" + (", ".join(str(v) for v in videos) if videos else "无"))
        h.docker("rm", "-f", C_DRIVER)
        h.stop_sim(proc)


def test_eval_stage0_succeeds(stack):
    """跑 1 次 stage0 评测：链路走通且过拟合的 ACT 能把方块放进杯子。

    断言分两层：
    1. 流程层：`/orch/start` 被接受、summary 写出、试次数对、没有 not_ready；
    2. 能力层：stage0 成功率 1/1 —— 这批数据就是为「过拟合单轨迹」训练的，
       这一档失败说明训练或推理链路有问题。
    """
    started = time.time()
    out = h.ros2(
        C_DRIVER, ROOT, "service", "call", "/orch/start",
        "std_srvs/srv/Trigger", timeout=120.0,
    )
    assert "success=True" in (out.stdout or ""), (
        f"/orch/start 被拒：{out.stdout}{out.stderr}"
    )

    def _summary() -> dict | None:
        for path in sorted(LOG_DIR.glob("eval_run_*.json"), reverse=True):
            if path.stat().st_mtime < started - 5:
                continue
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None  # 可能正写到一半
        return None

    summary = h.wait_until(_summary, timeout=300.0, interval=2.0,
                           label="orchestrator 写出 eval summary")
    trials = summary["trials"]
    assert len(trials) == 1, f"试次数不对：{len(trials)}，summary={summary}"
    not_ready = [t.get("reason") for t in trials
                 if str(t.get("reason", "")).startswith("not_ready")]
    assert not not_ready, f"有节点未就绪，说明栈没起来：{not_ready}"

    trial = trials[0]
    print(f"\n试次：{trial}")
    assert trial["success"] is True, (
        f"stage0 未完成：reason={trial.get('reason')}，summary={summary}"
    )
    assert summary["variants"]["stage0"]["rate"] == 1.0
