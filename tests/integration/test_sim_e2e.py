#!/usr/bin/env python3
"""L3：真 Isaac 上的专家轨迹采集全链路。

L2 用 fake_sim_app 只证明「节点之间接得对」；L3 换回真 Isaac，证明
「真物理下能出可训练的数据」：

    sim_app（真 Isaac，宿主）──unix socket── sim_bridge
                                             │
    orchestrator ──/sim/place──────────────→ │
         ├──/orch/trial──→ recorder          ├──/joint_states──→ sim_expert
         │                                   └──/camera/*──────→ sim_expert
         └──/orch/result←── success_detector ←────/object/pose

与 L2 的差别就是 L3 的全部价值：真 IK、真接触抓取、真渲染、真实时负载。

跑法（GPU 空闲、无其他 sim_app）：

    RUN_L3=1 python3 -m pytest --noconftest tests/integration/test_sim_e2e.py -s

默认 skip。单次 3~5 分钟，不进日常回路。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

import sim_harness as h

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "tests" / "integration" / "_artifacts_e2e"
RUN_DIR = ART / "run"
LOG_DIR = ART / "logs"
DATA_DIR = ART / "datasets"
SIM_LOG = ART / "sim_app.log"
SCENE_E2E = ART / "scene_e2e.yaml"
TASK_E2E = ART / "task_e2e.yaml"
DETECTOR_E2E = ART / "detector_e2e.yaml"

PY_ROBOT_SIM = os.environ.get(
    "ROBOT_SIM_PY",
    "/home/tongou.wei/Software/anaconda3/envs/robot_sim/bin/python",
)
DRIVER_IMAGE = "alicia/driver:1.0"
RECORDER_IMAGE = "alicia/recorder:1.0"
C_DRIVER = "alicia_l3_e2e_driver"
C_RECORDER = "alicia_l3_e2e_recorder"

# 与 L2 的 177、smoke 的 178 错开
DOMAIN = "179"
SIM_TIMEOUT_S = float(os.environ.get("L3_SIM_TIMEOUT_S", "240"))
# 试次数：默认 3 是回归用的最小样本；要批量采集（审视频）时用 L3_TRIALS 放大
TRIALS = int(os.environ.get("L3_TRIALS", "3"))

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_L3") != "1",
    reason="L3 会真起 Isaac 独占 GPU，设置 RUN_L3=1 才执行",
)

# ---------------------------------------------------------------- 测试用配置
# 与 L2 同源，但试次数由 L3_TRIALS 决定、数据目录独立。物体参数取生产 task.yaml 的值，
# 摆位取 Alicia_D 实测可达域内的坐标（基座系向前 -x、z=0.18 时侧向只到 ±0.10）。
TASK_YAML = """\
name: cube_into_cup
version: 1
frame: world

object:
  cube: {{size: 0.025, mass: 0.020, friction: 0.8, color: [0.02, 0.02, 0.02]}}
  cup: {{top_diameter: 0.060, bottom_diameter: 0.040, inner_diameter: 0.056,
       height: 0.080, mass: 0.050, wall: 0.002, color: [0.85, 0.02, 0.30]}}

spawn:
  cube: {{center: [0.31, -0.08, 0.0125], yaw_deg: 0}}
  cup: {{center: [0.28, -0.02, 0.040], fixed: true}}
  randomization:
    stage0: {{cube_x: 0.0, cube_y: 0.0, cube_yaw_deg: 30}}

expert:
  count: {count}
  radius_m: 0.030
  rounds_per_position: 1
  trial_timeout_s: 20
  # 专家轨迹：anchor ∈ {{cube, cube_top, cup}}，dz 是在该点之上的高度偏移。
  # 抬升 0.08 / 撤离 0.04 是实测可达值（默认 0.15/0.10 超出可达域）。
  # 先平移到位、再原地旋转到方块朝向（±30° 随机），验证对齐抓取。
  sequence:
    - {{anchor: cube_top, dz: 0.10, grip: 1.0, label: 移动到抓取上方}}
    - {{anchor: cube_top, dz: 0.10, grip: 1.0, yaw: cube, label: 原地旋转对齐}}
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

data:
  project_root: {root}
  root: {data}
  demos_dir: demos_e2e
  demo_count: {count}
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


def _start_driver() -> None:
    """起 orchestrator + sim_expert + sim_bridge + success_detector。

    四个节点必须在同一个 source 过的 shell 里：`A & B & ...` 拆开后
    `source install/setup.bash` 只作用于第一个，其余三个 import
    `alicia_interfaces` 会直接 ModuleNotFoundError。所以整组包进 `{ ...; }`。

    `ready_wait_s` 给到 120s：Isaac 起得慢，recorder 回灌整集图像也要十几秒，
    默认 3s 会把「还没准备完」误判成失活。

    起之前先删同名容器：上一次跑崩/被 Ctrl-C 打断时容器会留下，`docker run`
    会直接报 name conflict，白白浪费一次 Isaac 启动。
    """
    h.docker("rm", "-f", C_DRIVER)
    cmd = (
        "source /opt/ros/humble/setup.bash && "
        f"cd {ROOT}/ros2_ws && "
        "{ [ -d install/alicia_interfaces/share/alicia_interfaces ] || "
        "colcon build --packages-select alicia_interfaces ; } && "
        f"source {ROOT}/ros2_ws/install/setup.bash && "
        f"cd {ROOT} && "
        "{ "
        f"python3 ros2_ws/src/orchestrator/orchestrator_node.py --ros-args "
        f"-p task_file:={TASK_E2E} -p out_dir:={LOG_DIR} "
        f"-p ready_wait_s:=120.0 "
        f"> {LOG_DIR}/node_orchestrator.log 2>&1 & "
        f"python3 ros2_ws/src/sim_expert/sim_expert.py --ros-args "
        f"-p task_file:={TASK_E2E} "
        f"> {LOG_DIR}/node_expert.log 2>&1 & "
        f"python3 ros2_ws/src/sim_bridge/sim_bridge.py --ros-args "
        f"-p sim_cmd_sock:={RUN_DIR}/sim_cmd.sock "
        f"-p sim_state_sock:={RUN_DIR}/sim_state.sock "
        f"> {LOG_DIR}/node_bridge.log 2>&1 & "
        f"python3 ros2_ws/src/success_detector/success_detector.py --ros-args "
        f"-p config_file:={DETECTOR_E2E} "
        f"> {LOG_DIR}/node_detector.log 2>&1 & "
        "wait ; }"
    )
    out = h.docker(
        "run",
        "-d",
        "--name",
        C_DRIVER,
        "--network",
        "host",
        # 与 recorder 共享 IPC：FastDDS 走 SHM，两个容器的 /dev/shm 互不可见
        "--ipc",
        "host",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"ROS_DOMAIN_ID={DOMAIN}",
        "-e",
        f"FASTRTPS_DEFAULT_PROFILES_FILE={ROOT}/docker/fastdds/profile.xml",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-v",
        f"{ROOT}:{ROOT}",
        "-w",
        str(ROOT),
        DRIVER_IMAGE,
        "bash",
        "-lc",
        cmd,
    )
    if out.returncode != 0:
        pytest.fail(f"driver 容器启动失败：{out.stderr}")


def _start_recorder() -> None:
    """起 recorder 容器。

    它只订阅 `/joint_states`、两路图像和 `/orch/*`，不调任何服务，所以
    orchestrator 的 readiness 检查全靠它自己发的 `/recorder/status`。
    """
    h.docker("rm", "-f", C_RECORDER)
    cmd = (
        "source /opt/ros/humble/setup.bash && "
        f"cd {ROOT} && "
        "python3 ros2_ws/src/recorder/recorder_node.py --ros-args "
        f"-p task_file:={TASK_E2E}"
    )
    out = h.docker(
        "run",
        "-d",
        "--name",
        C_RECORDER,
        "--network",
        "host",
        "--ipc",
        "host",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"ROS_DOMAIN_ID={DOMAIN}",
        "-e",
        f"FASTRTPS_DEFAULT_PROFILES_FILE={ROOT}/docker/fastdds/profile.xml",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-v",
        f"{ROOT}:{ROOT}",
        "-w",
        str(ROOT),
        RECORDER_IMAGE,
        "bash",
        "-lc",
        cmd,
    )
    if out.returncode != 0:
        pytest.fail(f"recorder 容器启动失败：{out.stderr}")


def _ros2(*args: str, timeout: float = 25.0) -> subprocess.CompletedProcess:
    """在 driver 容器里执行一条 ros2 CLI。

    容器和宿主挂同一个绝对路径，`install/setup.bash` 两边一致；`docker exec`
    不会自动读环境，source 必须在 `bash -lc` 里做。
    """
    inner = (
        "source /opt/ros/humble/setup.bash && "
        f"source {ROOT}/ros2_ws/install/setup.bash 2>/dev/null; "
        f"ros2 {' '.join(args)}"
    )
    return h.docker("exec", C_DRIVER, "bash", "-lc", inner, timeout=timeout)


def _read_status(topic: str) -> dict | None:
    """读一条 `/{node}/status`，没数据/还没发布时返回 None。

    `ros2 topic echo` 每条消息后面会多打一行 `---`，直接丢给 json.loads 会
    解析失败；std_msgs/String 的 data 还会带一层引号，一并去掉。
    """
    try:
        out = _ros2("topic", "echo", topic, "--once", "--field", "data", timeout=20.0)
    except subprocess.TimeoutExpired:
        return None
    if out.returncode != 0:
        return None
    raw = (out.stdout or "").split("\n---")[0].strip().strip('"')
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _wait_until(cond, timeout: float, interval: float = 1.0, label: str = ""):
    """轮询直到 cond() 返回真值，超时抛 AssertionError。

    轮询期间任何异常都当作「还没好」：节点刚拉起时 DDS 发现没完成、
    `topic echo` 非零退出都是常态。
    """
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            last = cond()
        except Exception as exc:  # noqa: BLE001
            last = exc
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"等待超时({timeout:.0f}s)：{label}，最后一次={last!r}")


def _logs(name: str, tail: int = 40) -> str:
    out = h.docker("logs", "--tail", str(tail), name, timeout=30.0)
    return (out.stdout or "") + (out.stderr or "")


def _container_log_has(name: str, text: str) -> bool:
    out = h.docker("logs", name, timeout=30.0)
    return text in ((out.stdout or "") + (out.stderr or ""))


def _prepare() -> None:
    """清产物、落三份测试配置，交给 harness 生成 scene.yaml。

    顺序不能反：`h.prepare()` 一开始就 `rmtree(ART)`，先写 task/detector
    会被一起删掉。它同时建好 RUN_DIR 并生成只改 socket 路径的 scene，
    LOG_DIR / DATA_DIR 不在它职责内，这里补建。
    """
    h.prepare(ROOT, ART, RUN_DIR, SCENE_E2E, SIM_LOG)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TASK_E2E.write_text(
        TASK_YAML.format(root=ROOT, data=DATA_DIR, count=TRIALS), encoding="utf-8"
    )
    DETECTOR_E2E.write_text(DETECTOR_YAML, encoding="utf-8")


@pytest.fixture(scope="module")
def stack():
    """起完整栈：Isaac → 四节点 → recorder，结束后按序收尾。

    就绪判据用 `/sim/status`、`/detector/status` 的 `readiness`（bool）加
    recorder 日志里的启动行：recorder 不调服务、也没有 readiness 字段，
    只能看日志。orchestrator 和 sim_expert 由后续 `/orch/start` 的
    wait_ready 兜底，这里不重复检查。

    收尾顺序有讲究：recorder 必须先 `docker stop`（SIGTERM 触发 finalize
    写 meta/parquet），直接 `rm -f` 会留下半个数据集；其余容器和 Isaac
    杀掉即可。
    """
    h.preflight(PY_ROBOT_SIM, DRIVER_IMAGE)
    images = h.docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    if RECORDER_IMAGE not in set((images.stdout or "").split()):
        pytest.fail(f"镜像不存在：{RECORDER_IMAGE}，先构建再跑 L3")

    _prepare()
    proc = h.start_sim(PY_ROBOT_SIM, ROOT, SCENE_E2E, SIM_LOG)
    try:
        h.wait_sim_ready(proc, SIM_LOG, RUN_DIR, SIM_TIMEOUT_S)
        _start_driver()
        _start_recorder()
        _wait_until(
            lambda: bool((_read_status("/sim/status") or {}).get("readiness"))
            and bool((_read_status("/detector/status") or {}).get("readiness"))
            and _container_log_has(C_RECORDER, "recorder 启动"),
            timeout=300.0,
            interval=2.0,
            label="sim/detector 就绪且 recorder 已启动",
        )
        yield
    except BaseException:
        # 四节点输出重定向到文件、不在容器日志里，逐份打尾部
        for name in ("orchestrator", "expert", "bridge", "detector"):
            path = LOG_DIR / f"node_{name}.log"
            if path.exists():
                tail = "\n".join(path.read_text(errors="replace").splitlines()[-30:])
                print(f"\n--- {path.name} ---\n{tail}")
        print("\n--- recorder ---\n" + _logs(C_RECORDER, 60))
        raise
    finally:
        h.docker("stop", "-t", "120", C_RECORDER, timeout=180.0)
        # recorder 只在容器 stdout 里打对齐/丢帧统计，rm 前后都拿不到就永远
        # 看不见掉帧原因，所以退出后先落一份到 logs/ 再删容器。
        out = h.docker("logs", C_RECORDER, timeout=60.0)
        (LOG_DIR / "node_recorder.log").write_text(
            (out.stdout or "") + (out.stderr or ""), encoding="utf-8"
        )
        h.docker("rm", "-f", C_RECORDER)
        h.docker("rm", "-f", C_DRIVER)
        h.stop_sim(proc)


# ---------------------------------------------------------------- 用例
def test_expert_trials_succeed(stack):
    """触发一轮专家采集，断言真物理下至少 2/3 成功且没有节点未就绪。

    `/orch/start` 只负责拉起编排线程，立刻返回 "started"；真正的 3 个试次
    在后台跑，结果落在 `expert_run_<stamp>.json`。所以这里先等文件出现，
    再断言内容——不要用 service call 的返回值当运行结果。

    `not_ready` 单独断言：它表示「链路没起来」而非「抓取失败」，混在
    success 计数里会让失败原因变得含糊。
    """
    started = time.time()
    out = _ros2("service", "call", "/orch/start", "std_srvs/srv/Trigger", timeout=120.0)
    assert "success=True" in (out.stdout or ""), (
        f"/orch/start 被拒：{out.stdout}{out.stderr}"
    )

    def _summary() -> dict | None:
        # _prepare() 已经清空 ART，这里不会读到上一轮的 summary
        for path in sorted(LOG_DIR.glob("expert_run_*.json"), reverse=True):
            if path.stat().st_mtime < started - 5:
                continue
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None  # 可能正写到一半，下一轮再读
        return None

    summary = _wait_until(
        _summary,
        # 批采时每轮还要等 recorder 回灌，按试次数放大等待上限
        timeout=max(600.0, TRIALS * 150.0),
        interval=2.0,
        label="orchestrator 写出 summary",
    )
    trials = summary["trials"]
    assert len(trials) == TRIALS, f"试次数不对：{len(trials)}，summary={summary}"
    assert summary["success"] >= 2, (
        f"真物理成功率过低：{summary['success']}/{TRIALS}，"
        f"明细={[(t.get('success'), t.get('reason')) for t in trials]}"
    )
    not_ready = [
        t.get("reason") for t in trials
        if str(t.get("reason", "")).startswith("not_ready")
    ]
    assert not not_ready, f"有节点未就绪，说明栈没起来：{not_ready}"


def test_cube_lands_in_cup(stack):
    """用仿真真值核对最后一轮结束后方块确实在杯内，而不是只有 detector 说成功。

    这条和上一条是互补的：上一条信 detector 的判定（ground_truth 距离阈值），
    这里直接读 `/object/pose` 的物理真值，防止「判定逻辑写错导致假成功」。
    依赖上一条已经跑完，两条顺序由定义顺序保证，不要单独跑这一条。

    `cup_pose` 是杯口中心，z 就是杯口高度；方块放进去后中心低于杯口。
    """
    out = _ros2("topic", "echo", "/object/pose", "--once", timeout=30.0)
    assert out.returncode == 0, f"读不到 /object/pose：{out.stderr}"
    raw = (out.stdout or "").split("\n---")[0]

    def _xyz(key: str, stop: str) -> tuple[float, float, float]:
        # 每个 Point 在 yaml 里是三行 x/y/z，截到下一个字段为止
        block = raw.split(f"{key}:", 1)[1].split(stop, 1)[0]
        vals = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", block)
        assert len(vals) >= 3, f"{key} 解析失败：{block!r}"
        return float(vals[0]), float(vals[1]), float(vals[2])

    cup = _xyz("cup_pose", "cup_height")
    cube = _xyz("cube_pose", "cube_edge_m")
    d_xy = ((cube[0] - cup[0]) ** 2 + (cube[1] - cup[1]) ** 2) ** 0.5
    assert d_xy < 0.03, f"方块不在杯口范围内：cube={cube} cup={cup} d_xy={d_xy:.3f}"
    assert cube[2] < cup[2] - 0.01, (
        f"方块没落进杯里（中心不低于杯口）：cube={cube} cup={cup}"
    )


def test_dataset_is_readable(stack):
    """数据集真的能读：meta 里有集数、parquet 首尾都有 PAR1。

    只断言「目录存在」是不够的——recorder 的 parquet writer 是流式的，
    不 finalize 就只剩半截文件，pyarrow 打开直接报 magic bytes 错误。
    把 recorder 的 SIGTERM 收尾也一起验证掉。

    集数下界取 summary 的成功数：失败的试次按设计写进 `_failed` 目录，
    不该出现在主数据集里。
    """
    root = DATA_DIR / "demos_e2e"
    info_path = root / "meta" / "info.json"
    summary_path = sorted(LOG_DIR.glob("expert_run_*.json"), reverse=True)[0]
    success = json.loads(summary_path.read_text(encoding="utf-8"))["success"]

    def _episodes() -> int:
        # 回灌在 recorder 的后台线程里跑，最后一集要编码几十秒；文件可能正被
        # 重写，解析失败就当作 0，下一拍再读。
        try:
            return int(json.loads(info_path.read_text(encoding="utf-8"))["total_episodes"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
            return 0

    _wait_until(
        lambda: _episodes() >= success,
        timeout=300.0,
        interval=2.0,
        label=f"recorder 回灌完成（{success} 集）",
    )

    # lerobot v3 的 parquet writer 是流式的，footer 只在 finalize 时写；
    # 不先停 recorder，文件尾永远不是 PAR1。stop 会等回灌跑完再退出，
    # 顺带把真实退出路径（SIGTERM → shutdown → finalize）也验证掉。
    h.docker("stop", "-t", "300", C_RECORDER, timeout=360.0)

    assert info_path.is_file(), f"没有数据集元信息：{info_path}"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    assert info.get("total_episodes", 0) >= success, (
        f"落盘集数少于成功数：total_episodes={info.get('total_episodes')} "
        f"success={success}"
    )

    parquets = sorted(root.glob("**/*.parquet"))
    assert parquets, f"没有 parquet 数据文件：{root}"
    for path in parquets:
        data = path.read_bytes()
        assert data[:4] == b"PAR1" and data[-4:] == b"PAR1", (
            f"parquet 没写完（缺 magic bytes）：{path}"
        )
