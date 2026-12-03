#!/usr/bin/env python3
"""L3 smoke：真 Isaac 的启动链路能不能接上 ROS。

L2 用 fake_sim_app 验证协议，L3 要回答的是「真 Kit 起来之后，socket、bridge、
话题是不是都通」。这是完整 L3（专家轨迹 + 物理 + 判定）的前置：启动链路都
不通的话，后面任何断言都没有意义，而一次 Isaac 启动要 40~90 秒，单独拆出来
能把「起不来」和「跑不对」分开定位。

本文件只做四件事：

    起 sim_app（真 Isaac，headless）
      → 两个 unix socket 出现、主循环打出 1Hz 关节日志
      → 起只有 sim_bridge 的容器，等两条通道连上
      → /joint_states 收到 7 维、/camera/front/image_raw 是 1280x720

不做机械臂动作、不摆物体、不录制。跑法（需 GPU + conda robot_sim）：

    RUN_L3=1 python3 -m pytest --noconftest tests/integration/test_sim_smoke.py -s

默认 skip。Isaac 独占显存，检测到已有 sim_app 在跑会直接跳过而不是抢卡。
宿主侧的启停逻辑在 sim_harness.py，正式 L3 与本文件共用。
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

import sim_harness as h

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "tests" / "integration" / "_artifacts_smoke"
RUN_DIR = ART / "run"
SIM_LOG = ART / "sim_app.log"
SCENE_L3 = ART / "scene_l3.yaml"

PY_ROBOT_SIM = os.environ.get(
    "ROBOT_SIM_PY",
    "/home/tongou.wei/Software/anaconda3/envs/robot_sim/bin/python",
)
DRIVER_IMAGE = "alicia/driver:1.0"
C_DRIVER = "alicia_l3_driver"

# 独立 domain：不能和 L2（177）或正在手工调试的仿真串话
DOMAIN = "178"
# Isaac 首次启动要加载舞台和资产，40~90 秒是常态，冷缓存时更久
SIM_TIMEOUT_S = float(os.environ.get("L3_SIM_TIMEOUT_S", "240"))

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_L3") != "1",
    reason="L3 smoke 会真起 Isaac 独占 GPU，设置 RUN_L3=1 才执行",
)


def _start_bridge() -> None:
    """起一个只跑 sim_bridge 的 driver 容器。

    刻意不把 orchestrator/expert/detector 一起拉起来：smoke 只回答「Isaac 到
    ROS 这条链路通不通」，任何多余节点失败都会把这个结论搅浑。bridge 在前台
    跑，节点挂掉容器就退出，后面 exec 失败能直接暴露问题。

    `alicia_interfaces` 按需构建：build/install 是可丢弃产物（清理 artifacts
    时删过），有就跳过，没有就现场 colcon build，只花几秒。

    `--ipc host` 必须有：profile 让 FastDDS 建 64MB 的 SHM 段，而容器默认
    `/dev/shm` 只有 64MB，连一个段都放不下，日志会打
    `Failed to create segment ... SHM Transport is not supported` 并静默退回
    UDP。共享宿主 IPC 后才是真正测到 profile 生效的那条路径。
    """
    # 上次崩溃留下的同名容器会让 docker run 直接报 name 冲突
    h.docker("rm", "-f", C_DRIVER)

    cmd = (
        "source /opt/ros/humble/setup.bash && "
        f"cd {ROOT}/ros2_ws && "
        "{ [ -d install/alicia_interfaces/share/alicia_interfaces ] || "
        "colcon build --packages-select alicia_interfaces "
        f"--log-base {ROOT}/logs/colcon ; }} && "
        f"source {ROOT}/ros2_ws/install/setup.bash && "
        f"cd {ROOT} && "
        "python3 ros2_ws/src/sim_bridge/sim_bridge.py --ros-args "
        f"-p sim_cmd_sock:={RUN_DIR}/sim_cmd.sock "
        f"-p sim_state_sock:={RUN_DIR}/sim_state.sock"
    )
    out = h.docker(
        "run",
        "-d",
        "--name",
        C_DRIVER,
        "--network",
        "host",
        "--ipc",
        "host",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        f"ROS_DOMAIN_ID={DOMAIN}",
        "-e",
        # 2.7MB 单帧走默认 SHM 段会回退 UDP 分片，这里读的是宿主挂载的副本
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
        pytest.fail(f"bridge 容器启动失败：{out.stderr}")


def _ros2(*args: str, timeout: float = 25.0) -> subprocess.CompletedProcess:
    """在 bridge 容器里执行一条 ros2 CLI。

    容器和宿主挂的是同一个绝对路径，`install/setup.bash` 两边一致；source
    要在 `bash -lc` 里做，`docker exec` 不会自己读环境。
    """
    inner = (
        "source /opt/ros/humble/setup.bash && "
        f"source {ROOT}/ros2_ws/install/setup.bash 2>/dev/null; "
        f"ros2 {' '.join(args)}"
    )
    return h.docker("exec", C_DRIVER, "bash", "-lc", inner, timeout=timeout)


def _wait_field(topic: str, field: str, timeout: float) -> str:
    """轮询某话题的单个字段，直到拿到非空值，返回其文本。

    用 `--field` 而不是整条 echo：Image 的 data 有 2.7MB，整条打印既慢又
    占内存。`best_effort` 是为了兼容相机话题的 QoS——可靠订阅者配
    best_effort 发布者会直接不匹配；对可靠发布者则两种都兼容。

    每次 echo 都是一次新的 DDS 发现，discovery 没完成时命令会非零退出，
    所以这里按轮询重试；单次 exec 超时也只当作「还没好」继续等。
    """
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            out = _ros2(
                "topic",
                "echo",
                topic,
                "--once",
                "--qos-reliability",
                "best_effort",
                "--field",
                field,
                timeout=20.0,
            )
        except subprocess.TimeoutExpired:
            continue
        # --field 的输出末尾会跟一行 `---`（消息分隔符），直接转 int/float
        # 会失败；这里按行过滤掉分隔符再返回。
        text = "\n".join(
            line for line in (out.stdout or "").splitlines() if line.strip() != "---"
        ).strip()
        if out.returncode == 0 and text:
            return text
        last = (out.stderr or "").strip() or (out.stdout or "").strip() or last
        time.sleep(1.0)
    pytest.fail(f"等 {topic} 的 {field} 超时（{timeout:.0f}s）：{last}")


def test_boot_chain() -> None:
    """真 Isaac → bridge → ROS 话题，整条启动链路打通。

    断言只落在「链路」上：joint_states 是 7 维、front 图是 1280x720、
    camera_info 对得上。不做任何动作，也不看像素内容——图像全黑是渲染/相机
    的问题，属于 L1，smoke 先保证数据流本身是通的。
    """
    h.preflight(PY_ROBOT_SIM, DRIVER_IMAGE)
    h.prepare(ROOT, ART, RUN_DIR, SCENE_L3, SIM_LOG)
    proc = h.start_sim(PY_ROBOT_SIM, ROOT, SCENE_L3, SIM_LOG)
    try:
        h.wait_sim_ready(proc, SIM_LOG, RUN_DIR, SIM_TIMEOUT_S)
        _start_bridge()

        # bridge 主动连两条 unix socket，连上后 sim_app 各打一行日志。
        # 这一步过了才说明 socket 路径、bridge 参数、文件权限都对。
        deadline = time.time() + 60.0
        while time.time() < deadline:
            log = SIM_LOG.read_text(encoding="utf-8", errors="replace")
            if (
                "[sim_app] cmd 通道已连接" in log
                and "[sim_app] state 通道已连接" in log
            ):
                break
            if proc.poll() is not None:
                pytest.fail(
                    f"sim_app 在 bridge 连接期间退出（exit={proc.returncode}）：\n"
                    + "\n".join(log.splitlines()[-40:])
                )
            time.sleep(1.0)
        else:
            pytest.fail(
                "60s 内 bridge 没连上 sim_app 的两条通道，日志末尾：\n"
                + "\n".join(log.splitlines()[-40:])
            )

        # --field 对 float64[] 输出的是 Python repr：array('d', [0.03, ...])，
        # 前后还可能混进 FastDDS 的告警行（含时间戳），只认 array 里那段
        pos = _wait_field("/joint_states", "position", 60.0)
        m = re.search(r"array\('d', \[([^\]]*)\]\)", pos)
        assert m, f"解析不了 joint_states.position：{pos!r}"
        joints = [float(v) for v in m.group(1).split(",")]
        assert len(joints) == 7, f"joint_states 应是 7 维，实际 {len(joints)}：{pos!r}"

        width = int(_wait_field("/camera/front/image_raw", "width", 60.0))
        height = int(_wait_field("/camera/front/image_raw", "height", 60.0))
        assert (width, height) == (1280, 720), (
            f"front 分辨率 {width}x{height}，配置是 1280x720"
        )

        # 内参和图像分开两条消息，宽高不一致说明它们没配到同一路相机
        info_w = int(_wait_field("/camera/front/camera_info", "width", 60.0))
        assert info_w == width, f"camera_info 宽 {info_w} != 图像宽 {width}"

        log = SIM_LOG.read_text(encoding="utf-8", errors="replace")
        assert "Traceback" not in log, "sim_app 日志里有 Traceback：\n" + "\n".join(
            log.splitlines()[-40:]
        )
    finally:
        h.docker("rm", "-f", C_DRIVER)
        h.stop_sim(proc)
