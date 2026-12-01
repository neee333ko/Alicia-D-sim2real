#!/usr/bin/env python3
"""sim_harness.py — 在宿主上起真 Isaac 的公共件。

smoke（只验证启动链路）和正式 L3（专家轨迹 + 物理 + 判定）共用这一份：
Isaac 的启动条件很苛刻（干净环境、独占 GPU、进程组收尾），写两遍迟早漂移。

这里只管「宿主上的 sim_app」：起进程、等就绪、杀掉。容器、ROS 话题断言
留给各自的测试文件，因为它们对容器的要求不一样。
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest
import yaml


def docker(*args: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout
    )


def preflight(py_robot_sim: str, image: str) -> None:
    """跑之前确认这台机器真的能起 Isaac，条件不满足就 skip 而不是 fail。

    三条硬条件：robot_sim 解释器在、镜像在、没有别的 sim_app 在占卡。
    再加一条软检查：nvidia-smi 能报出可用显存。Isaac 起一次 40~90 秒且独占
    显存，与其跑到一半 OOM 或两个 Kit 抢同一张卡，不如在这里明确跳过。

    镜像缺失用 fail 而不是 skip：那是本仓库该构建的东西，跳过会把配置问题
    藏起来；解释器/GPU 属于机器环境，缺了跳过是合理的。
    """
    if not Path(py_robot_sim).is_file():
        pytest.skip(f"找不到 robot_sim 解释器：{py_robot_sim}")

    images = docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    if image not in set((images.stdout or "").split()):
        pytest.fail(f"镜像不存在：{image}，先构建再跑 L3")

    # 只认真正的 sim_app，fake_sim_app.py 里也含 sim_app.py 子串
    busy = subprocess.run(
        ["pgrep", "-af", "sim_app/sim_app.py"], capture_output=True, text=True
    )
    if busy.stdout.strip():
        pytest.skip("已有 sim_app 在跑，L3 需要独占 GPU：\n" + busy.stdout.strip())

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if gpu.returncode != 0 or not (gpu.stdout or "").strip():
        pytest.skip(f"nvidia-smi 不可用：{(gpu.stderr or '').strip()}")


def pick_gpu() -> str:
    """挑剩余显存最多的那张卡，返回 nvidia-smi 的物理编号。

    这台机器多卡共用，写死 GPU 0 经常撞上别人的任务。查询失败返回 "0" 让
    Isaac 自己试——preflight 已经确认 nvidia-smi 可用，正常走不到这个分支。
    """
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    best, best_free = "0", -1
    for line in (out.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            free = int(float(parts[1]))
        except ValueError:
            continue
        if free > best_free:
            best, best_free = parts[0], free
    return best


def prepare(
    repo_root: Path, art: Path, run_dir: Path, scene_out: Path, sim_log: Path
) -> None:
    """清空上次产物，并生成一份只改 socket 路径的 scene.yaml。

    不直接改 sim_app/scene.yaml：那份的 socket 在 /tmp 下，手工调试的 Isaac
    可能正连着它，测试不能去抢。做法是读出原文件、只替换 socket 两个键、
    再写进 artifacts——其余字段（相机内外参、可达域、home 姿态）原样保留，
    测试和生产不会因为两份配置各改各的而漂移。

    yaml.safe_dump 会丢掉原文件的注释，这是刻意的：这份是临时配置，改完就删。
    """
    shutil.rmtree(art, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    src = repo_root / "sim_app" / "scene.yaml"
    scene = yaml.safe_load(src.read_text(encoding="utf-8"))
    scene["socket"] = {
        "cmd": str(run_dir / "sim_cmd.sock"),
        "state": str(run_dir / "sim_state.sock"),
    }
    scene_out.write_text(
        yaml.safe_dump(scene, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    sim_log.touch()


def start_sim(
    py_robot_sim: str, repo_root: Path, scene: Path, sim_log: Path
) -> subprocess.Popen:
    """起真 Isaac（headless），返回进程句柄。

    必须用干净环境（等价于 `env -i`）：这台机器上系统 `/usr/lib` 里的
    libstdc++ 比 conda 里的老，带着宿主 shell 的 `LD_LIBRARY_PATH` 进
    isaacsim 会直接 `GLIBCXX_x.x.x not found`。所以只传 conda bin 的 PATH
    加 Isaac 必须的几个变量，代理和 DISPLAY 一概不给（headless 不需要，
    代理还会让 Kit 的本地服务走外网）。

    `start_new_session=True` 对应 `setsid`：Isaac 会拉起一堆子进程，收尾时
    必须按进程组整体杀，只 kill 父进程会留下占显存的孤儿。

    GPU 从 `L3_GPU` 取，没给就挑显存最多的一张；映射成容器视角的 cuda:0。
    """
    gpu = os.environ.get("L3_GPU") or pick_gpu()
    env = {
        "PATH": os.path.dirname(py_robot_sim) + ":/usr/local/bin:/usr/bin:/bin",
        "HOME": os.path.expanduser("~"),
        # Kit 首次启动要交互式接受 EULA，headless 下缺这个会停在许可证页
        "OMNI_KIT_ACCEPT_EULA": "YES",
        # 系统里装了重复的 NVIDIA ICD，不指定会枚举到软渲染
        "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
        "CUDA_VISIBLE_DEVICES": gpu,
        "PYTHONUNBUFFERED": "1",
    }
    log = open(sim_log, "a", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        [
            py_robot_sim,
            str(repo_root / "sim_app" / "sim_app.py"),
            "--headless",
            "--config",
            str(scene),
        ],
        cwd=str(repo_root),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    # 日志句柄要活到进程退出，挂到 proc 上防止被 GC 关掉
    proc.log = log  # type: ignore[attr-defined]
    return proc


def wait_sim_ready(
    proc: subprocess.Popen, sim_log: Path, run_dir: Path, timeout: float
) -> None:
    """等到「场景建完、主循环已经在跑」。

    判据是日志里出现第一行 `[sim_app] q(rad)=`：它在 run() 的 1Hz 打印里，
    出现时说明 sim.reset()、关节读取、相机注册都已经过了。只看 socket 文件
    不够——Server 在 Scene 之前就 bind 了，那一刻相机还没进渲染管线，收到的
    图像全是空帧。

    逐块读日志而不是每秒重读整个文件：Kit 的输出能到几十 MB，循环里重复
    read_text 既慢又占内存。最后 40 行留着，超时/崩溃时一起打出来定位。
    """
    cmd_sock = run_dir / "sim_cmd.sock"
    state_sock = run_dir / "sim_state.sock"
    deadline = time.time() + timeout
    tail: list[str] = []
    ready = False

    with open(sim_log, encoding="utf-8", errors="replace") as f:
        while time.time() < deadline:
            chunk = f.read()
            if chunk:
                for line in chunk.splitlines():
                    if "[sim_app] q(rad)=" in line:
                        ready = True
                    tail.append(line)
                del tail[:-40]  # 只留最后 40 行，别让几十 MB 日志常驻内存

            if proc.poll() is not None:
                pytest.fail(
                    f"sim_app 提前退出（exit={proc.returncode}），日志末尾：\n"
                    + "\n".join(tail)
                )
            if ready and cmd_sock.exists() and state_sock.exists():
                return
            time.sleep(0.5)

    pytest.fail(f"等 sim_app 就绪超时（{timeout:.0f}s），日志末尾：\n" + "\n".join(tail))


def stop_sim(proc: subprocess.Popen) -> None:
    """按进程组杀 Isaac：SIGTERM 给 30 秒释放 PhysX/渲染，超时再 SIGKILL。

    Isaac 是 `start_new_session` 起的，进程组里还有 Kit 的子进程；只 kill
    父进程会留下占显存的孤儿，下一次 preflight 就会拦下整轮测试。无论前面
    断言怎么失败，这个函数都必须跑完。
    """
    pgid = None
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    try:
        proc.wait(timeout=30.0)
    except subprocess.TimeoutExpired:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            pass

    log = getattr(proc, "log", None)
    if log is not None:
        log.close()
