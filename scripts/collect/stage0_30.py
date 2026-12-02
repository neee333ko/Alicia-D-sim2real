#!/usr/bin/env python3
"""stage0_30.py — 固定位姿采 30 条专家轨迹，用于「过拟合单轨迹」的最小实验。

任务定义直接读 `task.yaml`，只覆盖四处：

  - `expert.count = 30`
  - `expert.radius_m = 0`   （stage0 不做位置随机化）
  - `spawn.randomization.stage0` 全部归零（朝向也固定）
  - `data.root / demos_dir` 指到 `datasets/stage0_30`

其余（物体尺寸、杯子位置、专家轨迹 sequence、判定阈值）与生产配置一致，
不复制一份参数表，避免和生产漂移。

跑法（宿主，GPU 空闲）：

    python3 scripts/collect/stage0_30.py

可选：

    L3_GPU=2 TRIALS=30 python3 scripts/collect/stage0_30.py
    python3 scripts/collect/stage0_30.py --force   # 覆盖已有采集目录

产物：

    datasets/stage0_30/
      demos/            LeRobot 数据集（meta / data / videos）
      logs/             节点日志、expert_run_*.json
      run/              socket
      scene.yaml        Isaac 配置（只改 socket 路径）
      task.yaml         本次使用的任务定义
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "integration"))

import sim_harness as h  # noqa: E402

OUT = ROOT / "datasets" / "stage0_30"
LOG_DIR = OUT / "logs"
RUN_DIR = OUT / "run"
SIM_LOG = LOG_DIR / "sim_app.log"
SCENE = OUT / "scene.yaml"
TASK = OUT / "task.yaml"
DETECTOR = OUT / "detector.yaml"
DATASET = OUT / "demos"

PY_ROBOT_SIM = os.environ.get(
    "ROBOT_SIM_PY",
    "/home/tongou.wei/Software/anaconda3/envs/robot_sim/bin/python",
)
DRIVER_IMAGE = "alicia/driver:1.0"
RECORDER_IMAGE = "alicia/recorder:1.0"
C_DRIVER = "alicia_collect_driver"
C_RECORDER = "alicia_collect_recorder"

# 与 L2(177)/smoke(178)/L3(179) 错开
DOMAIN = "181"
TRIALS = int(os.environ.get("TRIALS", "30"))
SIM_TIMEOUT_S = float(os.environ.get("COLLECT_SIM_TIMEOUT_S", "240"))

# 采集用 ground_truth 判定，忽略图像阈值部分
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


def _check(force: bool) -> None:
    """跑之前确认环境和输出目录。

    采集结果要拿去训练，所以默认不覆盖已有数据集；确认要重采再传 --force。
    """
    if not Path(PY_ROBOT_SIM).is_file():
        raise SystemExit(f"找不到 robot_sim 解释器：{PY_ROBOT_SIM}")

    images = h.docker("images", "--format", "{{.Repository}}:{{.Tag}}")
    have = set((images.stdout or "").split())
    missing = [i for i in (DRIVER_IMAGE, RECORDER_IMAGE) if i not in have]
    if missing:
        raise SystemExit(f"镜像不存在：{missing}")

    busy = h.docker("ps", "--format", "{{.Names}}")
    leftover = [
        n for n in (C_DRIVER, C_RECORDER) if n in (busy.stdout or "").split()
    ]
    if leftover:
        raise SystemExit(f"已有同名容器在跑：{leftover}，先 docker rm -f")

    sim = subprocess.run(
        ["pgrep", "-af", "sim_app/sim_app.py"], capture_output=True, text=True
    )
    if sim.stdout.strip():
        raise SystemExit("已有 sim_app 在跑：\n" + sim.stdout.strip())

    if (DATASET / "meta" / "info.json").is_file() and not force:
        raise SystemExit(
            f"{DATASET} 已有数据集。确认重采请加 --force（会清空 {OUT}）"
        )


def _prepare() -> None:
    """清产物、生成本次 task.yaml 与 detector.yaml，再交给 harness 建 scene。

    `h.prepare()` 会 rmtree 整个 OUT，所以配置必须在它之后写。
    """
    h.prepare(ROOT, OUT, RUN_DIR, SCENE, SIM_LOG)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    task = yaml.safe_load((ROOT / "task.yaml").read_text(encoding="utf-8"))
    task["expert"]["count"] = TRIALS
    # stage0 半宽归零 = 位置/朝向都固定；radius_m 一并归零，作为兜底字段
    # 也不引入随机，保证配置读起来与行为一致。
    task["expert"]["radius_m"] = 0.0
    task["spawn"]["randomization"]["stage0"] = {
        "cube_x": 0.0,
        "cube_y": 0.0,
        "cube_yaw_deg": 0.0,
    }
    task["data"]["project_root"] = str(ROOT)
    task["data"]["root"] = str(OUT)
    task["data"]["demos_dir"] = DATASET.name
    task["data"]["demo_count"] = TRIALS
    TASK.write_text(
        yaml.safe_dump(task, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    DETECTOR.write_text(DETECTOR_YAML, encoding="utf-8")


def _run_trials() -> dict:
    """触发 /orch/start，等 orchestrator 写出完整 summary。"""
    started = time.time()
    out = h.ros2(
        C_DRIVER, ROOT, "service", "call", "/orch/start", "std_srvs/srv/Trigger",
        timeout=120.0,
    )
    if "success=True" not in (out.stdout or ""):
        raise RuntimeError(f"/orch/start 被拒：{out.stdout}{out.stderr}")

    def _summary() -> dict | None:
        for path in sorted(LOG_DIR.glob("expert_run_*.json"), reverse=True):
            if path.stat().st_mtime < started - 5:
                continue
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None  # 可能正写到一半
        return None

    return h.wait_until(
        _summary,
        # 每轮要等上一集回灌（几十秒），按试次数放大上限
        timeout=max(600.0, TRIALS * 180.0),
        interval=5.0,
        label="orchestrator 写出 summary",
    )


def _report(summary: dict) -> None:
    trials = summary.get("trials", [])
    success = summary.get("success", 0)
    print(f"\n完成：{success}/{len(trials)} 成功")
    for t in trials:
        if not t.get("success"):
            print(f"  失败 idx={t.get('index')} reason={t.get('reason')}")

    info_path = DATASET / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        print(
            f"数据集：{DATASET}\n"
            f"  episodes={info.get('total_episodes')} "
            f"frames={info.get('total_frames')} fps={info.get('fps')}"
        )
    else:
        print(f"没有找到数据集元信息：{info_path}")


def main() -> None:
    force = "--force" in sys.argv
    _check(force)
    _prepare()
    print(f"采集 {TRIALS} 条 → {DATASET}")

    sim = None
    summary = None
    try:
        sim = h.start_sim(PY_ROBOT_SIM, ROOT, SCENE, SIM_LOG)
        h.wait_sim_ready(sim, SIM_LOG, RUN_DIR, SIM_TIMEOUT_S)
        h.start_driver(
            ROOT, TASK, DETECTOR, LOG_DIR, RUN_DIR, DOMAIN, DRIVER_IMAGE, C_DRIVER
        )
        h.start_recorder(ROOT, TASK, DOMAIN, RECORDER_IMAGE, C_RECORDER)
        h.wait_until(
            lambda: bool(
                (h.read_status(C_DRIVER, ROOT, "/sim/status") or {}).get("readiness")
            )
            and bool(
                (h.read_status(C_DRIVER, ROOT, "/detector/status") or {}).get(
                    "readiness"
                )
            )
            and h.container_log_has(C_RECORDER, "recorder 启动"),
            timeout=300.0,
            interval=2.0,
            label="sim/detector 就绪且 recorder 已启动",
        )
        summary = _run_trials()
    finally:
        # 先 SIGTERM 停 recorder：finalize 只在这条路径里执行，直接 rm 会
        # 留下没有 footer 的 parquet。日志必须在 stop 之后再取——回灌和
        # finalize 的输出都在 SIGTERM 之后才打出来。
        h.stop_container(C_RECORDER, 300)
        out = h.docker("logs", C_RECORDER, timeout=60.0)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "node_recorder.log").write_text(
            (out.stdout or "") + (out.stderr or ""), encoding="utf-8"
        )
        h.docker("rm", "-f", C_RECORDER)
        h.docker("rm", "-f", C_DRIVER)
        if sim is not None:
            h.stop_sim(sim)

    if summary is not None:
        _report(summary)


if __name__ == "__main__":
    main()
