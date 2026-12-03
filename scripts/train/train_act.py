#!/usr/bin/env python3
"""train_act.py — 用 stage0_30 数据集训练 ACT 策略。

宿主机没有 lerobot（只装在镜像里），所以这里不 import 任何训练库：脚本负责
选卡、拼命令、起容器，训练本身交给镜像里的 lerobot-train。

用法：
    python3 scripts/train/train_act.py            # 正式训练
    python3 scripts/train/train_act.py --dry-run  # 只打印命令，不起容器

参数全部来自 task.yaml 的 train 段；数据集默认 datasets/stage0_30/demos，
可用 --dataset 覆盖。
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "alicia/policy:1.0"
# 权重/骨干缓存挂在宿主机固定目录：换容器不重下 resnet 预训练权重
CACHE = Path("/tmp/alicia_train_cache")


def load_config(dataset: Path | None) -> dict:
    """读 task.yaml，整理训练需要的全部参数。

    task.yaml 是采集/训练/评测共用的单一事实来源，这里只取 train 段和数据集
    路径，不在脚本里重复写 steps/lr。repo_id 用 local/<目录名>：lerobot 0.3
    要求传 repo_id，但配合 dataset.root 时只用于标识，不会去 Hub 拉。
    """
    task = yaml.safe_load((ROOT / "task.yaml").read_text(encoding="utf-8"))
    train = task.get("train") or {}
    data_root = dataset if dataset else ROOT / "datasets" / "stage0_30" / "demos"
    if not (data_root / "meta" / "info.json").is_file():
        raise SystemExit(f"数据集不存在或缺少 meta/info.json：{data_root}")

    return {
        "dataset_root": data_root,
        "repo_id": f"local/{data_root.parent.name}",
        "output_dir": Path(train.get("ckpt_dir", ROOT / "checkpoints" / "act_v1")),
        "policy": train.get("policy", "act"),
        "steps": int(train.get("steps", 30000)),
        "batch_size": int(train.get("batch_size", 32)),
        "lr": float(train.get("lr", 1e-5)),
        "save_freq": int(train.get("save_every", 3000)),
        "num_workers": int(train.get("num_workers", 4)),
    }


def pick_gpu() -> str:
    """TRAIN_GPU 优先，否则挑剩余显存最多的一张卡。

    这台机器多卡共用，写死 0 号经常撞上别人的任务；查询失败退回 "0"，
    交给 docker/CUDA 自己报错。
    """
    env = os.environ.get("TRAIN_GPU")
    if env:
        return env
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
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


def build_command(cfg: dict, gpu: str) -> list[str]:
    """拼出完整的 docker run 命令。

    两个镜像环境补丁：
      - 缺 gymnasium（lerobot-train 的 import 链要），启动前按需装一次；
      - torchcodec 加载失败，视频解码改用 pyav（已用本数据集验证可读）。
    数据、输出、缓存都用仓库绝对路径挂载，容器内外路径一致。
    """
    root = str(ROOT)
    cache = str(CACHE)
    train = " ".join(
        [
            "lerobot-train",
            f"--dataset.repo_id={cfg['repo_id']}",
            f"--dataset.root={cfg['dataset_root']}",
            "--dataset.video_backend=pyav",
            f"--policy.type={cfg['policy']}",
            "--policy.device=cuda",
            f"--policy.optimizer_lr={cfg['lr']}",
            f"--output_dir={cfg['output_dir']}",
            "--job_name=act_stage0_30",
            f"--batch_size={cfg['batch_size']}",
            f"--steps={cfg['steps']}",
            f"--save_freq={cfg['save_freq']}",
            "--log_freq=100",
            # eval 需要真环境，这一步只做离线训练；评测由 orchestrator 的 eval 模式负责
            "--eval_freq=0",
            f"--num_workers={cfg['num_workers']}",
            "--seed=0",
            "--wandb.enable=false",
            "--save_checkpoint=true",
        ]
    )
    inner = "python3 -c 'import gymnasium' 2>/dev/null || pip install -q gymnasium; " + train
    return [
        "docker", "run", "--rm",
        "--gpus", f"device={gpu}",
        # 多进程 dataloader 走共享内存，默认 64MB 不够
        "--ipc", "host",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "PYTHONUNBUFFERED=1",
        # 720p 输入下 ACT 的注意力很容易碎片化，开这个能少浪费一点显存
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e", f"TORCH_HOME={cache}/torch",
        "-e", f"HF_HOME={cache}/hf",
        "-v", f"{root}:{root}",
        "-v", f"{cache}:{cache}",
        "-w", root,
        IMAGE,
        "bash", "-lc", inner,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="用 stage0_30 训练 ACT")
    parser.add_argument("--dataset", type=Path, help="数据集根目录（含 meta/info.json）")
    parser.add_argument("--steps", type=int, help="覆盖 task.yaml 的步数（冒烟用）")
    parser.add_argument("--batch-size", type=int, help="覆盖 task.yaml 的 batch（720p 下 32 会 OOM）")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = parser.parse_args()

    cfg = load_config(args.dataset)
    if args.steps:
        cfg["steps"] = args.steps
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    gpu = pick_gpu()
    cmd = build_command(cfg, gpu)

    print(f"GPU: {gpu}")
    print(f"数据集: {cfg['dataset_root']}")
    print(f"输出: {cfg['output_dir']}（{cfg['steps']} 步，batch {cfg['batch_size']}）")
    print("命令:", " ".join(shlex.quote(c) for c in cmd))
    if args.dry_run:
        return 0

    # 只建父目录：lerobot 的 validate() 要求输出目录本身不存在（resume=False
    # 时拒绝覆盖），建了反而会直接报 FileExistsError。
    cfg["output_dir"].parent.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
