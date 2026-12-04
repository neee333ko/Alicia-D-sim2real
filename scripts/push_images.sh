#!/usr/bin/env bash
# 把本地 alicia/* 镜像流式传到真机：docker save | gzip | ssh 'gunzip | docker load'。
#
# 不走 registry：省掉 Docker Hub 的上传时间和限流，也不需要 retag。
# 镜像只在真机的 docker 里落地，tag 保持原样（alicia/policy:1.0），代码不用改。
#
# 用法：
#   scripts/push_images.sh                  # 默认传真机评测必需的四个
#   scripts/push_images.sh policy           # 只传一个
#   scripts/push_images.sh driver camera    # 传多个
#   scripts/push_images.sh all              # base camera driver policy recorder
#
# 环境变量：
#   REMOTE=pi      ssh 别名，默认 pi（在 ~/.ssh/config 里配好 host/port/key）
#   TAG=1.0        镜像 tag
#
# 注意：管道是单向流，断了要整张重传（docker load 不支持续传）。

set -euo pipefail

REMOTE="${REMOTE:-pi}"
TAG="${TAG:-1.0}"

# 真机评测只需要这四个：policy 跑策略，driver 控机械臂，camera 出图，base 是依赖。
DEFAULT_IMAGES=(base camera driver policy)
ALL_IMAGES=(base camera driver policy recorder)

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -eq 0 ]]; then
    images=("${DEFAULT_IMAGES[@]}")
elif [[ $# -eq 1 && "$1" == "all" ]]; then
    images=("${ALL_IMAGES[@]}")
else
    images=()
    for arg in "$@"; do
        # 允许写成 policy / alicia/policy / alicia/policy:1.0
        name="${arg#alicia/}"
        name="${name%%:*}"
        images+=("$name")
    done
fi

echo "远端：$REMOTE    镜像 tag：$TAG"
echo "计划传输：${images[*]}"

# ---- 前置检查 --------------------------------------------------------------
if ! ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" true 2>/dev/null; then
    echo "连不上 $REMOTE。检查 ~/.ssh/config 与免密登录（ssh $REMOTE 'echo OK'）" >&2
    exit 1
fi

local_arch="$(uname -m)"
remote_arch="$(ssh "$REMOTE" uname -m)"
if [[ "$local_arch" != "$remote_arch" ]]; then
    echo "架构不一致：本机 $local_arch，远端 $remote_arch。镜像无法直接运行。" >&2
    exit 1
fi

for img in "${images[@]}"; do
    if ! docker image inspect "alicia/$img:$TAG" >/dev/null 2>&1; then
        echo "本地没有镜像 alicia/$img:$TAG" >&2
        exit 1
    fi
done

# ---- 传输 ------------------------------------------------------------------
# pv 可选：装了就能看进度和速率，没装直接跳过。
send() {
    local img="$1"
    if command -v pv >/dev/null 2>&1; then
        docker save "alicia/$img:$TAG" | gzip -1 | pv | ssh "$REMOTE" 'gunzip | docker load'
    else
        docker save "alicia/$img:$TAG" | gzip -1 | ssh "$REMOTE" 'gunzip | docker load'
    fi
}

for img in "${images[@]}"; do
    echo
    echo "==> alicia/$img:$TAG"
    if ! send "$img"; then
        echo "传输 $img 失败（连接中断或远端磁盘不足），重跑本脚本即可重传该镜像。" >&2
        exit 1
    fi
done

# ---- 校验 ------------------------------------------------------------------
echo
echo "远端镜像："
ssh "$REMOTE" "docker images --format '{{.Repository}}:{{.Tag}}\t{{.Size}}' | grep '^alicia/' || true"
