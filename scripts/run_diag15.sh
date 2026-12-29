#!/usr/bin/env bash
# 15 主机网络上的失效诊断与通道干预（阶段二基线复现 + 诊断）。
# 用法：bash ../code/run_diag15.sh <实验名，例如 official_s1>   （在 cyberwheel 仓库根目录运行）
set -euo pipefail
EXP=${1:-official_s1}
EPIS=${EPIS:-200}
OUT=../results/diag15_${EXP}.jsonl
. ../.venv/bin/activate
export WANDB_MODE=disabled
MODEL=cyberwheel/data/models/${EXP}/blue_agent.pt
REDS="--red official --red bfs --red fail3 --red late --red name --red late_name --red oracle"
for NAMES in uuid realistic; do
  python ../code/eval_defense.py --decoy-names ${NAMES} --episodes ${EPIS} --out ${OUT} \
    --blue ppo:${MODEL} --blue none --blue random \
    --blue predeploy:server_subnet1:5 --blue reactive:server_subnet1:5 \
    ${REDS} 2>&1 | grep -E "^\[|Error|Traceback"
done
