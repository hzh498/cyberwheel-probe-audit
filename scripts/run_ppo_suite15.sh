#!/usr/bin/env bash
# 对若干个 PPO 模型跑同一套攻击者 × 两种命名的评测（脚本化防守方不依赖模型，单独跑一次即可）。
# 用法：bash ../code/run_ppo_suite15.sh <输出名> <实验名1> [实验名2 ...]   （在 cyberwheel 仓库根目录运行）
# 例：  bash ../code/run_ppo_suite15.sh ppo15_official official_s1 official_s2 official_s3
set -euo pipefail
OUTNAME=$1; shift
EPIS=${EPIS:-200}
OUT=../results/${OUTNAME}.jsonl
. ../.venv/bin/activate
export WANDB_MODE=disabled
BLUES=""
for EXP in "$@"; do BLUES="$BLUES --blue ppo:cyberwheel/data/models/${EXP}/blue_agent.pt"; done
REDS="--red official --red bfs --red fail3 --red late --red name --red late_name --red oracle"
for NAMES in uuid realistic; do
  python -u ../code/eval_defense.py --decoy-names ${NAMES} --episodes ${EPIS} --out ${OUT} \
    ${BLUES} ${REDS} 2>&1 | grep -E "^\[|Error|Traceback"
done
