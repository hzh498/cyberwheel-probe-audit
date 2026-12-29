#!/usr/bin/env bash
# 训练干预（奖励 × 模拟器 × 对手种群）得到的 PPO 模型，在原版和修复后的模拟器上各评一遍。
# 用法（在 cyberwheel 仓库根目录）：
#   bash ../code/run_trained15.sh <输出名> <模型路径1> [模型路径2 ...]
# 输出 ../results/<输出名>_orig.jsonl（原版模拟器）和 ../results/<输出名>_fix.jsonl（修复后）。
# fail3 在 Cyberwheel 里和 official 结果相同（见 02 第 5.3 节），这里不再评。
# EXTRA 传给 eval_defense.py 的额外参数，例如 EXTRA=--leak-mask（评测时也加泄露约束）。
set -uo pipefail
OUTNAME=$1; shift
EPIS=${EPIS:-200}
. ../.venv/bin/activate
export WANDB_MODE=disabled
BLUES=""
for M in "$@"; do BLUES="$BLUES --blue ppo:$M"; done
REDS="--red official --red bfs --red late --red name --red late_name --red oracle"
for SIM in fix orig; do
  FIXFLAG=""; [ $SIM = fix ] && FIXFLAG="--fix-sweep"
  for NAMES in realistic uuid; do
    python -u ../code/eval_defense.py $FIXFLAG ${EXTRA:-} --decoy-names $NAMES --episodes $EPIS \
      --out ../results/${OUTNAME}_${SIM}.jsonl $BLUES $REDS 2>&1 | grep -E "^\[|Error|Traceback"
  done
done
echo "=== done $(date)"
