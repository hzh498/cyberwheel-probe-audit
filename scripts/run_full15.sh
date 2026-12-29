#!/usr/bin/env bash
# 15 主机网络上的完整评测套件：脚本化防守方（位置、时机、轮换）+ 若干 PPO 模型，7 种攻击者，2 种命名。
# 用法（在 cyberwheel 仓库根目录）：
#   FIX=1 bash ../code/run_full15.sh <输出名> <模型路径1> [模型路径2 ...]
# FIX=1 表示在修复了攻击者扫描缺陷的模拟器上评测（见 sim_fixes.py）；SCRIPTED=0 只评 PPO 模型。
set -uo pipefail
OUTNAME=$1; shift
EPIS=${EPIS:-200}
FIXFLAG=""; [ "${FIX:-0}" = 1 ] && FIXFLAG="--fix-sweep"
. ../.venv/bin/activate
export WANDB_MODE=disabled
BLUES=""
for M in "$@"; do BLUES="$BLUES --blue ppo:$M"; done
if [ "${SCRIPTED:-1}" = 1 ]; then
  S=server_subnet1; D=dmz_subnet; U=user_subnet1
  BLUES="--blue none --blue random $BLUES"
  BLUES="$BLUES --blue static:$S:5 --blue static:$D:5 --blue static:$U:5 --blue static:$D+$U:4 --blue static:$D+$U:6 --blue static:$D+$U+$S:6"
  BLUES="$BLUES --blue predeploy:$S:5 --blue predeploy:$D:5 --blue predeploy:$U:5 --blue predeploy:$D+$U:4 --blue predeploy:$D+$U+$S:6"
  BLUES="$BLUES --blue churn:$S:5:20 --blue churn:$S:5:5 --blue reactive:$S:5"
fi
REDS="--red official --red bfs --red fail3 --red late --red name --red late_name --red oracle"
for NAMES in uuid realistic; do
  python -u ../code/eval_defense.py $FIXFLAG --decoy-names $NAMES --episodes $EPIS \
    --out ../results/${OUTNAME}.jsonl $BLUES $REDS 2>&1 | grep -E "^\[|Error|Traceback"
done
echo "=== done $(date)"
