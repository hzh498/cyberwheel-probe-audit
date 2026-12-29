#!/usr/bin/env bash
# 审稿补充实验（2026-12-10）：位置观测对照 + 关键条件补种子。
# 用法（在 deception/ 目录下）：bash code/run_review_train.sh [并发数，默认 6]
# 条件（对齐奖励、修复后模拟器、官方攻击者、5M 步、20 个并行环境，与原实验相同）：
#   locf  观测加各子网诱饵数；删除自由、上限扣分（官方动作空间）    种子 1-5
#   locr  观测加各子网诱饵数；删除自由、上限掩码                     种子 1-5
#   locv  观测加各子网诱饵数；只允许有效删除、上限掩码               种子 1-5
#   capr / capv / capn  原有三种掩码条件（不加位置观测）              补种子 4、5
# 每个模型训练完立即评测：采样和取最大概率动作，对 official/bfs/late，逐局保存，
# 评测时用它训练时的掩码。输出 results/review_train.jsonl，训练日志 logs/train_<名字>.log。
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PAR=${1:-6}
mkdir -p logs results

flags() {  # 条件名 -> 训练/评测开关
  case $1 in
    locf) echo "--loc-obs" ;;
    locr) echo "--loc-obs --cap-mask" ;;
    locv) echo "--loc-obs --valid-remove --cap-mask" ;;
    capr) echo "--cap-mask" ;;
    capv) echo "--valid-remove --cap-mask" ;;
    capn) echo "--no-remove --cap-mask" ;;
  esac
}

one() {
  C=$1; S=$2; NAME=${C}_aligned_s$S; F=$(flags $C)
  . $ROOT/.venv/bin/activate
  export WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  M=$ROOT/cw_fixed/cyberwheel/data/models/$NAME/blue_agent.pt
  if [ ! -f "$M" ]; then
    cd $ROOT/cw_fixed
    echo "=== $NAME train start $(date)"
    python ../code/train_pop.py --pop official $F train art_agent_vs_rl_blue_aligned.yaml \
      --experiment-name $NAME --seed $S --network-config 15-host-network.yaml \
      --total-timesteps 5000000 --num-envs 20 --num-saves 10 2>&1 | grep -vE "Warning|warn" > $ROOT/logs/train_$NAME.log
    echo "=== $NAME train end $(date) $(md5sum $M 2>/dev/null | cut -c1-8)"
  fi
  cd $ROOT/cyberwheel
  export PYTHONPATH=$ROOT/cyberwheel
  EF=$F
  for G in "" "--greedy"; do
    python -u ../code/eval_defense.py --fix-sweep $EF $G --decoy-names realistic --episodes 200 --per-episode \
      --out $ROOT/results/review_train_$NAME.jsonl --blue ppo:$M --red official --red bfs --red late 2>&1 \
      | grep -E "^\[|Error|Traceback"
  done
  echo "=== $NAME eval end $(date)"
}
export -f one flags
export ROOT

# TASKS 环境变量可以指定任务清单（每行“条件 种子”），默认全部 21 个
if [ -n "${TASKS:-}" ]; then printf "%s\n" "$TASKS"; else
  for C in locr locv locf; do for S in 1 2 3 4 5; do echo "$C $S"; done; done
  for C in capr capv capn; do for S in 4 5; do echo "$C $S"; done; done
fi | xargs -P "$PAR" -L 1 bash -c 'one $0 $1'
cat results/review_train_*.jsonl > results/review_train.jsonl
echo "=== all done $(date)"
