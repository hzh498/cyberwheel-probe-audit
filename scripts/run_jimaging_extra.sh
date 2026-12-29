#!/usr/bin/env bash
# Journal of Imaging 投稿前的审稿补充实验（2026-12-12，Astra6.3 审稿意见第 1、2、3、5 条）。
# 用法（在 deception/ 目录下）：bash code/run_jimaging_extra.sh eval   # 评测（几分钟）
#                               bash code/run_jimaging_extra.sh train  # 确定性重训（约 1 小时）
# 输出 results/jimg_*.jsonl（逐局保存）。所有评测：修复后模拟器、真实命名、200 局配对。
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
mkdir -p logs results
. $ROOT/.venv/bin/activate
export WANDB_MODE=disabled OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=$ROOT/cyberwheel
FIX=../cw_fixed/cyberwheel/data/models
EV="python -u ../code/eval_defense.py --decoy-names realistic --episodes 200 --per-episode"

ev() {  # $1=输出名，其余为参数
  local out=$1; shift
  (cd $ROOT/cyberwheel && $EV --out $ROOT/results/jimg_$out.jsonl "$@" > $ROOT/logs/jimg_$out.log 2>&1)
  echo "done $out $(date +%T)"
}
export -f ev; export ROOT FIX EV

if [ "${1:-eval}" = eval ]; then
  rm -f results/jimg_*.jsonl
  cat > /tmp/jimg_tasks.txt <<EOF
alert15 --fix-sweep --blue ahead:5:5:1:al=1 --blue ahead:5:5:0.5:al=1 --blue ahead:5:5:0.2:al=1 --blue ahead:5:5 --blue ahead:6:6 --blue static:dmz_subnet:5 --blue static:dmz_subnet:6 --red official --red late --red bfs
alert100 --network 100-host-network.yaml --fix-sweep --blue ahead:5:2:1:al=1 --blue ahead:5:2:0.5:al=1 --blue ahead:5:2:0.2:al=1 --blue ahead:5:2:0.5 --blue ahead:5:2:0.2 --blue ahead:10:10:1:al=1 --blue ahead:20:20:1:al=1 --red official --red late --red bfs
capnm --fix-sweep --leak-mask --no-remove --cap-mask --blue ppo:$FIX/capnm_aligned_s1/blue_agent.pt --blue ppo:$FIX/capnm_aligned_s2/blue_agent.pt --blue ppo:$FIX/capnm_aligned_s3/blue_agent.pt --red official --red late --red bfs
mask_ctrl --fix-sweep --no-remove --cap-mask --blue random --blue ppo:cyberwheel/data/models/official_s1/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s2/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s3/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s1/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s2/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s3/blue_agent.pt --red official --red late --red bfs
mask_ctrl_greedy --fix-sweep --no-remove --cap-mask --greedy --blue ppo:cyberwheel/data/models/official_s1/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s2/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s3/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s1/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s2/blue_agent.pt --blue ppo:$FIX/fixed_aligned_s3/blue_agent.pt --red official --red late --red bfs
capn --fix-sweep --no-remove --cap-mask --blue ppo:$FIX/capn_aligned_s1/blue_agent.pt --blue ppo:$FIX/capn_aligned_s2/blue_agent.pt --blue ppo:$FIX/capn_aligned_s3/blue_agent.pt --blue ppo:$FIX/capn_aligned_s4/blue_agent.pt --blue ppo:$FIX/capn_aligned_s5/blue_agent.pt --red official --red late --red bfs
capn_greedy --fix-sweep --no-remove --cap-mask --greedy --blue ppo:$FIX/capn_aligned_s1/blue_agent.pt --blue ppo:$FIX/capn_aligned_s2/blue_agent.pt --blue ppo:$FIX/capn_aligned_s3/blue_agent.pt --blue ppo:$FIX/capn_aligned_s4/blue_agent.pt --blue ppo:$FIX/capn_aligned_s5/blue_agent.pt --red official --red late --red bfs
fixed_rule --fix-sweep --blue predeploy:dmz_subnet:6 --blue predeploy:dmz_subnet:5 --blue none --red official --red late --red bfs
sim_orig --blue none --blue ppo:cyberwheel/data/models/official_s1/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s2/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s3/blue_agent.pt --red official --red late
sim_fixed --fix-sweep --blue none --blue ppo:cyberwheel/data/models/official_s1/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s2/blue_agent.pt --blue ppo:cyberwheel/data/models/official_s3/blue_agent.pt --red official --red late
EOF
  sed "s#\$FIX#$FIX#g" /tmp/jimg_tasks.txt | xargs -P 10 -L 1 bash -c 'ev "$@"' _
  echo "=== eval all done $(date)"
fi

if [ "${1:-eval}" = train ]; then
  # 确定性重训：设置 CYBERWHEEL_DETERMINISTIC=1，使 Cyberwheel 训练器真正调用 set_seed(seed)。
  # det_free = 官方动作空间（删除自由、上限扣分）；det_capn = 删除掩码 + 上限掩码。对齐奖励、修复后模拟器。
  # detchk_a/b：同一种子、同一条件各训 20 万步，比较模型是否逐字节相同，检验确定性是否生效。
  one() {
    C=$1; S=$2; STEPS=$3; NAME=$4
    case $C in free) F="" ;; capn) F="--no-remove --cap-mask" ;; esac
    export CYBERWHEEL_DETERMINISTIC=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    M=$ROOT/cw_fixed/cyberwheel/data/models/$NAME/blue_agent.pt
    cd $ROOT/cw_fixed
    echo "=== $NAME train start $(date +%T)"
    python ../code/train_pop.py --pop official $F train art_agent_vs_rl_blue_aligned.yaml \
      --experiment-name $NAME --seed $S --network-config 15-host-network.yaml \
      --total-timesteps $STEPS --num-envs 20 --num-saves 10 2>&1 | grep -vE "Warning|warn" > $ROOT/logs/train_$NAME.log
    echo "=== $NAME train end $(date +%T) $(md5sum $M 2>/dev/null | cut -c1-8)"
    [ "$STEPS" -lt 1000000 ] && return
    cd $ROOT/cyberwheel
    for G in "" "--greedy"; do
      python -u ../code/eval_defense.py --fix-sweep $F $G --decoy-names realistic --episodes 200 --per-episode \
        --out $ROOT/results/jimg_train_$NAME.jsonl --blue ppo:$M --red official --red bfs --red late > /dev/null 2>&1
    done
    echo "=== $NAME eval end $(date +%T)"
  }
  export -f one
  printf "%s\n" "capn 1 200000 detchk_a" "capn 1 200000 detchk_b" \
    "free 1 5000000 det_free_aligned_s1" "free 2 5000000 det_free_aligned_s2" "free 3 5000000 det_free_aligned_s3" \
    "capn 1 5000000 det_capn_aligned_s1" "capn 2 5000000 det_capn_aligned_s2" "capn 3 5000000 det_capn_aligned_s3" \
    | xargs -P 8 -L 1 bash -c 'one $0 $1 $2 $3'
  echo "=== train all done $(date)"
fi
