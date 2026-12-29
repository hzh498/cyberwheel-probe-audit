#!/usr/bin/env bash
# 审稿补充实验（2026-12-10）：脚本化防守方的逐局评测，用来算预警提前量、
# 上游版 Ahead（只往不含真实服务器的子网部署）和误报注入。
# 用法（在 cyberwheel 仓库根目录）：bash ../code/run_review_scripted.sh
# 输出 ../results/review15_scripted.jsonl、../results/review100_scripted.jsonl（含逐局 rows）。
set -uo pipefail
. ../.venv/bin/activate
export WANDB_MODE=disabled PYTHONPATH=$(pwd)  # 仓库没有装进虚拟环境，评测脚本要从这里导入 cyberwheel
EPIS=${EPIS:-200}
COMMON="--fix-sweep --decoy-names realistic --episodes $EPIS --per-episode"

# ---- 15 主机网络（官方配置，上限 5，实际可放 6）
B15=""
for B in none random static:dmz_subnet:5 static:dmz_subnet:6 static:user_subnet1:5 static:server_subnet1:5 \
         ahead:5:5 ahead:6:6 ahead:5:5:up=1 ahead:6:6:up=1 \
         ahead:5:5:fp=0.01 ahead:5:5:fp=0.05 ahead:5:5:fp=0.1 ahead:5:5:fp=0.2; do
  B15="$B15 --blue $B"
done
python -u ../code/eval_defense.py $COMMON --network 15-host-network.yaml \
  --out ../results/review15_scripted.jsonl $B15 --red official --red bfs --red late 2>&1 | grep -E "^\[|Error|Traceback" &

# ---- 100 主机网络（上限放宽到 50 的配置；脚本化防守方自己控制部署数）
D10="dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2"
P8="dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+user_subnet1+user_subnet2"
P6="dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+user_subnet1+user_subnet2+subnet3+user_subnet1"
P4="dmz_subnet+dmz_subnet2+dmz_subnet+dmz_subnet2+user_subnet1+user_subnet2+subnet3+user_subnet1+user_subnet2+subnet3"
P2="dmz_subnet+dmz_subnet2+user_subnet1+user_subnet2+subnet3+user_subnet1+user_subnet2+subnet3+user_subnet1+user_subnet2"
P0="user_subnet1+user_subnet2+subnet3+user_subnet1+user_subnet2+subnet3+user_subnet1+user_subnet2+subnet3+user_subnet1"
B100=""
for B in none random \
         static:$D10:10 static:$P8:10 static:$P6:10 static:$P4:10 static:$P2:10 static:$P0:10 \
         static:$D10:20 static:$P8:20 static:$P6:20 static:$P4:20 static:$P2:20 static:$P0:20 \
         ahead:10:10 ahead:10:10:up=1 ahead:20:20 ahead:20:20:up=1 \
         ahead:10:10:fp=0.01 ahead:10:10:fp=0.05 ahead:10:10:fp=0.1 ahead:10:10:fp=0.2; do
  B100="$B100 --blue $B"
done
python -u ../code/eval_defense.py $COMMON --config art_agent_vs_rl_blue_k50.yaml --network 100-host-network.yaml \
  --out ../results/review100_scripted.jsonl $B100 --red official --red bfs --red late 2>&1 | grep -E "^\[|Error|Traceback" &
wait
echo "=== done $(date)"
