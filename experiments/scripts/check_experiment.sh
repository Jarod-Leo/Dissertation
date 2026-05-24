#!/usr/bin/env bash
# Single-check script for Vast.ai experiment
set -euo pipefail
HOST="${1:-209.137.198.14}"
PORT="${2:-30193}"
ssh -q -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p "$PORT" "root@$HOST" "
echo '=== STAGE ==='
ps aux | grep -E 'seq_trans|main\.py' | grep -v grep || echo 'IDLE'
echo '=== GPU ==='
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null || echo 'N/A'
echo '=== ALIGNED ==='
ls /workspace/Disssertation_v2/baselines/infogcn/data/ntu/*aligned* 2>/dev/null || echo 'NONE'
echo '=== EPOCHS ==='
grep -cE 'Eval epoch|Best accuracy' /workspace/Disssertation_v2/experiments/logs/infogcn_ntu60_cs.log 2>/dev/null || echo '0'
echo '=== LAST_LINE ==='
tail -1 /workspace/Disssertation_v2/experiments/logs/infogcn_ntu60_cs.log 2>/dev/null | cat -v | tail -c 300
" 2>&1
