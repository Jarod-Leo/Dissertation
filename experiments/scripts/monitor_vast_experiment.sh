#!/usr/bin/env bash
set -euo pipefail

INSTANCE_ID="${1:-37579765}"
SSH_HOST="${2:-209.137.198.14}"
SSH_PORT="${3:-30193}"
REMOTE_LOG="${4:-/workspace/Disssertation_v2/experiments/logs/infogcn_ntu60_cs.log}"
LOCAL_TRACKER="${5:-/mnt/e/Disssertation_v2/refine-logs/EXPERIMENT_TRACKER.md}"
POLL_INTERVAL="${6:-60}"
MAX_CHECKS="${7:-0}"
CHECK_COUNT=0

ssh_cmd() {
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes \
        -p "${SSH_PORT}" "root@${SSH_HOST}" "$@"
}

log_ts() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

detect_stage() {
    local procs
    procs=$(ssh_cmd "ps aux | grep -E 'get_raw_skes|get_raw_denoised|seq_transformation|main.py' | grep -v grep" 2>/dev/null || echo "")
    local log_tail
    log_tail=$(ssh_cmd "tail -20 ${REMOTE_LOG}" 2>/dev/null || echo "")
    local gpu_info
    gpu_info=$(ssh_cmd "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader" 2>/dev/null || echo "N/A")

    echo "--- Stage Detection ---"
    echo "Processes:"
    echo "${procs}"
    echo ""
    echo "Last 5 log lines:"
    echo "${log_tail}" | tail -5
    echo ""
    echo "GPU: ${gpu_info}"
    echo ""

    if echo "${procs}" | grep -q "main.py"; then
        echo "STAGE: TRAINING"
        local epoch_info
        epoch_info=$(echo "${log_tail}" | grep -iE "epoch|accuracy|loss" | tail -3)
        echo "Epoch metrics: ${epoch_info}"
    elif echo "${procs}" | grep -q "seq_transformation"; then
        echo "STAGE: SEQ_TRANSFORMATION"
    elif echo "${procs}" | grep -q "get_raw_denoised"; then
        echo "STAGE: DENOISING"
    elif echo "${procs}" | grep -q "get_raw_skes"; then
        echo "STAGE: RAW_SKES"
    else
        echo "STAGE: UNKNOWN or COMPLETED"
    fi
}

log_ts "Starting Vast.ai experiment monitor"
log_ts "Instance: ${INSTANCE_ID} | Interval: ${POLL_INTERVAL}s"
log_ts "Remote log: ${REMOTE_LOG}"
log_ts "Local tracker: ${LOCAL_TRACKER}"
echo ""

while true; do
    CHECK_COUNT=$((CHECK_COUNT + 1))
    log_ts "=== Check #${CHECK_COUNT} ==="

    if ! detect_stage; then
        log_ts "ERROR: Monitor failed. Will retry."
    fi

    if [ "${MAX_CHECKS}" -gt 0 ] && [ "${CHECK_COUNT}" -ge "${MAX_CHECKS}" ]; then
        log_ts "Reached max checks (${MAX_CHECKS}). Exiting."
        break
    fi

    sleep "${POLL_INTERVAL}"
done
