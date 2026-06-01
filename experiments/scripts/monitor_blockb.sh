#!/usr/bin/env bash
set -euo pipefail

HOST="209.137.198.14"
PORT="30193"
REMOTE_DIR="/workspace/Disssertation_v2"
LOCAL_DIR="/mnt/e/Disssertation_v2"
SYNC_INTERVAL="${1:-900}"  # default 15 min
SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=15 -o LogLevel=ERROR -p ${PORT}"
SCP_OPTS="${SSH_OPTS}"

mkdir -p "${LOCAL_DIR}/experiments/logs" "${LOCAL_DIR}/experiments/results"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "=============================================="
log "Block B Monitor Started"
log "Remote: ${HOST}:${PORT}"
log "Sync interval: ${SYNC_INTERVAL}s"
log "=============================================="

CHECK_COUNT=0

while true; do
    CHECK_COUNT=$((CHECK_COUNT + 1))
    log "--- Check #${CHECK_COUNT} ---"

    # Check if blockb_complete flag exists
    if ssh ${SSH_OPTS} "root@${HOST}" "test -f ${REMOTE_DIR}/experiments/logs/blockb_complete.flag" 2>/dev/null; then
        log "COMPLETION FLAG DETECTED!"
        break
    fi

    # Sync results JSON if exists
    for remote_file in \
        "experiments/results/corruption_results_b2.json" \
        "experiments/logs/blockb_eval_"*.log; do

        # Use wildcard expansion on remote
        if [[ "$remote_file" == *"*"* ]]; then
            # For wildcard patterns, find latest
            latest=$(ssh ${SSH_OPTS} "root@${HOST}" "ls -t ${REMOTE_DIR}/${remote_file} 2>/dev/null | head -1" 2>/dev/null || echo "")
            if [ -z "$latest" ]; then
                log "  No matching files: ${remote_file}"
                continue
            fi
            remote_file_rel=$(echo "$latest" | sed "s|${REMOTE_DIR}/||")
        else
            remote_file_rel="$remote_file"
        fi

        local_path="${LOCAL_DIR}/${remote_file_rel}"
        local_dir=$(dirname "$local_path")
        mkdir -p "$local_dir"

        if ssh ${SSH_OPTS} "root@${HOST}" "test -f ${REMOTE_DIR}/${remote_file_rel}" 2>/dev/null; then
            scp ${SCP_OPTS} "root@${HOST}:${REMOTE_DIR}/${remote_file_rel}" "$local_path" 2>/dev/null && \
                log "  Synced: ${remote_file_rel}" || \
                log "  WARN: sync failed for ${remote_file_rel}"
        fi
    done

    # Check remote process status
    running=$(ssh ${SSH_OPTS} "root@${HOST}" "ps aux | grep evaluate_corruption | grep -v grep | wc -l" 2>/dev/null || echo "0")
    if [ "$running" -gt 0 ]; then
        log "  Status: RUNNING (${running} processes)"
        # Get last few log lines
        ssh ${SSH_OPTS} "root@${HOST}" "tail -3 ${REMOTE_DIR}/experiments/logs/blockb_eval_*.log 2>/dev/null | tail -3" 2>/dev/null | while IFS= read -r line; do
            log "  Log: $line"
        done
    else
        log "  Status: NO PROCESS FOUND (may have completed or failed)"
    fi

    sleep "${SYNC_INTERVAL}"
done

# Final sync
log "=============================================="
log "Final sync..."
log "=============================================="

# Sync results
scp ${SCP_OPTS} "root@${HOST}:${REMOTE_DIR}/experiments/results/corruption_results_b2.json" \
    "${LOCAL_DIR}/experiments/results/corruption_results_b2.json" 2>/dev/null && \
    log "Synced: corruption_results_b2.json" || log "WARN: could not sync results"

# Sync all eval logs
eval_logs=$(ssh ${SSH_OPTS} "root@${HOST}" "ls ${REMOTE_DIR}/experiments/logs/blockb_eval_*.log 2>/dev/null" 2>/dev/null || echo "")
for remote_log in $eval_logs; do
    fname=$(basename "$remote_log")
    scp ${SCP_OPTS} "root@${HOST}:${remote_log}" "${LOCAL_DIR}/experiments/logs/${fname}" 2>/dev/null && \
        log "Synced: ${fname}"
done

# Read and report results
if [ -f "${LOCAL_DIR}/experiments/results/corruption_results_b2.json" ]; then
    log ""
    log "=============== RESULTS ==============="
    python3 -c "
import json
with open('${LOCAL_DIR}/experiments/results/corruption_results_b2.json') as f:
    results = json.load(f)
for name, res in results.items():
    print(f'{name:<45} {res[\"accuracy\"]:>10.4f} {res[\"time\"]:>10.1f}')
" 2>/dev/null || cat "${LOCAL_DIR}/experiments/results/corruption_results_b2.json"
    log "========================================="
fi

log "Block B Monitor finished."
