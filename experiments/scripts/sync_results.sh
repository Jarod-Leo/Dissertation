#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-209.137.198.14}"
PORT="${2:-30193}"
REMOTE_DIR="/workspace/Disssertation_v2"
LOCAL_DIR="/mnt/e/Disssertation_v2"
SYNC_LOG="${LOCAL_DIR}/experiments/logs/sync_$(date +%Y%m%d_%H%M%S).log"
MAX_RETRIES=2

SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=5 -o LogLevel=QUIET"
SCP_OPTS="${SSH_OPTS}"

# Files to sync: "remote_subpath"
SYNC_FILES=(
    "baselines/infogcn/results/ntu_NTU60_CS/log.txt"
    "baselines/infogcn/results/ntu_NTU60_CS/best_model.pt"
    "baselines/infogcn/results/ntu_NTU60_CS/best_score.pkl"
    "experiments/logs/infogcn_ntu60_cs.log"
)

mkdir -p "$(dirname "$SYNC_LOG")"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$SYNC_LOG"; }

log "Starting scp sync from ${HOST}:${PORT}"

for file in "${SYNC_FILES[@]}"; do
    remote="${REMOTE_DIR}/${file}"
    local="${LOCAL_DIR}/${file}"
    local_dir="$(dirname "$local")"
    mkdir -p "$local_dir"

    for attempt in $(seq 1 $MAX_RETRIES); do
        log "Syncing: ${file} (attempt ${attempt}/${MAX_RETRIES})"
        if scp -P "${PORT}" ${SCP_OPTS} "root@${HOST}:${remote}" "$local" 2>&1 | tee -a "$SYNC_LOG"; then
            log "OK: ${file}"
            break
        else
            rc=$?
            log "WARN: ${file} failed (rc=${rc}), attempt ${attempt}/${MAX_RETRIES}"
            sleep 5
        fi
    done
done

log "Sync complete."
echo "Sync log: ${SYNC_LOG}"
