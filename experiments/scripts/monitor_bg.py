#!/usr/bin/env python3
"""Background monitor for Vast.ai experiment. Writes progress to local log."""
import subprocess, time, sys, os
from datetime import datetime

SSH_HOST = "root@209.137.198.14"
SSH_PORT = "30193"
REMOTE_LOG = "/workspace/Disssertation_v2/experiments/logs/infogcn_ntu60_cs.log"
LOCAL_LOG = os.path.expanduser("/mnt/e/Disssertation_v2/experiments/logs/monitor_bg.log")
INTERVAL = 60

def ssh(cmd):
    return subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10",
         "-p", SSH_PORT, SSH_HOST, cmd],
        capture_output=True, text=True, timeout=20
    ).stdout

def main():
    os.makedirs(os.path.dirname(LOCAL_LOG), exist_ok=True)
    check = 0
    while True:
        check += 1
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            procs = ssh("ps aux | grep -E 'seq_trans|main.py' | grep -v grep")
            gpu = ssh("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null")
            ticks = ssh(f"grep -cE 'Saved|Epoch|aligned|accuracy' {REMOTE_LOG} 2>/dev/null")
            aligned = ssh("ls /workspace/Disssertation_v2/baselines/infogcn/data/ntu/*aligned* 2>/dev/null || echo 'NONE'")

            if "seq_trans" in procs:
                stage = "SEQ_TRANSFORMATION"
            elif "main.py" in procs:
                stage = "TRAINING"
            else:
                stage = "WAITING"

            with open(LOCAL_LOG, "a") as f:
                f.write(f"[{ts}] #{check} STAGE={stage} GPU={gpu.strip()} MILESTONES={ticks.strip()} ALIGNED={aligned.strip()}\n")
                f.write(f"  PROCS: {procs.strip()[:200]}\n")

            print(f"[{ts}] #{check} | Stage: {stage} | GPU: {gpu.strip()}")
        except Exception as e:
            print(f"[{ts}] #{check} ERROR: {e}")

        time.sleep(INTERVAL)

if __name__ == "__main__":
    main()
