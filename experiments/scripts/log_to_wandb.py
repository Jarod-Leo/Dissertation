#!/usr/bin/env python3
"""Parse InfoGCN training log and upload metrics to W&B as a finished run.

Usage:
    python log_to_wandb.py --log results/ntu_NTU60_CS/log.txt \\
        --project infogcn-ntu60 --name ntu60_cs_baseline \\
        --entity YOUR_WANDB_ENTITY --config results/ntu_NTU60_CS/config.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# Regex patterns for InfoGCN log lines
TS_RE = re.compile(r"^\[ (.+?) \]")
TRAIN_RE = re.compile(r"Training loss: ([\d.]+)\.\s+Training acc: ([\d.]+)%")
EVAL_EPOCH_RE = re.compile(r"Eval epoch: (\d+)")
TEST_LOSS_RE = re.compile(r"Mean test loss of \d+ batches: ([\d.]+)\.")
TOP1_RE = re.compile(r"Top1: ([\d.]+)%")
TOP5_RE = re.compile(r"Top5: ([\d.]+)%")
BEST_ACC_RE = re.compile(r"Best accuracy: ([\d.]+)")
LR_RE = re.compile(r"lr: ([\d.eE-]+)")


def parse_ts(line: str) -> datetime | None:
    m = TS_RE.search(line)
    if m:
        try:
            return datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y")
        except ValueError:
            return None
    return None


TRAIN_EPOCH_RE = re.compile(r"Training epoch: (\d+)")


def parse_log(log_path: str) -> list[dict]:
    """Parse InfoGCN log.txt into list of per-epoch metric dicts.

    Handles multi-run logs by only using data after the last
    'Training epoch: 1' line (i.e., the final successful run).
    """
    with open(log_path) as f:
        lines = f.readlines()

    # Find the last "Training epoch: 1" to skip failed earlier runs
    last_start = 0
    for i, line in enumerate(lines):
        if TRAIN_EPOCH_RE.search(line):
            if int(TRAIN_EPOCH_RE.search(line).group(1)) == 1:
                last_start = i

    # Parse only from the last run onward
    epochs: dict[int, dict] = {}
    current_epoch = 0

    for line in lines[last_start:]:
        ts = parse_ts(line)
        if ts is None:
            continue

        # Track "Training epoch: N" to properly align train lines with their epoch
        m_te = TRAIN_EPOCH_RE.search(line)
        if m_te:
            current_epoch = int(m_te.group(1))
            epochs.setdefault(current_epoch, {"epoch": current_epoch, "timestamp": ts})
            continue

        # "Eval epoch: N" signals that eval results follow
        m_ee = EVAL_EPOCH_RE.search(line)
        if m_ee:
            current_epoch = int(m_ee.group(1))
            epochs.setdefault(current_epoch, {"epoch": current_epoch, "timestamp": ts})
            continue

        if current_epoch == 0:
            continue

        # Training metrics (appear right after a "Training epoch: N" block)
        m = TRAIN_RE.search(line)
        if m and "train_loss" not in epochs[current_epoch]:
            epochs[current_epoch]["train_loss"] = float(m.group(1))
            epochs[current_epoch]["train_acc"] = float(m.group(2))
            continue

        # Test loss
        m = TEST_LOSS_RE.search(line)
        if m:
            epochs[current_epoch]["test_loss"] = float(m.group(1))
            continue

        # Top-1
        m = TOP1_RE.search(line)
        if m:
            epochs[current_epoch]["test_acc"] = float(m.group(1))
            continue

        # Top-5
        m = TOP5_RE.search(line)
        if m:
            epochs[current_epoch]["test_acc_top5"] = float(m.group(1))
            continue

    # Filter: keep only complete epochs with both train and test metrics
    result = []
    for ep in sorted(epochs.keys()):
        e = epochs[ep]
        if "train_loss" in e and "test_acc" in e:
            result.append(e)

    return result


def upload_to_wandb(
    metrics: list[dict],
    project: str,
    name: str,
    entity: str | None = None,
    config: dict | None = None,
    notes: str = "",
):
    """Upload parsed metrics to W&B as a finished run."""
    import wandb

    run = wandb.init(
        project=project,
        name=name,
        entity=entity,
        config=config or {},
        notes=notes,
        reinit=True,
    )

    best_acc = 0.0
    best_epoch = 0

    for step, m in enumerate(metrics):
        epoch = m["epoch"]
        log_dict = {"epoch": epoch}

        if "train_loss" in m:
            log_dict["train/loss"] = m["train_loss"]
        if "train_acc" in m:
            log_dict["train/acc"] = m["train_acc"]
        if "test_loss" in m:
            log_dict["eval/loss"] = m["test_loss"]
        if "test_acc" in m:
            log_dict["eval/acc"] = m["test_acc"]
            if m["test_acc"] > best_acc:
                best_acc = m["test_acc"]
                best_epoch = epoch
        if "test_acc_top5" in m:
            log_dict["eval/acc_top5"] = m["test_acc_top5"]

        wandb.log(log_dict)

    # Record best
    wandb.run.summary["best_accuracy"] = best_acc
    wandb.run.summary["best_epoch"] = best_epoch

    run.finish()
    print(f"Uploaded {len(metrics)} epochs to W&B: {project}/{name}")
    print(f"Best accuracy: {best_acc:.2f}% (epoch {best_epoch})")


def main():
    parser = argparse.ArgumentParser(
        description="Upload InfoGCN training log to W&B"
    )
    parser.add_argument("--log", required=True, help="Path to log.txt")
    parser.add_argument("--project", default="infogcn-ntu60", help="W&B project name")
    parser.add_argument("--name", default=None, help="W&B run name")
    parser.add_argument("--entity", default=None, help="W&B entity/username")
    parser.add_argument("--config", default=None, help="Optional config JSON file")
    parser.add_argument("--notes", default="", help="Run notes")
    parser.add_argument("--dry-run", action="store_true", help="Parse only, no upload")
    parser.add_argument("--output", default=None, help="Save parsed metrics to JSON")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        sys.exit(f"Log file not found: {args.log}")

    name = args.name or log_path.parent.name

    print(f"Parsing: {log_path}")
    metrics = parse_log(str(log_path))
    print(f"Found {len(metrics)} epochs with complete train+test metrics")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        print(f"Saved to {args.output}")

    if args.dry_run:
        print("Dry run — skipping W&B upload.")
        if metrics:
            first = metrics[0]
            last = metrics[-1]
            print(f"  Epoch 1: train_acc={first.get('train_acc'):.1f}, test_acc={first.get('test_acc'):.1f}")
            print(f"  Epoch {last['epoch']}: train_acc={last.get('train_acc'):.1f}, test_acc={last.get('test_acc'):.1f}")
        return

    config = {}
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    upload_to_wandb(
        metrics=metrics,
        project=args.project,
        name=name,
        entity=args.entity,
        config=config,
        notes=args.notes or "Uploaded post-hoc from training log",
    )


if __name__ == "__main__":
    main()
