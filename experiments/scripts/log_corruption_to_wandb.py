#!/usr/bin/env python3
"""Upload corruption evaluation results to W&B as a bar chart / table.

Usage:
    python log_corruption_to_wandb.py \
        --results experiments/results/corruption_results_b2.json \
        --project infogcn-ntu60 --name ntu60_cs_corruption_blockb
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_results(results_path: str) -> dict:
    with open(results_path) as f:
        return json.load(f)


def upload_to_wandb(
    results: dict,
    project: str,
    name: str,
    entity: str | None = None,
    notes: str = "",
):
    import wandb

    run = wandb.init(
        project=project,
        name=name,
        entity=entity,
        notes=notes,
        reinit=True,
    )

    # Log as summary metrics
    for key, val in results.items():
        if isinstance(val, dict):
            acc = val.get("accuracy", 0)
            t = val.get("time", 0)
            wandb.run.summary[f"{key}_acc"] = acc
            wandb.run.summary[f"{key}_time"] = t

    # Build a structured table for wandb
    corruption_types = [
        "random_joint_dropout",
        "temporal_occlusion",
        "body_part_dropout",
        "gaussian_jitter",
    ]
    severities = ["low", "medium", "high"]
    repair_methods = ["no_repair", "interpolation", "savgol"]

    columns = ["condition", "accuracy", "time"]
    rows = []

    # Clean baseline
    if "clean" in results:
        rows.append(["clean", results["clean"]["accuracy"], results["clean"]["time"]])

    for ct in corruption_types:
        for sev in severities:
            for rm in repair_methods:
                key = f"{ct}_{sev}_{rm}"
                if key in results:
                    rows.append([key, results[key]["accuracy"], results[key]["time"]])

    table = wandb.Table(columns=columns, data=rows)
    wandb.log({"corruption_results": table})

    # Also log as separate metrics grouped by corruption type
    for ct in corruption_types:
        for sev in severities:
            for rm in repair_methods:
                key = f"{ct}_{sev}_{rm}"
                if key in results:
                    wandb.log({
                        f"{ct}/{sev}/{rm}_acc": results[key]["accuracy"],
                        f"{ct}/{sev}/{rm}_time": results[key]["time"],
                    })

    run.finish()
    print(f"Uploaded to W&B: {project}/{name}")


def main():
    parser = argparse.ArgumentParser(
        description="Upload corruption eval results to W&B"
    )
    parser.add_argument("--results", required=True, help="Path to results JSON")
    parser.add_argument("--project", default="infogcn-ntu60", help="W&B project name")
    parser.add_argument("--name", default=None, help="W&B run name")
    parser.add_argument("--entity", default=None, help="W&B entity/username")
    parser.add_argument("--notes", default="", help="Run notes")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        sys.exit(f"Results file not found: {args.results}")

    name = args.name or f"corruption_eval_{results_path.stem}"

    results = parse_results(str(results_path))
    print(f"Loaded {len(results)} result entries from {args.results}")

    upload_to_wandb(
        results=results,
        project=args.project,
        name=name,
        entity=args.entity,
        notes=args.notes or "Block B corruption evaluation with SG smoothing repair",
    )


if __name__ == "__main__":
    main()
