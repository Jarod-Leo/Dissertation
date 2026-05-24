# Repository Guidelines

## Project Structure & Module Organization

This repository is a research workspace for a dissertation project on diffusion-based skeleton repair for robust human action recognition. Core materials are Markdown documents:

- `research-wiki/`: working knowledge base, including `index.md`, `gap_map.md`, `query_pack.md`, and idea notes under `research-wiki/ideas/`.
- `research-wiki/graph/edges.jsonl`: lightweight relationship graph data for wiki tooling.
- `idea-stage/`: idea discovery outputs. `IDEA_REPORT.md` is the latest report; dated files such as `IDEA_REPORT_2026-05-24.md` are snapshots.
- `refine-logs/`: refined proposal, experiment plan, and tracker. Use undated files as the current state and dated files as immutable checkpoints.
- `.claude/logs/`: prior assistant session logs. Treat these as reference material, not primary project documentation.

## Build, Test, and Development Commands

There is no current application build system or package manager configuration. Use shell commands to inspect and validate the document workspace:

- `rg --files`: list tracked project files quickly.
- `find . -maxdepth 3 -type f | sort`: inspect the current document tree.
- `sed -n '1,160p' refine-logs/EXPERIMENT_PLAN.md`: review a document section without opening an editor.

If code, notebooks, or scripts are added later, document their setup and run commands here before relying on them.

## Coding Style & Naming Conventions

Use Markdown for research notes and keep headings hierarchical and descriptive. Prefer short paragraphs, tables for structured comparisons, and numbered lists for procedural plans. Use lowercase, underscore-separated filenames for idea notes, for example `diffusion_skeleton_repair.md`. For generated snapshots, preserve the existing pattern: `NAME_YYYY-MM-DD.md`. Keep JSONL files one valid JSON object per line.

## Testing Guidelines

No automated tests are currently present. Before committing or sharing changes, manually verify Markdown links, check that latest files and dated snapshots are consistent, and ensure `research-wiki/index.md` reflects any added idea notes. For JSONL edits, validate syntax with a JSONL-aware tool or a small parser before use.

## Commit & Pull Request Guidelines

This workspace currently has no usable Git history, so no project-specific commit convention can be inferred. Use concise imperative commit messages such as `Update experiment tracker` or `Add skeleton repair idea note`. Pull requests should summarize the document changes, identify any changed current-vs-snapshot files, and mention whether experiment plans, wiki index entries, or graph data were updated.

## Agent-Specific Instructions

Keep generated content grounded in existing project documents. Do not overwrite dated snapshots unless explicitly requested; update the undated “latest” file and create a new dated snapshot when preserving history matters.

## Vast.ai

- gpu: vast
- auto_destroy: true
- max_budget: 20.00
- Local code dir: `/mnt/e/Disssertation_v2`
- Remote code dir: `/workspace/Disssertation_v2`
- Local dataset dir: `/mnt/e/Disssertation_v2/data/nturgb+d_skeletons`
- Remote dataset source: `/workspace/Disssertation_v2/baselines/infogcn/data/nturgbd_skeletons_s001_to_s017.zip`
- Baseline: InfoGCN
- Launch script: `experiments/scripts/run_infogcn_ntu60_cs_vast.sh`
- SSH key requirement: upload `~/.ssh/id_ed25519.pub` or `~/.ssh/id_rsa.pub` to Vast.ai before creating an instance.
