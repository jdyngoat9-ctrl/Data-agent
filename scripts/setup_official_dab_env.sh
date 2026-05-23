#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-/hpc2hdd/home/zli218/DCAI/DataAgentBench}"

if [ ! -d "$ROOT_DIR" ]; then
  echo "Missing DataAgentBench repo: $ROOT_DIR" >&2
  exit 1
fi

cd "$ROOT_DIR"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH" >&2
  exit 1
fi

conda env create -f environment.yaml
echo "Environment created. Activate it with: conda activate dabench"
