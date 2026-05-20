#!/bin/sh
set -eu

mkdir -p /output /logs
exec sh -c 'uv run python /app/submission_main.py 2>&1 | tee /logs/runtime.log'
