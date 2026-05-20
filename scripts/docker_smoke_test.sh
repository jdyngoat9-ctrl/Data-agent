#!/bin/sh
set -eu

IMAGE_NAME="${1:-data-agent-local:v1}"
TASK_ID="${2:-task_89}"

PROJECT_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
INPUT_ROOT="$PROJECT_ROOT/tmp_docker_input"
OUTPUT_ROOT="$PROJECT_ROOT/tmp_docker_output"
LOG_ROOT="$PROJECT_ROOT/tmp_docker_logs"

if [ -z "${MODEL_NAME:-}" ] || [ -z "${MODEL_API_URL:-}" ] || [ -z "${MODEL_API_KEY:-}" ]; then
  echo "MODEL_NAME, MODEL_API_URL, and MODEL_API_KEY must be exported before running." >&2
  exit 2
fi

rm -rf "$INPUT_ROOT" "$OUTPUT_ROOT" "$LOG_ROOT"
mkdir -p "$INPUT_ROOT" "$OUTPUT_ROOT" "$LOG_ROOT"
cp -a "$PROJECT_ROOT/data/public/input/$TASK_ID" "$INPUT_ROOT/"

docker build --platform linux/amd64 -t "$IMAGE_NAME" "$PROJECT_ROOT"
docker run --rm \
  --cpus=16 \
  --memory=64g \
  --memory-swap=64g \
  -v "$INPUT_ROOT:/input:ro" \
  -v "$OUTPUT_ROOT:/output:rw" \
  -v "$LOG_ROOT:/logs:rw" \
  -e MODEL_NAME="$MODEL_NAME" \
  -e MODEL_API_URL="$MODEL_API_URL" \
  -e MODEL_API_KEY="$MODEL_API_KEY" \
  -e DABENCH_MAX_WORKERS="${DABENCH_MAX_WORKERS:-1}" \
  "$IMAGE_NAME"

test -s "$OUTPUT_ROOT/$TASK_ID/prediction.csv"
test -s "$LOG_ROOT/runtime.log"

echo "Smoke test passed."
echo "Prediction: $OUTPUT_ROOT/$TASK_ID/prediction.csv"
echo "Runtime log: $LOG_ROOT/runtime.log"
