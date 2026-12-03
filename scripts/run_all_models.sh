#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_ROOT_DEFAULT="$ROOT_DIR/config/model_zoo"
OUTPUT_ROOT_DEFAULT="$ROOT_DIR/outputs/model_zoo_runs"

usage() {
  cat <<'EOF'
Usage: scripts/run_all_models.sh [--config-root DIR] [--output-root DIR] [--backends "gpu cpu"] [--stream] [--dry-run] [--ddp] [--nproc-per-node N] [--master-port PORT] [--no-eval]

Iterates over every YAML config under config/model_zoo (or --config-root) and runs
`python train_search.py --config <cfg> --backend <backend>` sequentially.

Each run writes logs to <output-root>/<family>_<model>_<backend>.log. By default, output is redirected to the file;
use --stream to tee logs to console while also writing to the file.
Additionally, the script
sets AUTOQ_RUN_SAVE_DIR so results land under outputs/<family>_<model>_<backend>/.

 Flags:
  --stream   Stream Python logs to console via tee while also writing to the file.
  --dry-run  Do not launch Python; only create the target SAVE_DIR and touch the log files.
  --ddp      Launch GPU runs with torchrun (single-node multi-GPU). CPU runs always use a single process.
  --nproc-per-node N  Number of processes for torchrun. Defaults to visible CUDA device count.
  --master-port PORT  Optional fixed rendezvous port for torchrun (--standalone).
  --no-eval  Disable the post-training full evaluation suite in train_search.py.
EOF
}

CONFIG_ROOT="$CONFIG_ROOT_DEFAULT"
OUTPUT_ROOT="$OUTPUT_ROOT_DEFAULT"
BACKENDS="gpu cpu"
STREAM="0"
DRY_RUN="0"
DDP="0"
NPROC_PER_NODE=""
MASTER_PORT=""
NO_EVAL="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config-root)
      CONFIG_ROOT="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --backends)
      BACKENDS="$2"
      shift 2
      ;;
    --stream)
      STREAM="1"
      shift 1
      ;;
    --dry-run)
      DRY_RUN="1"
      shift 1
      ;;
    --ddp)
      DDP="1"
      shift 1
      ;;
    --nproc-per-node)
      NPROC_PER_NODE="$2"
      shift 2
      ;;
    --master-port)
      MASTER_PORT="$2"
      shift 2
      ;;
    --no-eval)
      NO_EVAL="1"
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

CONFIG_ROOT="$(cd "$CONFIG_ROOT" && pwd)"
OUTPUT_ROOT="$(mkdir -p "$OUTPUT_ROOT" && cd "$OUTPUT_ROOT" && pwd)"

mapfile -t CONFIGS < <(find "$CONFIG_ROOT" -type f -name '*.yaml' \
  -not -path '*/.ipynb_checkpoints/*' | sort)

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
  echo "No configs found under $CONFIG_ROOT" >&2
  exit 1
fi

IFS=' ' read -r -a BACKEND_LIST <<< "$BACKENDS"

echo "[info] ROOT_DIR=$ROOT_DIR"
echo "[info] CONFIG_ROOT=$CONFIG_ROOT (${#CONFIGS[@]} configs)"
echo "[info] OUTPUT_ROOT=$OUTPUT_ROOT"
echo "[info] BACKENDS=${BACKEND_LIST[*]}"
if [[ "$DDP" == "1" ]]; then
  # Determine default processes per node when using DDP for GPU runs, without importing torch
  if [[ -z "$NPROC_PER_NODE" ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
      IFS=',' read -ra __CVD <<< "${CUDA_VISIBLE_DEVICES}"
      __COUNT=0
      for d in "${__CVD[@]}"; do
        if [[ -n "$d" ]]; then
          __COUNT=$(( __COUNT + 1 ))
        fi
      done
      if (( __COUNT > 0 )); then
        NPROC_PER_NODE="$__COUNT"
      fi
      unset __CVD __COUNT
    fi
  fi
  if [[ -z "$NPROC_PER_NODE" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      # Avoid exiting on error due to set -e -o pipefail: swallow nvidia-smi failures
      NPROC_PER_NODE="$( (nvidia-smi --list-gpus 2>/dev/null || true) | wc -l | awk '{print ($1>0)?$1:0}')"
      if [[ -z "$NPROC_PER_NODE" || "$NPROC_PER_NODE" == "0" ]]; then
        NPROC_PER_NODE="1"
      fi
    else
      NPROC_PER_NODE="1"
    fi
  fi
  echo "[info] DDP enabled for GPU runs with nproc_per_node=${NPROC_PER_NODE}${MASTER_PORT:+, master_port=${MASTER_PORT}}"
fi

for CONFIG_PATH in "${CONFIGS[@]}"; do
  FAMILY="$(basename "$(dirname "$CONFIG_PATH")")"
  MODEL="$(basename "$CONFIG_PATH" .yaml)"
  for BACKEND in "${BACKEND_LIST[@]}"; do
    RUN_NAME="${FAMILY}_${MODEL}_${BACKEND}"
    LOG_PATH="$OUTPUT_ROOT/${RUN_NAME}.log"
    SAVE_DIR="$ROOT_DIR/outputs/${RUN_NAME}"
    mkdir -p "$SAVE_DIR"
    echo "[run] config=$CONFIG_PATH backend=$BACKEND log=$LOG_PATH"
    if [[ "$DRY_RUN" == "1" ]]; then
      # Create dirs and touch logs, skip Python
      mkdir -p "$SAVE_DIR"
      : > "$LOG_PATH"
      echo "[dry-run] created SAVE_DIR=$SAVE_DIR and LOG_PATH=$LOG_PATH"
      continue
    fi
    # Decide launcher: torchrun for GPU if --ddp, else plain python
    if [[ "$DDP" == "1" && "$BACKEND" == "gpu" ]]; then
      # Build torchrun command
      LAUNCH=(torchrun --standalone --nnodes 1 --nproc_per_node "$NPROC_PER_NODE")
      if [[ -n "$MASTER_PORT" ]]; then
        LAUNCH+=(--rdzv_backend c10d --rdzv_endpoint "localhost:${MASTER_PORT}")
      fi
      EXTRA_ARGS=()
      if [[ "$NO_EVAL" == "1" ]]; then
        EXTRA_ARGS+=(--no-eval)
      fi
      if [[ "$STREAM" == "1" ]]; then
        PYTHONUNBUFFERED=1 AUTOQ_RUN_SAVE_DIR="$SAVE_DIR" \
          "${LAUNCH[@]}" "$ROOT_DIR/train_search.py" \
            --config "$CONFIG_PATH" \
            --backend "$BACKEND" \
            "${EXTRA_ARGS[@]}" \
            2>&1 | tee "$LOG_PATH"
      else
        PYTHONUNBUFFERED=1 AUTOQ_RUN_SAVE_DIR="$SAVE_DIR" \
          "${LAUNCH[@]}" "$ROOT_DIR/train_search.py" \
            --config "$CONFIG_PATH" \
            --backend "$BACKEND" \
            "${EXTRA_ARGS[@]}" \
            >"$LOG_PATH" 2>&1
      fi
      # Mirror artifacts to OUTPUT_ROOT/<run_name>/ for convenience
      if [[ -f "$SAVE_DIR/layer_bits.json" ]]; then
        mkdir -p "$OUTPUT_ROOT/$RUN_NAME"
        cp -f "$SAVE_DIR/layer_bits.json" "$OUTPUT_ROOT/$RUN_NAME/layer_bits.json"
      fi
    else
      EXTRA_ARGS=()
      if [[ "$NO_EVAL" == "1" ]]; then
        EXTRA_ARGS+=(--no-eval)
      fi
      if [[ "$STREAM" == "1" ]]; then
        PYTHONUNBUFFERED=1 AUTOQ_RUN_SAVE_DIR="$SAVE_DIR" \
          python "$ROOT_DIR/train_search.py" \
            --config "$CONFIG_PATH" \
            --backend "$BACKEND" \
            "${EXTRA_ARGS[@]}" \
            2>&1 | tee "$LOG_PATH"
      else
        PYTHONUNBUFFERED=1 AUTOQ_RUN_SAVE_DIR="$SAVE_DIR" \
          python "$ROOT_DIR/train_search.py" \
            --config "$CONFIG_PATH" \
            --backend "$BACKEND" \
            "${EXTRA_ARGS[@]}" \
            >"$LOG_PATH" 2>&1
      fi
      # Mirror artifacts to OUTPUT_ROOT/<run_name>/ for convenience
      if [[ -f "$SAVE_DIR/layer_bits.json" ]]; then
        mkdir -p "$OUTPUT_ROOT/$RUN_NAME"
        cp -f "$SAVE_DIR/layer_bits.json" "$OUTPUT_ROOT/$RUN_NAME/layer_bits.json"
      fi
    fi
  done
done

echo "All runs completed."
