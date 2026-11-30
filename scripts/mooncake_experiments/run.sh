#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
source "${CONFIG_FILE:-$script_dir/config.sh}"
# Keep existing user config files compatible with this newly explicit port.
export MASTER_METRICS_PORT=${MASTER_METRICS_PORT:-19003}
export MC_TE_FILTERS=${MC_TE_FILTERS:-}
export WITH_NVIDIA_PEERMEM=${WITH_NVIDIA_PEERMEM:-}
export DECODE_STORE_SEGMENT_SIZE=${DECODE_STORE_SEGMENT_SIZE:-}
export DECODE_RDMA_DEVICE=${DECODE_RDMA_DEVICE:-}
export USE_VLLM_DEFAULTS=${USE_VLLM_DEFAULTS:-0}
export PROBE_TIMEOUT=${PROBE_TIMEOUT:-90}
prepare_only=0
sync_runtime=0
diagnose=0
probe_store=0
prefix_reuse=0
case "${1:-}" in
  --prepare-only) prepare_only=1 ;;
  --sync-runtime) sync_runtime=1 ;;
  --diagnose) diagnose=1 ;;
  --probe-store) probe_store=1 ;;
  --prefix-reuse) prefix_reuse=1; shift ;;
  --probe-rdma) exec bash "$script_dir/perftest.sh" ;;
  --inspect-gdr) exec bash "$script_dir/inspect_gdr.sh" ;;
  --help|-h)
    echo 'Usage: bash scripts/mooncake_experiments/run.sh [--prepare-only|--sync-runtime|--probe-store|--probe-rdma|--inspect-gdr|--diagnose [RUN_DIR]]'
    echo 'USE_VLLM_DEFAULTS=1 uses vLLM defaults for inference settings.'
    echo '--probe-store tests small CPU/GPU buffers with Store, without a model or trace.'
    echo '--probe-rdma builds and runs CUDA perftest in a separate diagnostic container.'
    echo '--inspect-gdr reads host PCIe/ACS, GPU BAR1 and driver information; sudo gives fuller PCI access.'
    echo '--diagnose reads compact logs only; it does not load a model or need a trace.'
    echo '--prefix-reuse [RUN_DIR | --scan-step N] analyzes a saved run or scans the trace.'
    echo '--sync-runtime backs up and deploys the MultiConnector Python fix, then runs.'
    echo 'Edit config.sh, or override settings with environment variables.'
    echo 'Example: MODE=pd PREFILL_GPUS=3 DECODE_GPUS=4 bash scripts/mooncake_experiments/run.sh'
    exit 0 ;;
  '') ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac

ensure_container_running() {
  docker inspect "$CONTAINER" >/dev/null
  if [[ $(docker inspect -f '{{.State.Running}}' "$CONTAINER") != true ]]; then
    docker start "$CONTAINER" >/dev/null
  fi
}

if [[ $diagnose == 1 ]]; then
  ensure_container_running
  diagnose_args=(--root "$RESULT_ROOT")
  if [[ -n "${2:-}" ]]; then diagnose_args+=(--run-dir "$2"); fi
  docker exec -w /tmp "$CONTAINER" \
    uv run --no-project --offline --no-python-downloads --python /usr/bin/python3 \
    python -u -B "$CONTAINER_REPO/scripts/mooncake_experiments/diagnose.py" "${diagnose_args[@]}"
  exit 0
fi

needs_trace=1
if [[ $probe_store == 1 ]]; then needs_trace=0; fi
if [[ $prefix_reuse == 1 ]]; then
  case "${1:-}" in
    ''|--scan-step|--scan-step=*) ;;
    *) needs_trace=0 ;;
  esac
fi
if [[ $needs_trace == 1 && -z "$TRACE_PATH" ]]; then
  workspace=$(dirname -- "$repo")
  candidates=(
    "$workspace/Mooncake/FAST25-release/traces/synthetic_trace.jsonl"
    "$workspace/mooncake/FAST25-release/traces/synthetic_trace.jsonl"
    "$workspace/vllm-study-v0.11/dataset/synthetic_trace.jsonl"
    "$workspace/vllm-study-v0.11/dataset/mooncake_synthetic_filtered.jsonl"
    "$repo/dataset/synthetic_trace.jsonl"
  )
  for candidate in "${candidates[@]}"; do
    if [[ -f "$candidate" ]]; then TRACE_PATH=$candidate; break; fi
  done
fi
if [[ $needs_trace == 1 && ! -f "$TRACE_PATH" ]]; then
  echo 'Synthetic trace not found. Set TRACE_PATH to its host JSONL path.' >&2
  find "$(dirname -- "$repo")" -maxdepth 5 -type f \
    -iname '*synthetic*.jsonl' -print 2>/dev/null >&2 || true
  exit 2
fi

export TRACE_PATH
if [[ $prefix_reuse == 1 ]]; then
  ensure_container_running
  prefix_command=(docker exec -i -w /tmp
    --env MODE --env PREFILL_GPUS --env TRACE_PATH --env TRACE_OFFSET
    --env NUM_REQUESTS --env HASH_BLOCK_TOKENS --env MAX_MODEL_LEN
    --env OUTPUT_TOKENS --env OVERLONG_POLICY "$CONTAINER"
    uv run --no-project --offline --no-python-downloads --python /usr/bin/python3
    python -u -B "$CONTAINER_REPO/scripts/mooncake_experiments/prefix_reuse.py"
    --root "$RESULT_ROOT" "$@")
  if [[ $needs_trace == 1 ]]; then
    "${prefix_command[@]}" < "$TRACE_PATH"
  else
    "${prefix_command[@]}" < /dev/null
  fi
  exit 0
fi

export SOURCE_COMMIT
SOURCE_COMMIT=$(git -C "$repo" rev-parse HEAD)
export RUN_DIR="$RESULT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-$MODE-$$"
if [[ $probe_store == 1 ]]; then
  export RUN_DIR="$RESULT_ROOT/$(date -u +%Y%m%dT%H%M%SZ)-store-probe-$$"
fi
variables=(MODE SINGLE_GPU PREFILL_GPUS DECODE_GPUS CONTAINER CONTAINER_REPO
  MODEL SERVED_MODEL USE_VLLM_DEFAULTS TRACE_PATH NUM_REQUESTS TRACE_OFFSET HASH_BLOCK_TOKENS
  TIMESTAMP_MULTIPLIER TIME_SCALE ARRIVAL_MODE REQUEST_RATE MAX_CONCURRENCY
  OUTPUT_TOKENS OVERLONG_POLICY SEED MAX_MODEL_LEN KV_CACHE_GIB
  GPU_MEMORY_UTILIZATION MAX_NUM_SEQS MAX_BATCHED_TOKENS GPU_BUSY_MIB
  STORE_SEGMENT_SIZE DECODE_STORE_SEGMENT_SIZE STORE_BUFFER_SIZE
  STORE_PROTOCOL STORE_DEVICE DECODE_RDMA_DEVICE PD_PROTOCOL MC_TE_FILTERS
  HOST_IP MASTER_PORT MASTER_METRICS_PORT API_BASE_PORT KV_BASE_PORT BOOTSTRAP_BASE_PORT
  STARTUP_TIMEOUT REQUEST_TIMEOUT BENCHMARK_TIMEOUT MONITOR_INTERVAL RESULT_ROOT
  SOURCE_COMMIT RUN_DIR PROBE_TIMEOUT)
docker_env=()
for name in "${variables[@]}"; do docker_env+=(--env "$name"); done
# Empty means inherit the container's environment/native default, not force false.
if [[ -n "$WITH_NVIDIA_PEERMEM" ]]; then
  docker_env+=(--env "WITH_NVIDIA_PEERMEM=$WITH_NVIDIA_PEERMEM")
fi

ensure_container_running
runner="$CONTAINER_REPO/scripts/mooncake_experiments/runner.py"
if [[ $probe_store == 1 ]]; then
  runner="$CONTAINER_REPO/scripts/mooncake_experiments/store_probe.py"
fi
docker exec "$CONTAINER" test -r "$runner" || {
  echo "Sync scripts/mooncake_experiments into the host repository first: $runner" >&2
  exit 2
}
if [[ $probe_store == 0 ]]; then echo "Trace: $TRACE_PATH"; fi
echo "Container: $CONTAINER; results: $RUN_DIR"

if [[ $sync_runtime == 1 ]]; then
  docker exec -w /tmp "${docker_env[@]}" "$CONTAINER" \
    uv run --no-project --offline --no-python-downloads --python /usr/bin/python3 \
    python -u -B "$runner" sync-runtime
fi

# A streamed, bounded selection avoids copying or mounting the entire trace.
# UV uses the interpreter already backing this container's vllm executable.
if [[ $probe_store == 0 ]]; then
  docker exec -i -w /tmp "${docker_env[@]}" "$CONTAINER" \
    uv run --no-project --offline --no-python-downloads --python /usr/bin/python3 \
    python -u -B "$runner" prepare < "$TRACE_PATH"
fi
if [[ $prepare_only == 1 ]]; then exit 0; fi

# Docker does not forward Ctrl-C reliably to exec children. Signal only this
# run's supervisor; its SIGTERM handler cleans up its own process groups.
stop_run() {
  docker exec "$CONTAINER" sh -c '
    if [ -r "$1/runner.pid" ]; then
      read -r pid < "$1/runner.pid"
      if [ -r "/proc/$pid/cmdline" ] &&
         tr "\000" " " < "/proc/$pid/cmdline" | grep -F -- "$2" >/dev/null &&
         tr "\000" "\n" < "/proc/$pid/environ" |
           grep -Fx -- "RUN_DIR=$1" >/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
      fi
    fi' sh "$RUN_DIR" "$runner" || true
}
trap 'stop_run; exit 130' INT
trap 'stop_run; exit 143' TERM
docker exec -w /tmp "${docker_env[@]}" "$CONTAINER" \
  uv run --no-project --offline --no-python-downloads --python /usr/bin/python3 \
  python -u -B "$runner" run &
exec_pid=$!
status=0
wait "$exec_pid" || status=$?
trap - INT TERM
exit "$status"
