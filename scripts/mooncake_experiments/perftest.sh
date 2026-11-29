#!/usr/bin/env bash
# Host entrypoint; package installation happens only in the diagnostic container.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
source "${CONFIG_FILE:-$script_dir/config.sh}"
export PERFTEST_BUILD_TIMEOUT=${PERFTEST_BUILD_TIMEOUT:-1200}
export PERFTEST_BUILD_JOBS=${PERFTEST_BUILD_JOBS:-4}
[[ $SINGLE_GPU =~ ^[0-9]+$ ]] || { echo 'SINGLE_GPU must select one physical GPU'; exit 2; }
for name in GPU_BUSY_MIB PERFTEST_BUILD_TIMEOUT PERFTEST_BUILD_JOBS; do
  [[ ${!name} =~ ^[0-9]+$ && ${!name} -gt 0 ]] || { echo "Invalid $name"; exit 2; }
done
command -v flock >/dev/null
state=$(nvidia-smi --id="$SINGLE_GPU" --query-gpu=uuid,memory.used --format=csv,noheader,nounits)
IFS=, read -r gpu_uuid used_mib <<< "$state"
gpu_uuid=${gpu_uuid//[[:space:]]/}
used_mib=${used_mib//[[:space:]]/}
[[ $gpu_uuid == GPU-* && $used_mib =~ ^[0-9]+$ ]] || { echo 'Invalid GPU inventory'; exit 2; }
if (( used_mib >= GPU_BUSY_MIB )); then
  echo "GPU $SINGLE_GPU is busy ($used_mib MiB); no diagnostic services started"
  exit 2
fi
source_id=$(docker inspect -f '{{.Id}}' "$CONTAINER")
host_results=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/results"}}{{.Source}}{{end}}{{end}}' "$CONTAINER")
[[ $host_results == /* && -d $host_results ]] || { echo 'Source container needs a /results bind mount'; exit 2; }
diag=${PERFTEST_DIAG_CONTAINER:-${CONTAINER}-rdma-gpu${SINGLE_GPU}}
exec 9> "$host_results/.rdma-gpu${SINGLE_GPU}.lock"
flock -n 9 || { echo 'A diagnostic run already owns this GPU lock'; exit 2; }
run_name="$(date -u +%Y%m%dT%H%M%SZ)-rdma-$$"
export RUN_DIR="/results/$run_name" SOURCE_COMMIT
SOURCE_COMMIT=$(git -C "$repo" rev-parse HEAD)
mkdir "$host_results/$run_name"
started=0
phase=setup
finish() {
  status=$?
  trap - EXIT INT TERM
  if (( status != 0 )) && [[ ! -f "$host_results/$run_name/summary.json" ]]; then
    printf '{"status":"FAIL","stage":"%s","exit_code":%s}\n' "$phase" "$status" \
      > "$host_results/$run_name/summary.json"
  fi
  if [[ $started == 1 ]]; then docker stop -t 10 "$diag" >/dev/null || true; fi
  if (( status != 0 )); then
    echo "RDMA diagnostic failed; inspect $host_results/$run_name"
    if [[ $phase == build && -f "$host_results/$run_name/build.log" ]]; then
      tail -n 35 "$host_results/$run_name/build.log"
    fi
  fi
  echo "Results: $host_results/$run_name"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if docker inspect "$diag" >/dev/null 2>&1; then
  [[ $(docker inspect -f '{{index .Config.Labels "vllm-study.rdma-source"}}' "$diag") == "$source_id" &&
     $(docker inspect -f '{{index .Config.Labels "vllm-study.rdma-gpu"}}' "$diag") == "$gpu_uuid" &&
     $(docker inspect -f '{{index .Config.Labels "vllm-study.rdma-repo"}}' "$diag") == "$repo" ]] || {
    echo "Existing $diag does not match this diagnostic; choose PERFTEST_DIAG_CONTAINER"
    exit 2
  }
  [[ $(docker inspect -f '{{.State.Running}}' "$diag") == false ]] || {
    echo "Diagnostic container $diag is already running"; exit 2;
  }
else
  image="local/vllm-rdma-diag:${source_id:0:12}"
  echo 'Saving source environment for the separate diagnostic container...'
  docker commit --pause=false "$CONTAINER" "$image" > "$host_results/$run_name/image.txt"
  devices=()
  for device in /dev/infiniband/uverbs* /dev/infiniband/rdma_cm; do
    if [[ -e $device ]]; then devices+=(--device "$device"); fi
  done
  (( ${#devices[@]} > 0 )) || { echo 'No host RDMA devices'; exit 2; }
  docker create --name "$diag" --network host --ipc host --ulimit memlock=-1:-1 \
    --gpus "device=$gpu_uuid" --env "NVIDIA_VISIBLE_DEVICES=$gpu_uuid" \
    --env CUDA_VISIBLE_DEVICES=0 --user 0:0 --entrypoint /bin/bash \
    --label "vllm-study.rdma-source=$source_id" --label "vllm-study.rdma-gpu=$gpu_uuid" \
    --label "vllm-study.rdma-repo=$repo" \
    --mount "type=bind,src=$repo,dst=$CONTAINER_REPO,readonly" \
    --mount "type=bind,src=$host_results,dst=/results" \
    "${devices[@]}" "$image" -c 'exec sleep infinity' > "$host_results/$run_name/container.txt"
fi
docker start "$diag" >/dev/null
started=1
echo "Diagnostic container: $diag; physical GPU: $SINGLE_GPU ($gpu_uuid); NIC: $STORE_DEVICE"
docker inspect "$diag" > "$host_results/$run_name/container.inspect.json"
env_args=(--env RUN_DIR --env SOURCE_COMMIT --env SINGLE_GPU --env STORE_DEVICE --env GPU_BUSY_MIB
  --env PERFTEST_BASE_PORT --env PERFTEST_CASE_TIMEOUT --env PERFTEST_IB_PORT
  --env PERFTEST_GID_INDEX --env PERFTEST_SIZE --env PERFTEST_ITERS --env "PERFTEST_GPU_UUID=$gpu_uuid")
echo 'Preparing CUDA perftest (first run installs build dependencies in the diagnostic container)...'
phase=build
if ! docker exec --env RUN_DIR --env PERFTEST_BUILD_JOBS "$diag" \
  timeout --signal=TERM --kill-after=10s "$PERFTEST_BUILD_TIMEOUT" \
  bash "$CONTAINER_REPO/scripts/mooncake_experiments/perftest_build.sh" \
  > "$host_results/$run_name/build.log" 2>&1; then
  echo 'Perftest preparation/validation failed; GPU test was not started'
  exit 1
fi
echo 'Build ready; running bounded CPU, GPU peer-memory and GPU DMA-BUF cases...'
phase=test
docker exec -w /tmp "${env_args[@]}" "$diag" \
  uv run --no-project --offline --no-python-downloads --python /usr/bin/python3 \
  python -u -B "$CONTAINER_REPO/scripts/mooncake_experiments/perftest_probe.py" &
exec_pid=$!
status=0
wait "$exec_pid" || status=$?
exit "$status"
