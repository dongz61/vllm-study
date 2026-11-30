# Configuration for run.sh. Environment variables override these defaults.
# One GPU per vLLM instance. MODE=pd uses MultiConnector for P/D + Store.
export MODE=${MODE:-single}                         # single | pd
export SINGLE_GPU=${SINGLE_GPU:-3}
export PREFILL_GPUS=${PREFILL_GPUS:-3}               # comma-separated instance GPUs
export DECODE_GPUS=${DECODE_GPUS:-4}                 # current available pair: 3,4
export CONTAINER=${CONTAINER:-vllm-mooncake-v024}
export CONTAINER_REPO=${CONTAINER_REPO:-/workspace/vllm-study}
export MODEL=${MODEL:-/models/Qwen3-8B}
export SERVED_MODEL=${SERVED_MODEL:-qwen3-8b}
export USE_VLLM_DEFAULTS=${USE_VLLM_DEFAULTS:-0}

# Host path, not a container path. Empty = discover an existing synthetic trace.
# Prefer synthetic_trace.jsonl; filtered traces are a fallback, recorded in logs.
export TRACE_PATH=${TRACE_PATH:-}
export NUM_REQUESTS=${NUM_REQUESTS:-20}
export TRACE_OFFSET=${TRACE_OFFSET:-0}               # requests skipped before selection
export HASH_BLOCK_TOKENS=${HASH_BLOCK_TOKENS:-512}
export TIMESTAMP_MULTIPLIER=${TIMESTAMP_MULTIPLIER:-0.001} # trace ms -> seconds
export TIME_SCALE=${TIME_SCALE:-1}                  # 0.1 = ten times faster
export ARRIVAL_MODE=${ARRIVAL_MODE:-trace}           # trace | rate
export REQUEST_RATE=${REQUEST_RATE:-1}              # only for rate mode
export MAX_CONCURRENCY=${MAX_CONCURRENCY:-2}
export OUTPUT_TOKENS=${OUTPUT_TOKENS:-0}             # 0 = use trace output_length
export OVERLONG_POLICY=${OVERLONG_POLICY:-skip}     # skip | error; never truncate
export SEED=${SEED:-42}

export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export KV_CACHE_GIB=${KV_CACHE_GIB:-8}               # per GPU
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.5}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
export MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2048}
export GPU_BUSY_MIB=${GPU_BUSY_MIB:-512}             # refuse GPUs already this busy
export STORE_SEGMENT_SIZE=${STORE_SEGMENT_SIZE:-8GB} # CPU pool per vLLM instance
export DECODE_STORE_SEGMENT_SIZE=${DECODE_STORE_SEGMENT_SIZE:-} # blank=inherit; 0=client only
export STORE_BUFFER_SIZE=${STORE_BUFFER_SIZE:-256MB}
export STORE_PROTOCOL=${STORE_PROTOCOL:-rdma}
export STORE_DEVICE=${STORE_DEVICE:-mlx5_0}
export DECODE_RDMA_DEVICE=${DECODE_RDMA_DEVICE:-}    # blank=inherit; one device for D
export PD_PROTOCOL=${PD_PROTOCOL:-rdma}
export MC_TE_FILTERS=${MC_TE_FILTERS:-}              # blank=all; e.g. mlx5_2
export WITH_NVIDIA_PEERMEM=${WITH_NVIDIA_PEERMEM:-}  # blank=container default; 0=DMA-BUF, 1=peermem
export HOST_IP=${HOST_IP:-10.156.112.209}

export MASTER_PORT=${MASTER_PORT:-50061}
export MASTER_METRICS_PORT=${MASTER_METRICS_PORT:-19003} # Master admin/metrics HTTP
export API_BASE_PORT=${API_BASE_PORT:-18080}
export KV_BASE_PORT=${KV_BASE_PORT:-21000}
export BOOTSTRAP_BASE_PORT=${BOOTSTRAP_BASE_PORT:-19080}
export STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-600}
export REQUEST_TIMEOUT=${REQUEST_TIMEOUT:-300}
export BENCHMARK_TIMEOUT=${BENCHMARK_TIMEOUT:-1800}
export MONITOR_INTERVAL=${MONITOR_INTERVAL:-1}
export RESULT_ROOT=${RESULT_ROOT:-/results}
export PROBE_TIMEOUT=${PROBE_TIMEOUT:-90}           # --probe-store total seconds
export PERFTEST_BASE_PORT=${PERFTEST_BASE_PORT:-18515}
export PERFTEST_CASE_TIMEOUT=${PERFTEST_CASE_TIMEOUT:-60}
export PERFTEST_BUILD_TIMEOUT=${PERFTEST_BUILD_TIMEOUT:-1200}
export PERFTEST_BUILD_JOBS=${PERFTEST_BUILD_JOBS:-4}
export PERFTEST_IB_PORT=${PERFTEST_IB_PORT:-1}
export PERFTEST_GID_INDEX=${PERFTEST_GID_INDEX:-}     # empty=perftest default
export PERFTEST_SIZE=${PERFTEST_SIZE:-65536}
export PERFTEST_ITERS=${PERFTEST_ITERS:-100}
export GDR_NICS=${GDR_NICS:-mlx5_2,mlx5_3}          # host PCIe inspection only
