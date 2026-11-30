# Mooncake Store / PD synthetic trace 实验

本目录保存实验工具，配套的指标兼容修复见下文。适用于已准备的 Linux 宿主机和
`vllm-mooncake-v024` 容器。宿主机仓库应挂载到 `/workspace/vllm-study`，模型在
`/models`，结果目录 `/results` 应为可写的持久挂载。

## 一条命令运行

本地开发后提交并推送到 `origin/v0.24`，服务器在
`/data2/liziqian/vllm-workspace/vllm-study` 拉取该分支。
在服务器宿主机仓库根目录执行：

```bash
bash scripts/mooncake_experiments/run.sh
```

默认使用 GPU 3，单实例 `MooncakeStoreConnector`，回放 synthetic trace 的 20 条
可用请求，按 trace 时间戳发送，最大在途请求数 2。默认先验证 Store 与真实推理
能否共同工作。退出、出错或 Ctrl-C 时自动停止本次启动的 Master 和 vLLM 进程组；
原容器及其他进程不受清理逻辑影响。

运行时使用已校准为基线的容器 wheel。本目录脚本通过仓库挂载即时更新；修改
`vllm/` 下源码不会自动修改 wheel。启动前会比较挂载源码与运行时 Python 文件，
发现差异则停止，避免误测旧代码。后续对 vLLM 埋点时，需要将改动部署到运行时。

本实验配套的 v0.24 兼容修复位于
`vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py`：部分子 Connector
会产生 transfer stats，但没有实现 Prometheus exporter。原来的强制断言会使 API
输出处理线程退出。修复只跳过这些子项的 Prometheus 导出，保留 Store 导出和原有
文本统计。该问题也有[上游报告](https://github.com/vllm-project/vllm/issues/43828)。
这是基线加本地兼容修复，运行结果记录实际文件 SHA256。

将修复后的源码文件和本目录同步到服务器后，可一条命令备份、部署并运行：

```bash
bash scripts/mooncake_experiments/run.sh --sync-runtime
```

只替换容器内的 `multi_connector.py`，原件和哈希记录保存在结果根目录的
`*-runtime-backup` 目录；不重编译或修改 native 库。检测到容器内还有 vLLM 进程，
或所选 GPU 已被使用时拒绝同步。以后未改源码时仍可使用原来的运行命令。

所有可调整变量在 [config.sh](config.sh)。环境变量可覆盖配置，例如：

```bash
# 指定宿主机上的原始 trace；不用给新容器增加 dataset 挂载。
TRACE_PATH=/path/to/Mooncake/FAST25-release/traces/synthetic_trace.jsonl \
  bash scripts/mooncake_experiments/run.sh

# 单实例换 GPU，并扩大请求样本。
SINGLE_GPU=3 NUM_REQUESTS=100 bash scripts/mooncake_experiments/run.sh

# 1P1D：GPU 3 为 P，GPU 4 为 D；每个实例均使用一张 GPU，TP=1。
MODE=pd PREFILL_GPUS=3 DECODE_GPUS=4 \
  bash scripts/mooncake_experiments/run.sh

# 按 trace 原始时间戳调度，最多允许 4 条在途请求。
ARRIVAL_MODE=trace TIME_SCALE=1 MAX_CONCURRENCY=4 \
  bash scripts/mooncake_experiments/run.sh

# 只检查 trace、选择样本和生成计划，不启动 Master 或占用 GPU。
bash scripts/mooncake_experiments/run.sh --prepare-only
```

当前只有 GPU 3、4 可用，支持单实例或 1P1D。脚本也支持 2P1D 等比例，但需要
至少三张空闲 GPU；目前不要把 GPU 2 加入列表。GPU 4 到所有 RDMA 网卡都是
跨 NUMA 路径，现有 local protection error 仍需单独验证；指标兼容修复不解决
这个硬件访问路径问题。上述 PD 命令是待验证配置，不能视为已跑通。

`TRACE_PATH` 未指定时，依次查找工作区 Mooncake 仓库中的原始 `synthetic_trace.jsonl`
及旧工作目录中的已过滤 synthetic 文件。找不到会列出候选路径并停止，不会下载
其他 trace 或生成替代负载。选中哪个文件始终记录在结果中。

## 回放口径

按照 [Mooncake FAST'25 trace 说明](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md)：
每行含 `timestamp`、`input_length`、`output_length`、`hash_ids`；时间戳单位毫秒，
每个 hash ID 对应 512 tokens。trace 不包含原始文本或 token IDs。

本工具依据 hash ID 和固定 seed 确定性生成普通 token IDs，按请求精确截取长度，
直接提交 token IDs，不进行 decode/re-tokenize。相同 hash 块的 token 序列一致，
最后一个部分块与完整块共享相同的 token 前缀。生成结果用于回放长度与共享关系，
不用于评估语言质量。

- 默认 `OUTPUT_TOKENS=0`，保留 trace 输出长度；`ignore_eos` 和 `min_tokens`
  确保生成目标数量的 tokens。显式覆盖输出长度会记录在配置和 trace 摘要里。
- 默认 `MAX_MODEL_LEN=32768`，`OVERLONG_POLICY=skip`：跳过输入加输出超过上限的
  请求并计数，不截断 token 序列。设为 `error` 可在发现超长请求时停止。
- `TRACE_OFFSET` 按非空请求行跳过，`NUM_REQUESTS` 为之后选取的可用请求数；
  不打乱、不重复补足样本。达到文件末尾时明确报告实际选择数量。
- `ARRIVAL_MODE=trace` 按首条选中请求归零，毫秒乘 `0.001`，再乘 `TIME_SCALE`；
  `TIME_SCALE=0.1` 表示压缩到原时长的十分之一。
- 并发上限可能使实际发送晚于原计划。逐请求记录 `dispatch_lag_seconds`，用于
  识别压测客户端背压；不能把这种情况下的回放当作无限制的 open-loop 流量。
- TTFT 是从请求发出到第一个非空文本流事件的时间，字段为 `ttft_text_seconds`；
  文本事件不等于单个 token，因此不据此计算逐 token ITL。

### Prefix 复用分析

分析已保存的结果时，可传结果目录名或容器内路径。`ideal` 来自这次选中的
`selected_trace.jsonl`。如果有完整的回放前后指标，`observed_prefill` 会给出本地
GPU、Store 和合计的实测复用率，以 Prefill prompt token 为分母。

```bash
bash scripts/mooncake_experiments/run.sh --prefix-reuse d-out-1000-cur256
```

分析原始 trace 时，沿用回放的选样参数和 32K 默认长度门槛。下面直接检查
`TRACE_OFFSET=2404` 的 1000 条窗口，也可从原始 trace 扫描候选窗口。

```bash
MODE=pd PREFILL_GPUS=0,4 TRACE_OFFSET=2404 NUM_REQUESTS=1000 \
  bash scripts/mooncake_experiments/run.sh --prefix-reuse
```

```bash
MODE=pd PREFILL_GPUS=0,4 NUM_REQUESTS=1000 \
  bash scripts/mooncake_experiments/run.sh --prefix-reuse --scan-step 100
```

理想值按请求顺序匹配完整的 `HASH_BLOCK_TOKENS` 块，假设先前请求的 KV 立即可用并保持
驻留。`shared_prefix_pct` 是所有 P 共享时的理想复用率，`same_prefill_prefix_pct`
使用回放的轮询路由，`extra_cross_prefill_pp` 是两者相差的百分点。扫描以可用请求为
步长，按跨 P 共享增量排前五个窗口，返回可直接用于回放的 `trace_offset`。

## Store 与 PD 路径

`MODE=single` 只启用 `MooncakeStoreConnector`。`MODE=pd` 使用当前版本的
`MultiConnector`：第一个子 Connector 为 P→D 的 `MooncakeConnector`，第二个为
共享缓存的 `MooncakeStoreConnector`。P 的 Store 角色为 `kv_both`，D 的为
`kv_consumer`，与当前版本使用文档保持一致。PD 请求同时发往选中的 P 和 D，
传递相同 transfer ID，并检查两边的 HTTP 错误。P、D 各自采用轮询路由，路由结果
保存在逐请求记录里。此工具直接实现回放客户端的路由，不另外启动通用代理服务。

`STORE_PROTOCOL` 和 `PD_PROTOCOL` 分别配置两种传输的协议。`STORE_DEVICE` 只约束
Store 后端；PD 的 MooncakeConnector 按自身逻辑自动选择设备。
`MC_TE_FILTERS` 可限制两者发现的网卡（逗号分隔，留空则保留自动发现），所选
`STORE_DEVICE` 必须包含在允许列表内。此参数通过 Docker 显式透传，不能仅在
宿主机 export 而未传入容器。应根据 `nvidia-smi topo -m` 选择可访问 GPU 的路径，
不能将跨 NUMA 的 GPU/NIC 访问故障当作网络拥塞。各实例有独立端口
和 bootstrap 配置。模型、Store 内存贡献、KV 显存容量等按实例分配，增加实例时
也会增加总 CPU/GPU 内存需求。当前只支持同一宿主机，每实例一张 GPU。

容器使用 host 网络，Master RPC、Master admin/metrics、API 和 P 端 bootstrap 的
TCP 端口必须在宿主机上
空闲。发生冲突会列出具体端口、用途和应修改的配置变量，并保存 `ports.json`；
不会停止已有服务。可以覆盖 `MASTER_PORT`、`MASTER_METRICS_PORT`、`API_BASE_PORT`、
`BOOTSTRAP_BASE_PORT` 后重试。`KV_BASE_PORT` 用于 Connector 配置及各 Store 实例
的 IPC 标识，当前 Mooncake 路径不将其作为 TCP 监听端口探测。每次运行使用独立
的短 IPC 目录，P/D 各实例也有独立 lookup 路径。

`MASTER_PORT` 只配置 Master RPC；管理/指标 HTTP 服务独立使用
`MASTER_METRICS_PORT`（默认 19003），通过 `mooncake_master --metrics_port=...`
传入。启动前保存已安装二进制的 `--helpfull` 输出到 `master.help.txt`，并保存
`master.help.check.json`。帮助输出仅用于诊断，不会因未列出参数而阻止启动；以
实际 Master 启动、RPC 就绪状态和服务日志判断兼容性。gflags 的 `--helpshort`
会按文件名筛选参数，不能用于完整校验。无需修改或停止占用原默认 9003 的服务。

### 2P1D 对照 D 是否贡献 Store 内存

`STORE_SEGMENT_SIZE` 设置每个 P 的内存段大小。PD 模式下可通过
`DECODE_STORE_SEGMENT_SIZE` 单独设置每个 D 的贡献量。默认留空时 D 继承
`STORE_SEGMENT_SIZE`，正值为 D 自己的内存段大小，`0` 或 `0GB` 表示 D 作为 Store 客户端，
贡献 0 字节。D 在两组都保留 `MooncakeStoreConnector` 的 `kv_consumer` 角色和
`MooncakeConnector` 的 P→D 接收路径。P 仍可查询、读取和写入同一个 Store。

下面以总内存池 36 GiB 做 20 条请求的初始对照。每轮启动独立 Master 和空池，
固定 GPU 角色、网卡、trace 样本、原始到达时间和并发上限。

| 组别 | GPU0、GPU4（P）每实例 | GPU5（D） | 总容量 |
| --- | --- | --- | --- |
| A，D 不贡献 | 18 GiB | 0 GiB | 36 GiB |
| B，D 贡献 | 12 GiB | 12 GiB | 36 GiB |

```bash
run_pd_pool() {
  GPU_BUSY_MIB=1536 MODE=pd PREFILL_GPUS=0,4 DECODE_GPUS=5 \
    PD_PROTOCOL=rdma STORE_PROTOCOL=rdma STORE_DEVICE=mlx5_2 \
    MC_TE_FILTERS=mlx5_2 WITH_NVIDIA_PEERMEM=0 \
    STORE_SEGMENT_SIZE="$1" DECODE_STORE_SEGMENT_SIZE="$2" \
    ARRIVAL_MODE=trace TIME_SCALE=1 NUM_REQUESTS="${NUM_REQUESTS:-20}" MAX_CONCURRENCY=4 \
    MASTER_PORT=50161 MASTER_METRICS_PORT=19003 \
    API_BASE_PORT=18180 BOOTSTRAP_BASE_PORT=19180 \
    bash scripts/mooncake_experiments/run.sh
}

run_pd_pool 18GB 0
run_pd_pool 12GB 12GB
```

如果需要延长回放且宿主机与容器留有相应的可用内存，可以将总池扩到 96 GiB，
分别执行 `run_pd_pool 48GB 0` 和 `run_pd_pool 32GB 32GB`。两组使用相同的
`NUM_REQUESTS`，并核对分配失败与驱逐记录，判断池容量是否在影响比较。

先核对两组的 `selected_trace_sha256` 相同且 `status` 均为 `PASS`。查看
`master_segments.before.json` 的实际挂载容量，并结合 `master_segments.after.json`
的段使用量判断数据落点。如果 Master 没有提供明细接口，快照会保存错误，可从
`master.log` 的段挂载和容量记录确认实际内存池。

比较 `summary.json` 的 `output_tokens_per_second`、`successful_requests_per_second`
及 TTFT p95，并用 `dispatch_lag_seconds` 检查因在途上限造成的实际发送延迟。
正式读数可按 AB、BA、AB 顺序交替重跑，报告每对的吞吐差值和中位数。若要测量在
P 容量固定时直接加入 D 的综合效果，可额外比较 `12GB 0` 与 `12GB 12GB`，
此时池总容量也会从 24 GiB 增至 36 GiB。

### 2P1D 使用两块 RDMA 网卡

`DECODE_RDMA_DEVICE` 在 PD 模式下给 D 单独指定一块 HCA，应用于该实例的
Mooncake Transfer Engine 和 Store。留空时 D 继承 `STORE_DEVICE` 和
`MC_TE_FILTERS`。P 使用这两个公共参数。设置不同设备后，P→D 的两端分别通过
各自的 HCA，跨 P、D 的 Store 读写也使用这组设备。

复用上面的函数，从 D 入池的 4 请求试跑开始：

```bash
DECODE_RDMA_DEVICE=mlx5_3 NUM_REQUESTS=4 run_pd_pool 12GB 12GB
```

先看 `prefill*.log` 和 `decode0.log` 的设备与连接记录，再看
`host_metrics.jsonl` 里 `mlx5_2` 和 `mlx5_3` 的 IB 端口计数增量。端口计数包含
同卡上其他进程的流量。

做入池吞吐对照时，在每种网卡布局内各跑一组 A/B，再比较两组吞吐差值：

```bash
run_pd_pool 18GB 0
run_pd_pool 12GB 12GB
DECODE_RDMA_DEVICE=mlx5_3 run_pd_pool 18GB 0
DECODE_RDMA_DEVICE=mlx5_3 run_pd_pool 12GB 12GB
```

### 用 vLLM 默认推理参数跑两组 4 条和两组 300 条

`USE_VLLM_DEFAULTS=1` 让 vLLM 自行决定 dtype、模型长度、GPU KV 容量、调度上限、
编译、CUDA Graph、prefix caching 和引擎随机种子。脚本传入模型、服务地址和名称、
KV Connector 配置。`MAX_MODEL_LEN` 和 `SEED` 仍用于 trace 选样和构造输入 token。
脚本给所有 Store 实例设置 `PYTHONHASHSEED=0`，让不同进程使用一致的 prefix 块哈希，
并在 `versions.json` 记录该值。

每次调用运行一轮。先分别跑 D 入池和 D 不入池的 4 条试验。检查两轮结果后，再按相同
配置各跑 300 条。两组的总池均为 240 GiB，计划到达时间取自 trace 原始时间戳。

```bash
run_pd_trace() {
  GPU_BUSY_MIB=1536 MODE=pd USE_VLLM_DEFAULTS=1 PREFILL_GPUS=0,4 DECODE_GPUS=5 \
    PD_PROTOCOL=rdma STORE_PROTOCOL=rdma \
    STORE_DEVICE=mlx5_2 MC_TE_FILTERS=mlx5_2 DECODE_RDMA_DEVICE=mlx5_3 \
    WITH_NVIDIA_PEERMEM=0 TRACE_OFFSET=0 OUTPUT_TOKENS=0 \
    NUM_REQUESTS="$1" STORE_SEGMENT_SIZE="$2" DECODE_STORE_SEGMENT_SIZE="$3" \
    ARRIVAL_MODE=trace TIMESTAMP_MULTIPLIER=0.001 TIME_SCALE=1 MAX_CONCURRENCY=4 \
    STARTUP_TIMEOUT=1200 BENCHMARK_TIMEOUT=3600 \
    MASTER_PORT=50161 MASTER_METRICS_PORT=19003 \
    API_BASE_PORT=18180 BOOTSTRAP_BASE_PORT=19180 \
    bash scripts/mooncake_experiments/run.sh
}
```

| 单独执行的命令 | 用途 |
| --- | --- |
| `run_pd_trace 4 80GB 80GB` | D 入池试跑 |
| `run_pd_trace 4 120GB 0` | D 不入池试跑 |
| `run_pd_trace 300 80GB 80GB` | D 入池长跑 |
| `run_pd_trace 300 120GB 0` | D 不入池长跑 |

每轮会保存独立的结果目录。比较两份 300 条结果时，检查请求数、trace SHA256、
Store 失败键数和传输错误，再读取 `summary.json` 的输出 token 吞吐和请求吞吐。

## 结果与判断

### 独立检查 CPU/GPU Store 缓冲区

单实例也报 RDMA 本地保护错误时，先用小缓冲区测试隔离 vLLM：

```bash
SINGLE_GPU=3 STORE_DEVICE=mlx5_2 MC_TE_FILTERS=mlx5_2 \
MASTER_PORT=50161 MASTER_METRICS_PORT=19003 \
bash scripts/mooncake_experiments/run.sh --probe-store
```

无需模型或 trace，使用相同的 embedded Store 拓扑、64 MiB CPU 池和 16 MiB 本地缓冲区，
先测 CPU、再测所选 GPU。每种内存分别测试 64 KiB 单缓冲区与 1 MiB 双缓冲区的注册、
写入、存在性、读回和逐字节校验，所有已注册 tensor 都存活到 Store 关闭。
该测试只使用 `SINGLE_GPU`，不使用 PD 的 GPU 列表。启动前检查 GPU 是否空闲及 Master 端口。
`PROBE_TIMEOUT`（默认 90 秒）限制整个测试；超时、传输故障或 Ctrl-C 后清理本次子进程。
结果位于 `/results/<UTC时间>-store-probe-<进程号>`，`probe.progress.json` 保存最后一个操作阶段，
`probe.environment.json` 保存驱动、peer-memory 模块及相关环境变量。`--diagnose` 也支持该目录。

CPU 成功而 GPU 失败，说明无需 vLLM 即可复现 GPU 缓冲区路径故障；两者成功则继续检查
vLLM 的 KV 分配、注册范围和并发访问。小缓冲区通过不能证明大 KV 缓冲区或跨节点传输正常。

对于 NVIDIA Open 驱动、Linux 5.12 及以上的环境，可以对照显存注册路径：在上述命令前增加
`WITH_NVIDIA_PEERMEM=0` 强制使用 DMA-BUF，设为 `1` 强制使用依赖 peer-memory 模块的
`ibv_reg_mr` 路径。硬件、驱动和 RDMA 库仍须支持相应机制；满足版本条件不保证测试成功。
默认留空，继承容器环境及 Mooncake 自身默认选择；脚本仅在显式非空时传入 Docker。
该设置也适用于正式 trace 实验，实际值记录在运行配置和 probe 环境记录中。
这只是每次启动时的环境变量，不修改驱动、不卸载模块。参见
[Mooncake 官方构建说明](https://kvcache-ai.github.io/Mooncake/getting_started/build.html)。

### 独立原生 RDMA 对照

当 Store 小测试的 GPU put 失败时，用不依赖 Mooncake 的 CUDA perftest 作交叉验证：

```bash
SINGLE_GPU=3 STORE_DEVICE=mlx5_2 bash scripts/mooncake_experiments/run.sh --probe-rdma
```

宿主机脚本从原容器保存文件系统快照，创建仅暴露所选 GPU UUID 的独立诊断容器，挂载仓库和
结果目录。首次运行在诊断容器中通过 apt 安装构建依赖，从官方仓库下载固定的 perftest
`26.07.8`（commit 前缀 `a31f9ea`），编译并检查 CUDA/DMA-BUF 支持。
构建日志保存在结果目录的 `build.log`，总构建超时默认 1200 秒；后续复用该诊断容器和二进制。
该版本 `ib_write_bw --help` 即使正常打印帮助也可能返回 1；脚本记录退出码到
`perftest.help.exit.txt`，同时检查编译宏和帮助中的 CUDA/DMA-BUF 选项。异常退出码或缺失选项
仍会停止，并明确打印原因。`perftest.config.log` 保存 configure 的详细检测记录。
原容器的包和进程不由该脚本修改或停止。脚本需要网络访问 apt 源和 GitHub。

依次运行 CPU、GPU peer-memory、GPU DMA-BUF 三组 `ib_write_bw`，默认每组 64 KiB、100 次，
每组超时 60 秒。服务端和客户端使用相同参数，两端都在本机、使用同一网卡；GPU 用例的两个
进程均只访问选定的一张 GPU。就绪检查读取 `/proc/net/tcp*`，不占用 perftest 的握手连接。
CPU 基线失败时跳过 GPU 用例。默认端口为 18515–18517，可修改 `PERFTEST_BASE_PORT`；
`PERFTEST_IB_PORT`、`PERFTEST_GID_INDEX`、`PERFTEST_SIZE`、`PERFTEST_ITERS` 等也在 config 中。
退出或 Ctrl-C 时停止本次诊断容器，保留容器、镜像、已构建工具和 `/results/*-rdma-*` 日志。

这里的 `PASS` 仅表示 verbs 传输完成，未进行逐字节数据校验；同机同卡用例也不证明跨节点带宽。
诊断容器安装的 RDMA 用户态库可能与原环境不同，包版本、动态链接信息和构建配置均保存在结果中。
原生测试失败需要结合 CPU 基线、注册阶段和完成错误分析；不能只凭失败就断定硬件故障。
原生测试成功则进一步比较 Mooncake 的注册逻辑及两套用户态库，而非直接归因于 vLLM。

### 查看运行结果

原生测试在两张网卡上均表现为 CPU 成功、GPU 本地保护错误时，可在宿主机读取相关 PCIe 路径：

```bash
sudo env SINGLE_GPU=3 GDR_NICS=mlx5_2,mlx5_3 \
bash scripts/mooncake_experiments/run.sh --inspect-gdr
```

此入口只查询选定 GPU、网卡及其上游桥的 ACS/链路/错误状态、GPU BAR1、驱动/固件和
IOMMU/peer-memory 启动消息；不启动测试或修改 PCI 配置、模块、驱动。使用 sudo 是为了
读取完整的 PCIe 扩展配置和内核消息。缺少 ACS 输出不等于已确认 ACS 关闭。

只查看最近一次实际运行的关键错误，无需加载模型或重新压测：

```bash
bash scripts/mooncake_experiments/run.sh --diagnose
# 也可指定容器内的结果目录。
bash scripts/mooncake_experiments/run.sh --diagnose /results/20261126T101347Z-pd-1676528
```

报告保留首个错误及上下文、请求失败摘要，过滤 Master 的长心跳统计行；完整日志仍保留。
回放期间每 0.5 秒检查子进程和新增的 RDMA 错误日志，发现 local protection error、
重试耗尽或 all rails failed 后取消在途请求并结束本次实验，保存失败原因和传输错误记录。
手动 Ctrl-C 对应的 `SystemExit: 143` 只表示中断退出，应结合更早的组件日志定位原始故障。

每次运行创建唯一的 `/results/<UTC时间>-<模式>-<进程号>` 目录。在当前服务器，
它对应宿主机的 `/data2/liziqian/vllm-workspace/mooncake-results-v024` 下同名目录。

| 文件 | 内容 |
| --- | --- |
| `config.json` / `plan.json` | 参数、宿主机源码 commit、实例及实际启动命令 |
| `master_command.json` / `master.help.txt` | Master 实际命令及已安装版本的 CLI 帮助 |
| `selected_trace.jsonl` / `trace_summary.json` | 实际样本、跳过数量、选择数据的 SHA256 |
| `versions.json` / `prompt_digests.json` | 依赖版本、脚本 SHA256、生成 token 序列摘要 |
| `runtime_python_diffs.json` | 挂载源码与运行时 Python 文件的比较结果 |
| `mooncake.json` / `mooncake.decode.json` | 默认 Store 配置及显式设置的 D 配置 |
| `master_segments.before.json` / `master_segments.after.json` | 单独配置 D 的容量或网卡时保存的 Master 段容量和使用量 |
| `ports.json` | 实际 TCP 监听端口的启动前检查，含冲突端口和用途 |
| `master.log` / `single0.log` / `prefill*.log` / `decode*.log` | 服务日志 |
| `requests.jsonl` / `summary.json` | 路由、发送延迟、HTTP 错误、用量校验、结果汇总 |
| `metrics.before.*.prom` / `metrics.after.*.prom` | 各实例 Prometheus 原始指标 |
| `store_counters.json` | 各实例 Store 操作计数的增量 |
| `host_metrics.jsonl` | GPU 状态、物理网卡及 IB 端口原始计数的定时采样 |
| `transport_errors.json` | RDMA 本地保护错误、重试耗尽等日志行的计数与样例 |
| `failure.json` | 提前失败或被中断的原因 |

`PASS` 需要所有选中请求返回正确的输入/输出 token 数，至少观察到成功 Store 写入，
且已上报的 Store 失败 key 数为零。`PASS` 不要求一定发生 Store 读取；复用验证
需要另行分析 `load_get` 指标及本地缓存行为。
若服务日志出现 local protection error、transport retry counter exceeded 或
all rails failed，即使 HTTP 请求均返回 200，也不会报告 `PASS`；计数为日志行数，
不是去重后的传输失败次数。

Store 操作计数是逻辑操作字节，不等于物理网卡字节。网卡采样包含其他业务流量；
IB 计数按设备原始单位保存，未换算成网络 bytes。默认秒级采样不能识别微突发。
本机 Store 命中、P/D 传输成功及 RDMA 初始化成功都不等于发生了跨节点网络传输，
本工具的结果不能直接证明网络拥塞或拥塞导致的服务瓶颈。

## 本地验证

CPU-only 测试覆盖 trace 校验、部分块共享、跨 Python hash seed 的确定性、
PD 角色/端口规划、流响应错误、P 侧失败传播、任务取消及客户端背压记录。

```bash
.venv/bin/python -m unittest discover -s scripts/mooncake_experiments -p 'test_*.py' -v
```

完整 GPU/RDMA 推理需要在服务器执行；本地测试不能替代该项验证。
