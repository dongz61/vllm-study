# SPDX-License-Identifier: Apache-2.0
"""Supervise a single-host Mooncake Store trace experiment, outside vLLM itself."""

import argparse
import asyncio
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

from diagnose import TRANSPORT_ERRORS, log_excerpt
from trace_utils import TokenBuilder, percentile, scheduled_offsets, select_rows

STORE_HASH_SEED = "0"

STRINGS = {
    "MODE": "single",
    "SINGLE_GPU": "3",
    "PREFILL_GPUS": "3",
    "DECODE_GPUS": "4",
    "MODEL": "/models/Qwen3-8B",
    "SERVED_MODEL": "qwen3-8b",
    "USE_VLLM_DEFAULTS": "0",
    "TRACE_PATH": "",
    "ARRIVAL_MODE": "trace",
    "OVERLONG_POLICY": "skip",
    "STORE_SEGMENT_SIZE": "8GB",
    "DECODE_STORE_SEGMENT_SIZE": "",
    "STORE_BUFFER_SIZE": "256MB",
    "STORE_PROTOCOL": "rdma",
    "STORE_DEVICE": "mlx5_0",
    "DECODE_RDMA_DEVICE": "",
    "PD_PROTOCOL": "rdma",
    "MC_TE_FILTERS": "",
    "WITH_NVIDIA_PEERMEM": "",
    "HOST_IP": "10.156.112.209",
    "SOURCE_COMMIT": "unknown",
    "RUN_DIR": "",
    "CONTAINER": "vllm-mooncake-v024",
    "CONTAINER_REPO": "/workspace/vllm-study",
}
INTEGERS = {
    "NUM_REQUESTS": (20, 1),
    "TRACE_OFFSET": (0, 0),
    "HASH_BLOCK_TOKENS": (512, 1),
    "MAX_CONCURRENCY": (2, 1),
    "OUTPUT_TOKENS": (0, 0),
    "SEED": (42, 0),
    "MAX_MODEL_LEN": (32768, 1),
    "MAX_NUM_SEQS": (4, 1),
    "MAX_BATCHED_TOKENS": (2048, 1),
    "GPU_BUSY_MIB": (512, 0),
    "MASTER_PORT": (50061, 1),
    "MASTER_METRICS_PORT": (19003, 1),
    "API_BASE_PORT": (18080, 1),
    "KV_BASE_PORT": (21000, 1),
    "BOOTSTRAP_BASE_PORT": (19080, 1),
}
FLOATS = {
    "TIMESTAMP_MULTIPLIER": 0.001,
    "TIME_SCALE": 1,
    "REQUEST_RATE": 1,
    "KV_CACHE_GIB": 8,
    "GPU_MEMORY_UTILIZATION": 0.5,
    "STARTUP_TIMEOUT": 600,
    "REQUEST_TIMEOUT": 300,
    "BENCHMARK_TIMEOUT": 1800,
    "MONITOR_INTERVAL": 1,
}


def settings(environ=None):
    env = os.environ if environ is None else environ
    cfg = {name: env.get(name, default) for name, default in STRINGS.items()}
    for name, (default, minimum) in INTEGERS.items():
        cfg[name] = int(env.get(name, default))
        if cfg[name] < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
    for name, default in FLOATS.items():
        cfg[name] = float(env.get(name, default))
        if not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, choices in {
        "MODE": ("single", "pd"),
        "USE_VLLM_DEFAULTS": ("0", "1"),
        "ARRIVAL_MODE": ("trace", "rate"),
        "OVERLONG_POLICY": ("skip", "error"),
        "STORE_PROTOCOL": ("rdma", "tcp"),
        "PD_PROTOCOL": ("rdma", "tcp"),
    }.items():
        if cfg[name] not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    if cfg["GPU_MEMORY_UTILIZATION"] > 1:
        raise ValueError("GPU_MEMORY_UTILIZATION must be <= 1")
    device_name = r"[A-Za-z0-9_.:-]+"
    if cfg["MC_TE_FILTERS"]:
        devices = [name.strip() for name in cfg["MC_TE_FILTERS"].split(",")]
        if any(not re.fullmatch(device_name, name) for name in devices):
            raise ValueError("MC_TE_FILTERS must be a comma-separated NIC allow-list")
        if (
            cfg["STORE_PROTOCOL"] == "rdma"
            and cfg["STORE_DEVICE"]
            and cfg["STORE_DEVICE"] not in devices
        ):
            raise ValueError("STORE_DEVICE must be included in MC_TE_FILTERS")
        cfg["MC_TE_FILTERS"] = ",".join(devices)
    decode_device = cfg["DECODE_RDMA_DEVICE"].strip()
    if decode_device and not re.fullmatch(device_name, decode_device):
        raise ValueError("DECODE_RDMA_DEVICE must name one NIC")
    cfg["DECODE_RDMA_DEVICE"] = decode_device
    return cfg


def gpu_ids(value):
    ids = [item.strip() for item in value.split(",")]
    if not ids or any(not item.isdecimal() for item in ids):
        raise ValueError("GPU settings must be non-empty comma-separated GPU indices")
    # Canonicalize so 01 and 1 cannot accidentally select the same GPU twice.
    return [str(int(item)) for item in ids]


def engine_plan(cfg):
    if cfg["MODE"] == "single":
        ids = gpu_ids(cfg["SINGLE_GPU"])
        if len(ids) != 1:
            raise ValueError("SINGLE_GPU must identify exactly one GPU")
        layout = [("single0", ids[0], "single")]
    else:
        layout = [
            (f"prefill{i}", gpu, "prefill")
            for i, gpu in enumerate(gpu_ids(cfg["PREFILL_GPUS"]))
        ]
        layout += [
            (f"decode{i}", gpu, "decode")
            for i, gpu in enumerate(gpu_ids(cfg["DECODE_GPUS"]))
        ]
    ids = [gpu for _, gpu, _ in layout]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "Each instance needs a different GPU; P/D lists must not overlap"
        )
    engines = []
    for i, (name, gpu, role) in enumerate(layout):
        engine = {
            "name": name,
            "gpu": gpu,
            "role": role,
            "port": cfg["API_BASE_PORT"] + i,
            "kv_port": cfg["KV_BASE_PORT"] + i * 10,
            "bootstrap_port": cfg["BOOTSTRAP_BASE_PORT"] + i,
        }
        if role == "decode" and cfg["DECODE_RDMA_DEVICE"]:
            engine["rdma_device"] = cfg["DECODE_RDMA_DEVICE"]
        engines.append(engine)
    ports = list(tcp_listeners(cfg, engines))
    if len(set(ports)) != len(ports) or any(not 0 < p < 65536 for p in ports):
        raise ValueError("Port ranges overlap or exceed 65535")
    return engines, ports


def tcp_listeners(cfg, engines):
    listeners = [
        (cfg["MASTER_PORT"], "Mooncake Master RPC (MASTER_PORT)"),
        (
            cfg["MASTER_METRICS_PORT"],
            "Mooncake Master admin/metrics (MASTER_METRICS_PORT)",
        ),
    ]
    for engine in engines:
        listeners.append((engine["port"], f"{engine['name']} API (API_BASE_PORT)"))
        if engine["role"] == "prefill":
            listeners.append(
                (
                    engine["bootstrap_port"],
                    f"{engine['name']} bootstrap (BOOTSTRAP_BASE_PORT)",
                )
            )
    ports = [port for port, _ in listeners]
    if len(set(ports)) != len(ports):
        raise ValueError("Port ranges overlap")
    return dict(listeners)


def check_tcp_ports(cfg, engines, report_path):
    report = []
    for port, purpose in tcp_listeners(cfg, engines).items():
        entry = {"port": port, "purpose": purpose, "status": "available"}
        try:
            with socket.socket() as probe:
                # Like the actual servers, allow reuse after a closed connection
                # enters TIME_WAIT; an existing listener still blocks this bind.
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("0.0.0.0", port))
        except OSError as exc:
            entry.update(status="unavailable", errno=exc.errno, error=str(exc))
        report.append(entry)
    write_json(report_path, report)
    conflicts = [entry for entry in report if entry["status"] != "available"]
    if conflicts:
        details = "\n".join(
            f"  {entry['port']}: {entry['purpose']}: {entry['error']}"
            for entry in conflicts
        )
        raise RuntimeError(
            f"TCP ports unavailable before service startup:\n{details}\n"
            "The container uses host networking, so host services share these ports. "
            "Change the indicated config variables; no existing service was stopped. "
            f"Full report: {report_path}"
        )


def master_command(cfg):
    return [
        "mooncake_master",
        f"--port={cfg['MASTER_PORT']}",
        f"--metrics_port={cfg['MASTER_METRICS_PORT']}",
    ]


def check_master_options(run):
    # Gflags --helpshort filters by executable/source filename and may omit
    # valid flags for renamed binaries. Full help is diagnostic only: actual
    # startup and RPC readiness below determine whether the command works.
    command = ["mooncake_master", "--helpfull"]
    error = None
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        output, returncode = result.stdout, result.returncode
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        returncode = None
        error = "Master help probe timed out after 15 seconds"
    (run / "master.help.txt").write_text(output)
    missing = [
        flag
        for flag in ("port", "metrics_port")
        if not re.search(rf"(?m)^\s*--?{flag}\b", output)
    ]
    report = {
        "command": command,
        "exit_code": returncode,
        "missing_flags_in_help": missing,
        "diagnostic_only": True,
        "error": error,
    }
    write_json(run / "master.help.check.json", report)
    if returncode not in (0, 1) or missing:
        print(
            f"Master help is inconclusive (exit={returncode}, "
            f"flags not listed={missing}); continuing to actual startup. "
            f"Diagnostics: {run / 'master.help.txt'}",
            flush=True,
        )
    return report


def connector_config(cfg, engine):
    store = {
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_port": engine["kv_port"] + 1,
        # Store lookups use an IPC filename, NOT kv_port as a TCP listener.
        "kv_connector_extra_config": {"lookup_rpc_port": engine["kv_port"] + 1},
    }
    if cfg["MODE"] == "single":
        return store
    role = "kv_producer" if engine["role"] == "prefill" else "kv_consumer"
    # The decode-side P/D connector takes precedence over a Store hit.
    # Prefillers can load shared prefixes from Store; saves go to both children.
    store["kv_role"] = "kv_both" if engine["role"] == "prefill" else "kv_consumer"
    return {
        "kv_connector": "MultiConnector",
        "kv_role": role,
        "kv_port": engine["kv_port"],
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": role,
                    "kv_port": engine["kv_port"],
                    "kv_connector_extra_config": {
                        "mooncake_protocol": cfg["PD_PROTOCOL"]
                    },
                },
                store,
            ]
        },
    }


def engine_command(cfg, engine):
    command = [
        "/usr/local/bin/vllm",
        "serve",
        cfg["MODEL"],
        "--host",
        "127.0.0.1",
        "--port",
        str(engine["port"]),
        "--served-model-name",
        cfg["SERVED_MODEL"],
    ]
    if cfg["USE_VLLM_DEFAULTS"] == "0":
        command += [
            "--dtype",
            "bfloat16",
            "--max-model-len",
            str(cfg["MAX_MODEL_LEN"]),
            "--max-num-seqs",
            str(cfg["MAX_NUM_SEQS"]),
            "--max-num-batched-tokens",
            str(cfg["MAX_BATCHED_TOKENS"]),
            "--gpu-memory-utilization",
            str(cfg["GPU_MEMORY_UTILIZATION"]),
            "--kv-cache-memory-bytes",
            str(int(cfg["KV_CACHE_GIB"] * 1024**3)),
            "--enforce-eager",
            "--compilation-config",
            '{"mode":0}',
            "--enable-prefix-caching",
            "--seed",
            str(cfg["SEED"]),
        ]
    return [
        *command,
        "--kv-transfer-config",
        json.dumps(connector_config(cfg, engine)),
    ]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_store_configs(cfg, engines, run):
    store = {
        "mode": "embedded",
        "metadata_server": "P2PHANDSHAKE",
        "master_server_address": f"127.0.0.1:{cfg['MASTER_PORT']}",
        "global_segment_size": cfg["STORE_SEGMENT_SIZE"],
        "local_buffer_size": cfg["STORE_BUFFER_SIZE"],
        "protocol": cfg["STORE_PROTOCOL"],
        "device_name": cfg["STORE_DEVICE"],
        "enable_offload": False,
    }
    default_path = run / "mooncake.json"
    write_json(default_path, store)
    paths = {engine["name"]: default_path for engine in engines}
    decode_size = cfg["DECODE_STORE_SEGMENT_SIZE"].strip()
    decode_device = cfg["DECODE_RDMA_DEVICE"]
    if cfg["MODE"] == "pd" and (decode_size or decode_device):
        client_only = bool(
            re.fullmatch(r"(?:0+(?:\.0*)?|\.0+)\s*(?:[kmg]?b)?", decode_size, re.I)
        )
        segment_size = decode_size or store["global_segment_size"]
        decode_path = run / "mooncake.decode.json"
        write_json(
            decode_path,
            {
                **store,
                "mode": "standalone-store" if client_only else "embedded",
                "global_segment_size": 0 if client_only else segment_size,
                "device_name": decode_device or store["device_name"],
            },
        )
        for engine in engines:
            if engine["role"] == "decode":
                paths[engine["name"]] = decode_path
    return paths


def active_vllm_processes():
    active = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            status = (process / "status").read_text()
            if re.search(r"(?m)^State:\s+[ZX]", status):
                continue
            args = (
                (process / "cmdline").read_bytes().decode(errors="replace").split("\0")
            )
            name = (process / "comm").read_text().strip()
            is_server = "serve" in args and any(
                Path(arg).name == "vllm" for arg in args
            )
            if (
                is_server
                or name.startswith("VLLM::")
                or any("vllm.entrypoints.openai.api_server" in arg for arg in args)
            ):
                active.append(int(process.name))
        except (OSError, ValueError):
            continue
    return active


def sync_runtime(cfg):
    active = active_vllm_processes()
    if active:
        raise RuntimeError(
            f"Cannot update Python files while vLLM is running: {active}"
        )
    engines, _ = engine_plan(cfg)
    for gpu in gpu_snapshot([engine["gpu"] for engine in engines]):
        if int(gpu["used_mib"]) >= cfg["GPU_BUSY_MIB"]:
            raise RuntimeError(
                f"GPU {gpu['index']} is busy; stop the old run before syncing"
            )
    runtime = Path(importlib.util.find_spec("vllm").origin).parent
    relative = Path("distributed/kv_transfer/kv_connector/v1/multi_connector.py")
    source = Path(cfg["CONTAINER_REPO"]) / "vllm" / relative
    target = runtime / relative
    desired, previous = source.read_bytes(), target.read_bytes()
    if desired == previous:
        print("MultiConnector runtime already matches mounted source", flush=True)
        return
    backup = Path(cfg["RUN_DIR"] + "-runtime-backup")
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "multi_connector.py").write_bytes(previous)
    write_json(
        backup / "manifest.json",
        {
            "source": str(source),
            "target": str(target),
            "before_sha256": hashlib.sha256(previous).hexdigest(),
            "after_sha256": hashlib.sha256(desired).hexdigest(),
            "scope": "Python metrics dispatch only; native libraries unchanged",
        },
    )
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        temporary.write(desired)
        temporary_path = Path(temporary.name)
    try:
        os.chmod(temporary_path, target.stat().st_mode & 0o777)
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)
    if target.read_bytes() != desired:
        raise RuntimeError("Runtime file verification failed")
    print(f"Deployed MultiConnector Python fix; original saved in {backup}", flush=True)


def prepare(cfg):
    engines, _ = engine_plan(cfg)
    if not cfg["RUN_DIR"]:
        raise ValueError("RUN_DIR is required; use run.sh")
    run = Path(cfg["RUN_DIR"])
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", cfg)
    rows, stats = select_rows(
        sys.stdin,
        count=cfg["NUM_REQUESTS"],
        offset=cfg["TRACE_OFFSET"],
        block_tokens=cfg["HASH_BLOCK_TOKENS"],
        max_model_len=cfg["MAX_MODEL_LEN"],
        output_tokens=cfg["OUTPUT_TOKENS"],
        overlong=cfg["OVERLONG_POLICY"],
    )
    trace = run / "selected_trace.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stats["selected_trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
    stats["source_host_path"] = cfg["TRACE_PATH"]
    stats["output_lengths_overridden"] = cfg["OUTPUT_TOKENS"] != 0
    stats["arrival_mode"] = cfg["ARRIVAL_MODE"]
    offsets = scheduled_offsets(
        rows,
        mode=cfg["ARRIVAL_MODE"],
        timestamp_multiplier=cfg["TIMESTAMP_MULTIPLIER"],
        time_scale=cfg["TIME_SCALE"],
        request_rate=cfg["REQUEST_RATE"],
    )
    stats["scheduled_span_seconds"] = offsets[-1]
    write_json(run / "trace_summary.json", stats)
    write_json(
        run / "plan.json",
        [{**engine, "command": engine_command(cfg, engine)} for engine in engines],
    )
    write_json(run / "master_command.json", master_command(cfg))
    print(json.dumps(stats, indent=2), flush=True)
    print("Instances:", [(e["name"], e["gpu"]) for e in engines], flush=True)
    if offsets[-1] >= cfg["BENCHMARK_TIMEOUT"]:
        raise ValueError(
            "Trace span exceeds BENCHMARK_TIMEOUT; adjust count/time scale"
        )


class Supervisor:
    def __init__(self, run):
        self.run = run
        self.children = []

    def start(self, name, command, env):
        log = (self.run / f"{name}.log").open("w")
        try:
            child = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        self.children.append((name, child, log))
        print(f"Started {name}: PID {child.pid}", flush=True)

    def check(self):
        for name, child, _ in self.children:
            if child.poll() is not None:
                raise RuntimeError(f"{name} exited with code {child.returncode}")

    def stop(self):
        # Kill only process groups created by this run, including engine workers.
        for _, child, _ in reversed(self.children):
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
        for _, child, log in reversed(self.children):
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            log.close()

    def tail_logs(self):
        for name, _, log in self.children:
            log.flush()
            print(f"\n=== {name}.log ===", flush=True)
            print(log_excerpt(self.run / f"{name}.log"), flush=True)


def gpu_snapshot(ids):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + ",".join(ids),
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    return [
        dict(
            zip(
                ("index", "uuid", "name", "total_mib", "used_mib", "util_pct"),
                [item.strip() for item in row],
            )
        )
        for row in csv.reader(output.splitlines())
    ]


def network_snapshot():
    values = {}
    for nic in Path("/sys/class/net").glob("*"):
        if not (nic / "device").exists():
            continue
        for counter in ("rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped"):
            path = nic / "statistics" / counter
            with suppress(OSError, ValueError):
                values[f"net/{nic.name}/{counter}"] = int(path.read_text())
    for device in Path("/sys/class/infiniband").glob("*"):
        for port in (device / "ports").glob("*"):
            paths = list((port / "counters").glob("*"))
            paths += [
                p
                for p in (port / "hw_counters").glob("*")
                if re.search("cnp|ecn|cong|retrans|retry|out_of_buffer", p.name)
            ]
            for path in paths:
                with suppress(OSError, ValueError):
                    values[
                        f"ib/{device.name}/{port.name}/{path.parent.name}/{path.name}"
                    ] = int(path.read_text())
    return values


class Monitor:
    def __init__(self, run, cfg, ids):
        self.run, self.cfg, self.ids = run, cfg, ids
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        with (self.run / "host_metrics.jsonl").open("w") as file:
            while not self.stop_event.is_set():
                row = {
                    "time_ns": time.time_ns(),
                    "monotonic_ns": time.monotonic_ns(),
                    "network_raw_counters": network_snapshot(),
                }
                try:
                    row["gpus"] = gpu_snapshot(self.ids)
                except (OSError, subprocess.SubprocessError) as exc:
                    row["gpu_error"] = str(exc)
                file.write(json.dumps(row) + "\n")
                file.flush()
                self.stop_event.wait(self.cfg["MONITOR_INTERVAL"])

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=12)


async def wait_http(client, url, supervisor, deadline):
    last_report = 0
    while time.monotonic() < deadline:
        supervisor.check()
        try:
            response = await client.get(url, timeout=2)
            response.raise_for_status()
            return response
        except Exception as exc:
            if time.monotonic() - last_report > 20:
                print(f"Waiting for {url}: {type(exc).__name__}", flush=True)
                last_report = time.monotonic()
            await asyncio.sleep(1)
    raise TimeoutError(f"Startup timeout: {url}")


def endpoint(engine):
    return f"http://127.0.0.1:{engine['port']}"


async def stream_completion(client, engine, body, headers):
    started = time.perf_counter()
    first_text = None
    texts, usage = [], None
    async with client.stream(
        "POST", endpoint(engine) + "/v1/completions", json=body, headers=headers
    ) as response:
        if response.status_code != 200:
            error = (await response.aread()).decode(errors="replace")
            raise RuntimeError(
                f"{engine['name']} HTTP {response.status_code}: {error[:2000]}"
            )
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                text = choice.get("text", "")
                if text and first_text is None:
                    first_text = time.perf_counter()
                texts.append(text)
    if not usage:
        raise RuntimeError(
            "Completion stream ended without usage; cannot validate lengths"
        )
    return {
        "usage": usage,
        "text": "".join(texts),
        "ttft_text_seconds": None if first_text is None else first_text - started,
    }


async def pd_completion(client, prefill, decode, body, request_id):
    headers = {"X-Request-Id": request_id, "X-data-parallel-rank": "0"}
    transfer_id = "xfer-" + request_id
    p_body = {
        **body,
        "stream": False,
        "max_tokens": 1,
        "min_tokens": 1,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": transfer_id,
        },
    }
    p_body.pop("stream_options", None)
    d_body = {
        **body,
        "kv_transfer_params": {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "transfer_id": transfer_id,
            "remote_engine_id": prefill["engine_id"],
            "remote_bootstrap_addr": f"http://127.0.0.1:{prefill['bootstrap_port']}",
        },
    }

    async def send_prefill():
        response = await client.post(
            endpoint(prefill) + "/v1/completions", json=p_body, headers=headers
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Prefill HTTP {response.status_code}: {response.text[:2000]}"
            )
        return response.json()

    # Start both sides concurrently, as in the upstream Mooncake proxy. Await
    # and propagate failures from BOTH tasks instead of dropping prefill errors.
    tasks = [
        asyncio.create_task(send_prefill()),
        asyncio.create_task(stream_completion(client, decode, d_body, headers)),
    ]
    try:
        _, result = await asyncio.gather(*tasks)
        return result
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def replay(client, cfg, engines, rows, prompts, run, supervisor):
    prefills = [e for e in engines if e["role"] == "prefill"]
    decodes = [e for e in engines if e["role"] == "decode"]
    offsets = scheduled_offsets(
        rows,
        mode=cfg["ARRIVAL_MODE"],
        time_scale=cfg["TIME_SCALE"],
        timestamp_multiplier=cfg["TIMESTAMP_MULTIPLIER"],
        request_rate=cfg["REQUEST_RATE"],
    )
    semaphore = asyncio.Semaphore(cfg["MAX_CONCURRENCY"])
    started = time.perf_counter()
    write_json(
        run / "replay_clock.json",
        {
            "time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "perf_counter": started,
        },
    )
    results = []
    with (run / "requests.jsonl").open("w") as output:

        async def send(index, row, prompt):
            result = {
                "index": index,
                "source_line": row["source_line"],
                "scheduled_seconds": offsets[index],
                "status": "error",
            }
            try:
                await asyncio.sleep(
                    max(0, started + offsets[index] - time.perf_counter())
                )
                async with semaphore:
                    supervisor.check()
                    actual = time.perf_counter()
                    result["dispatch_seconds"] = actual - started
                    result["dispatch_lag_seconds"] = actual - started - offsets[index]
                    body = {
                        "model": cfg["SERVED_MODEL"],
                        "prompt": prompt,
                        "max_tokens": row["effective_output_length"],
                        "min_tokens": row["effective_output_length"],
                        "temperature": 0,
                        "ignore_eos": True,
                        "add_special_tokens": False,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    request_id = f"{run.name}-{index}"
                    if cfg["MODE"] == "pd":
                        prefill, decode = (
                            prefills[index % len(prefills)],
                            decodes[index % len(decodes)],
                        )
                        result.update(prefill=prefill["name"], decode=decode["name"])
                        pending = pd_completion(
                            client, prefill, decode, body, request_id
                        )
                    else:
                        result["engine"] = engines[0]["name"]
                        pending = stream_completion(
                            client, engines[0], body, {"X-Request-Id": request_id}
                        )
                    response = await asyncio.wait_for(pending, cfg["REQUEST_TIMEOUT"])
                    result.update(response)
                    result["latency_seconds"] = time.perf_counter() - actual
                    if response["usage"]["prompt_tokens"] != row["input_length"]:
                        raise RuntimeError(
                            "Server prompt token count differs from trace"
                        )
                    if (
                        response["usage"]["completion_tokens"]
                        != row["effective_output_length"]
                    ):
                        raise RuntimeError(
                            "Server output token count differs from trace"
                        )
                    result["status"] = "ok"
            except asyncio.CancelledError:
                result["status"] = "cancelled"
                raise
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                results.append(result)
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(
                    f"Request {index + 1}/{len(rows)}: {result['status']}"
                    + (f" ({result['error']})" if "error" in result else ""),
                    flush=True,
                )

        tasks = [
            asyncio.create_task(send(i, row, prompt))
            for i, (row, prompt) in enumerate(zip(rows, prompts))
        ]

        async def watch_services():
            offsets = {}
            while True:
                supervisor.check()
                for engine in engines:
                    path = run / f"{engine['name']}.log"
                    if not path.is_file():
                        continue
                    with path.open(errors="replace") as file:
                        file.seek(offsets.get(path, 0))
                        while line := file.readline():
                            if TRANSPORT_ERRORS.search(line):
                                raise RuntimeError(
                                    f"Transport error in {path.name}: "
                                    f"{line.strip()[:1000]}"
                                )
                        offsets[path] = file.tell()
                await asyncio.sleep(0.5)

        timed_out, fatal_error = False, None
        batch = asyncio.gather(*tasks)
        watcher = asyncio.create_task(watch_services())
        try:
            done, _ = await asyncio.wait(
                (batch, watcher),
                timeout=cfg["BENCHMARK_TIMEOUT"],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                timed_out = True
            elif watcher in done:
                fatal_error = str(watcher.exception())
            else:
                await batch
        finally:
            watcher.cancel()
            batch.cancel()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(batch, watcher, *tasks, return_exceptions=True)
    ok = [r for r in results if r["status"] == "ok"]
    elapsed = time.perf_counter() - started
    summary = {
        "requests": len(rows),
        "successful": len(ok),
        "failed": len(rows) - len(ok),
        "elapsed_seconds": elapsed,
        "benchmark_timed_out": timed_out,
        "fatal_error": fatal_error,
        "successful_requests_per_second": len(ok) / elapsed,
        "output_tokens_per_second": sum(r["usage"]["completion_tokens"] for r in ok)
        / elapsed,
        "scope": "single host; Store operations are not proof of cross-node traffic",
    }
    for key in ("latency_seconds", "ttft_text_seconds", "dispatch_lag_seconds"):
        values = [r[key] for r in ok if r.get(key) is not None]
        summary[key] = {f"p{p}": percentile(values, p / 100) for p in (50, 95, 99)}
    write_json(run / "summary.json", summary)
    return summary


def store_counters(metrics):
    counters = {}
    for line in metrics.splitlines():
        if not line.startswith("vllm:mooncake_store_operation_"):
            continue
        if not re.match(
            r"vllm:mooncake_store_operation_(?:bytes_total|keys_total|failed_keys_total|total)\{",
            line,
        ):
            continue
        labels, value = line.rsplit(" ", 1)
        counters[labels] = float(value)
    return counters


async def snapshot_metrics(client, engines, run, phase):
    counters = {}
    for engine in engines:
        response = await client.get(endpoint(engine) + "/metrics", timeout=10)
        response.raise_for_status()
        (run / f"metrics.{phase}.{engine['name']}.prom").write_text(response.text)
        counters[engine["name"]] = store_counters(response.text)
    return counters


async def snapshot_master_segments(client, cfg, run, phase):
    import httpx

    url = f"http://127.0.0.1:{cfg['MASTER_METRICS_PORT']}/get_segments_detail"
    try:
        response = await client.get(url, timeout=5)
        response.raise_for_status()
        details = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        details = {"error": str(exc)}
    write_json(run / f"master_segments.{phase}.json", details)


def audit_transport_errors(run, engines):
    report = {}
    for engine in engines:
        path = run / f"{engine['name']}.log"
        count, examples = 0, []
        if path.is_file():
            with path.open(errors="replace") as file:
                for line_number, line in enumerate(file, 1):
                    if TRANSPORT_ERRORS.search(line):
                        count += 1
                        if len(examples) < 10:
                            examples.append(
                                {"line": line_number, "text": line.rstrip()}
                            )
        report[engine["name"]] = {"error_lines": count, "examples": examples}
    write_json(run / "transport_errors.json", report)
    return sum(entry["error_lines"] for entry in report.values())


async def experiment(cfg):
    # The supervisor/tokenizer must not initialize an unselected GPU. Every
    # engine subprocess receives its own physical GPU index below.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import httpx
    from transformers import AutoTokenizer

    run = Path(cfg["RUN_DIR"])
    engines, _ = engine_plan(cfg)
    rows = [
        json.loads(line)
        for line in (run / "selected_trace.jsonl").read_text().splitlines()
    ]
    check_tcp_ports(cfg, engines, run / "ports.json")
    check_master_options(run)
    gpu_state = gpu_snapshot([e["gpu"] for e in engines])
    write_json(run / "gpus.before.json", gpu_state)
    for gpu in gpu_state:
        if int(gpu["used_mib"]) >= cfg["GPU_BUSY_MIB"]:
            raise RuntimeError(f"GPU {gpu['index']} is busy ({gpu['used_mib']} MiB)")
    uses_rdma = cfg["STORE_PROTOCOL"] == "rdma" or (
        cfg["MODE"] == "pd" and cfg["PD_PROTOCOL"] == "rdma"
    )
    if uses_rdma and not list(Path("/dev/infiniband").glob("uverbs*")):
        raise RuntimeError("No RDMA uverbs devices in container")
    tokenizer = AutoTokenizer.from_pretrained(cfg["MODEL"], local_files_only=True)
    builder = TokenBuilder(
        tokenizer.get_vocab().values(),
        tokenizer.all_special_ids,
        seed=cfg["SEED"],
        block_tokens=cfg["HASH_BLOCK_TOKENS"],
    )
    prompts = [builder.prompt(row) for row in rows]
    write_json(
        run / "prompt_digests.json",
        [
            hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            for ids in prompts
        ],
    )
    versions = {}
    for name in ("vllm", "torch", "mooncake-transfer-engine", "httpx", "transformers"):
        versions[name] = importlib.metadata.version(name)
    versions["interpreter"] = sys.executable
    versions["python_hash_seed"] = STORE_HASH_SEED
    runtime = Path(importlib.util.find_spec("vllm").origin).parent
    versions["runtime_vllm_path"] = str(runtime)
    versions["multi_connector_sha256"] = hashlib.sha256(
        (
            runtime / "distributed/kv_transfer/kv_connector/v1/multi_connector.py"
        ).read_bytes()
    ).hexdigest()
    versions["wheel_source"] = importlib.metadata.distribution("vllm").read_text(
        "direct_url.json"
    )
    baseline = Path(cfg["CONTAINER_REPO"]) / "vllm"
    differences = []
    for source in baseline.rglob("*.py"):
        relative = source.relative_to(baseline)
        target = runtime / relative
        if not target.is_file() or source.read_bytes() != target.read_bytes():
            differences.append(str(relative))
    write_json(run / "runtime_python_diffs.json", differences)
    if not baseline.is_dir() or differences:
        raise RuntimeError(
            "Mounted source differs from the installed vLLM Python package; "
            "deploy those changes to the runtime before benchmarking"
        )
    versions["scripts_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.iterdir()
        if p.suffix in (".py", ".sh")
    }
    write_json(run / "versions.json", versions)
    store_paths = write_store_configs(cfg, engines, run)
    record_pool_segments = len(set(store_paths.values())) > 1
    # Keep IPC paths short (Unix socket path limits) and unique per run. The
    # Store child also has a separate lookup_rpc_port for each instance above.
    rpc_dir = tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp")
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": STORE_HASH_SEED,
        "VLLM_HOST_IP": cfg["HOST_IP"],
        "MOONCAKE_REQUESTER_LOCAL_HOSTNAME": cfg["HOST_IP"],
        "MOONCAKE_CONFIG_PATH": str(run / "mooncake.json"),
        "VLLM_RPC_BASE_PATH": rpc_dir.name,
    }
    if cfg["MC_TE_FILTERS"]:
        env["MC_TE_FILTERS"] = cfg["MC_TE_FILTERS"]
        print(f"Mooncake NIC allow-list: {cfg['MC_TE_FILTERS']}", flush=True)
    else:
        env.pop("MC_TE_FILTERS", None)
    supervisor = Supervisor(run)
    monitor = Monitor(run, cfg, [e["gpu"] for e in engines])
    limits = httpx.Limits(max_connections=max(16, cfg["MAX_CONCURRENCY"] * 3))
    try:
        write_json(run / "master_command.json", master_command(cfg))
        supervisor.start("master", master_command(cfg), env)
        async with httpx.AsyncClient(
            timeout=cfg["REQUEST_TIMEOUT"], trust_env=False, limits=limits
        ) as client:
            deadline = time.monotonic() + cfg["STARTUP_TIMEOUT"]
            while True:
                supervisor.check()
                try:
                    with socket.create_connection(
                        ("127.0.0.1", cfg["MASTER_PORT"]), timeout=1
                    ):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Master startup timeout") from None
                    await asyncio.sleep(0.5)
            for engine in engines:
                engine_env = {
                    **env,
                    "CUDA_VISIBLE_DEVICES": engine["gpu"],
                    "MOONCAKE_CONFIG_PATH": str(store_paths[engine["name"]]),
                    "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(engine["bootstrap_port"]),
                }
                if device := engine.get("rdma_device"):
                    engine_env["MC_TE_FILTERS"] = device
                    print(
                        f"Mooncake NIC allow-list for {engine['name']}: {device}",
                        flush=True,
                    )
                supervisor.start(
                    engine["name"], engine_command(cfg, engine), engine_env
                )
            await asyncio.gather(
                *[
                    wait_http(
                        client, endpoint(engine) + "/health", supervisor, deadline
                    )
                    for engine in engines
                ]
            )
            for engine in engines:
                if engine["role"] == "prefill":
                    info = (
                        await wait_http(
                            client,
                            f"http://127.0.0.1:{engine['bootstrap_port']}/query",
                            supervisor,
                            deadline,
                        )
                    ).json()
                    if len(info) != 1 or "0" not in info:
                        raise RuntimeError(
                            "This runner expects one TP=1, DP=1 engine per GPU"
                        )
                    engine["engine_id"] = info["0"]["engine_id"]
            write_json(run / "engines.json", engines)
            if record_pool_segments:
                await snapshot_master_segments(client, cfg, run, "before")
            before = await snapshot_metrics(client, engines, run, "before")
            monitor.start()
            summary = await replay(client, cfg, engines, rows, prompts, run, supervisor)
            if summary["fatal_error"]:
                summary["status"] = "FAIL"
                summary["transport_error_lines"] = audit_transport_errors(run, engines)
                write_json(run / "summary.json", summary)
                raise RuntimeError(summary["fatal_error"])
            # Allow the engine's periodic statistics publisher to expose saves.
            await asyncio.sleep(12)
            supervisor.check()
            after = await snapshot_metrics(client, engines, run, "after")
            if record_pool_segments:
                await snapshot_master_segments(client, cfg, run, "after")
            deltas = {
                name: {
                    key: value - before[name].get(key, 0)
                    for key, value in counters.items()
                }
                for name, counters in after.items()
            }
            write_json(run / "store_counters.json", deltas)
            summary["transport_error_lines"] = audit_transport_errors(run, engines)
            summary["store_successful_put_bytes"] = sum(
                value
                for counters in deltas.values()
                for key, value in counters.items()
                if key.startswith("vllm:mooncake_store_operation_bytes_total{")
                and 'operation="save_put"' in key
                and 'status="ok"' in key
            )
            summary["store_failed_keys"] = sum(
                value
                for counters in deltas.values()
                for key, value in counters.items()
                if key.startswith("vllm:mooncake_store_operation_failed_keys_total{")
            )
            summary["status"] = (
                "PASS"
                if (
                    summary["failed"] == 0
                    and summary["store_successful_put_bytes"] > 0
                    and summary["store_failed_keys"] == 0
                    and summary["transport_error_lines"] == 0
                )
                else "FAIL"
            )
            write_json(run / "summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)
            if summary["status"] != "PASS":
                raise RuntimeError(
                    "Inference or Store validation failed; inspect logs and summary"
                )
    except BaseException:
        audit_transport_errors(run, engines)
        supervisor.tail_logs()
        raise
    finally:
        try:
            if monitor.thread.ident is not None:
                monitor.stop()
            supervisor.stop()
        finally:
            rpc_dir.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "plan", "sync-runtime"))
    args = parser.parse_args()
    cfg = settings()
    if args.action == "prepare":
        prepare(cfg)
    elif args.action == "sync-runtime":
        sync_runtime(cfg)
    elif args.action == "plan":
        engines, _ = engine_plan(cfg)
        print(
            json.dumps(
                [{**e, "command": engine_command(cfg, e)} for e in engines], indent=2
            )
        )
    else:
        run = Path(cfg["RUN_DIR"])
        if not (run / "selected_trace.jsonl").is_file():
            raise ValueError("Prepared trace missing; run run.sh first")
        (run / "runner.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            asyncio.run(experiment(cfg))
        except BaseException as exc:
            write_json(
                run / "failure.json", {"type": type(exc).__name__, "error": str(exc)}
            )
            raise
        finally:
            (run / "runner.pid").unlink(missing_ok=True)
            print(f"Run ended; logs retained at {run}", flush=True)


if __name__ == "__main__":
    main()
