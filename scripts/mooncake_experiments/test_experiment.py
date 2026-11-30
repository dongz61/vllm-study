# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for trace fidelity, routing, cancellation and failure handling."""

import ast
import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from runner import (
    audit_transport_errors,
    check_master_options,
    check_tcp_ports,
    connector_config,
    engine_command,
    engine_plan,
    master_command,
    pd_completion,
    replay,
    settings,
    store_counters,
    stream_completion,
    sync_runtime,
    tcp_listeners,
    write_store_configs,
)
from trace_utils import TokenBuilder, scheduled_offsets, select_rows, validate_row


def row(length=1024, timestamp=1000, hashes=None, output=12):
    return {
        "timestamp": timestamp,
        "input_length": length,
        "output_length": output,
        "hash_ids": hashes if hashes is not None else [11, 12],
    }


class TraceTests(unittest.TestCase):
    def test_shared_prefix_and_partial_last_block(self):
        builder = TokenBuilder(range(100), special_ids=(0, 1))
        short = builder.prompt(row(length=513))
        long = builder.prompt(row())
        different = builder.prompt(row(hashes=[11, 99]))
        self.assertEqual(short, long[:513])
        self.assertEqual(long[:512], different[:512])
        self.assertNotEqual(long[512:], different[512:])
        self.assertFalse(set(long) & {0, 1})

    def test_reproducible_across_python_hash_seeds(self):
        code = (
            "from trace_utils import TokenBuilder; import json; "
            "print(json.dumps(TokenBuilder(range(100)).prompt("
            "{'input_length':8,'hash_ids':[123]})))"
        )
        results = [
            subprocess.check_output(
                [sys.executable, "-c", code],
                cwd=Path(__file__).parent,
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
            )
            for seed in ("1", "99")
        ]
        self.assertEqual(results[0], results[1])

    def test_lru_eviction_does_not_change_tokens(self):
        builder = TokenBuilder(range(100), cache_blocks=1)
        first = builder.block(1)
        builder.block(2)
        self.assertEqual(first, builder.block(1))

    def test_jsonl_bom_offset_skip_and_exact_lengths(self):
        data = [
            row(timestamp=1000),
            row(length=4096, hashes=list(range(8)), timestamp=2000),
            row(length=513, timestamp=3000),
        ]
        stream = io.StringIO("\ufeff" + "\n\n".join(json.dumps(r) for r in data))
        selected, stats = select_rows(stream, count=2, offset=1, max_model_len=2048)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["input_length"], 513)
        self.assertEqual(stats["overlong_skipped"], 1)
        self.assertEqual(stats["offset_skipped"], 1)

    def test_reject_inconsistent_hash_count(self):
        with self.assertRaisesRegex(ValueError, "requires 2 hash_ids"):
            validate_row(row(hashes=[1]))

    def test_output_override_affects_context_limit(self):
        selected, _ = select_rows(
            io.StringIO(json.dumps(row())), count=1, max_model_len=1030, output_tokens=4
        )
        self.assertEqual(selected[0]["output_length"], 12)
        self.assertEqual(selected[0]["effective_output_length"], 4)

    def test_context_error_and_no_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "exceeds MAX_MODEL_LEN"):
            select_rows(
                io.StringIO(json.dumps(row())),
                count=1,
                max_model_len=1024,
                overlong="error",
            )

    def test_reject_decreasing_or_nonfinite_timestamps(self):
        for data in (
            [row(timestamp=2), row(timestamp=1)],
            [row(timestamp=float("nan"))],
        ):
            with self.assertRaises(ValueError):
                select_rows(
                    io.StringIO("\n".join(json.dumps(r) for r in data)), count=3
                )

    def test_arrival_offsets_are_relative_ms_and_configurable(self):
        rows = [row(timestamp=5000), row(timestamp=7000)]
        self.assertEqual(scheduled_offsets(rows), [0, 2])
        self.assertEqual(scheduled_offsets(rows, time_scale=0.1), [0, 0.2])
        self.assertEqual(
            scheduled_offsets(rows, mode="rate", request_rate=4), [0, 0.25]
        )


class PlanTests(unittest.TestCase):
    def test_defaults_use_only_currently_available_gpus(self):
        single, _ = engine_plan(settings({}))
        self.assertEqual([engine["gpu"] for engine in single], ["3"])
        pd, _ = engine_plan(settings({"MODE": "pd"}))
        self.assertEqual([engine["gpu"] for engine in pd], ["3", "4"])

    def test_vllm_defaults_pass_only_model_routing_and_connector_args(self):
        cfg = settings({"MODE": "pd", "USE_VLLM_DEFAULTS": "1"})
        engines, _ = engine_plan(cfg)
        for engine in engines:
            command = engine_command(cfg, engine)
            self.assertEqual(
                command[:-2],
                [
                    "/usr/local/bin/vllm",
                    "serve",
                    cfg["MODEL"],
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(engine["port"]),
                    "--served-model-name",
                    cfg["SERVED_MODEL"],
                ],
            )
            self.assertEqual(command[-2], "--kv-transfer-config")
            self.assertEqual(json.loads(command[-1]), connector_config(cfg, engine))
        legacy_command = engine_command(settings({"MODE": "pd"}), engines[0])
        self.assertIn("--enforce-eager", legacy_command)
        self.assertIn("--kv-cache-memory-bytes", legacy_command)

    def test_2p1d_routes_have_unique_ports_and_child_roles(self):
        cfg = settings({"MODE": "pd", "PREFILL_GPUS": "1,2", "DECODE_GPUS": "3"})
        engines, ports = engine_plan(cfg)
        self.assertEqual([e["role"] for e in engines], ["prefill", "prefill", "decode"])
        self.assertEqual(len(ports), len(set(ports)))
        for engine in engines:
            connector = connector_config(cfg, engine)
            children = connector["kv_connector_extra_config"]["connectors"]
            self.assertEqual(children[0]["kv_connector"], "MooncakeConnector")
            self.assertEqual(children[1]["kv_connector"], "MooncakeStoreConnector")
            self.assertNotEqual(children[0]["kv_port"], children[1]["kv_port"])
            self.assertEqual(
                children[1]["kv_connector_extra_config"]["lookup_rpc_port"],
                engine["kv_port"] + 1,
            )
            self.assertEqual(
                children[1]["kv_role"],
                "kv_both" if engine["role"] == "prefill" else "kv_consumer",
            )

    def test_decode_pool_size_changes_only_decode_store_config(self):
        for override, mode, size in (
            ("", "embedded", "18GB"),
            ("0", "standalone-store", 0),
            ("0GB", "standalone-store", 0),
            ("0.0 mb", "standalone-store", 0),
            ("12GB", "embedded", "12GB"),
        ):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                cfg = settings(
                    {
                        "MODE": "pd",
                        "PREFILL_GPUS": "0,4",
                        "DECODE_GPUS": "5",
                        "STORE_SEGMENT_SIZE": "18GB",
                        "DECODE_STORE_SEGMENT_SIZE": override,
                    }
                )
                engines, _ = engine_plan(cfg)
                paths = write_store_configs(cfg, engines, Path(tmp))
                self.assertEqual(paths["prefill0"], paths["prefill1"])
                self.assertEqual(paths["prefill0"] == paths["decode0"], not override)
                prefill = json.loads(paths["prefill0"].read_text())
                self.assertEqual(prefill["mode"], "embedded")
                self.assertEqual(prefill["global_segment_size"], "18GB")
                decode = json.loads(paths["decode0"].read_text())
                self.assertEqual(
                    decode, {**prefill, "mode": mode, "global_segment_size": size}
                )

    def test_decode_uses_its_own_rdma_device_with_either_pool_membership(self):
        for decode_size, expected_size in (("", "12GB"), ("0", 0)):
            with (
                self.subTest(decode_size=decode_size),
                tempfile.TemporaryDirectory() as tmp,
            ):
                cfg = settings(
                    {
                        "MODE": "pd",
                        "PREFILL_GPUS": "0,4",
                        "DECODE_GPUS": "5",
                        "STORE_SEGMENT_SIZE": "12GB",
                        "DECODE_STORE_SEGMENT_SIZE": decode_size,
                        "STORE_DEVICE": "mlx5_2",
                        "MC_TE_FILTERS": "mlx5_2",
                        "DECODE_RDMA_DEVICE": " mlx5_3 ",
                    }
                )
                engines, _ = engine_plan(cfg)
                paths = write_store_configs(cfg, engines, Path(tmp))
                self.assertEqual(cfg["MC_TE_FILTERS"], "mlx5_2")
                self.assertEqual(
                    [engine.get("rdma_device") for engine in engines],
                    [None, None, "mlx5_3"],
                )
                prefill = json.loads(paths["prefill0"].read_text())
                self.assertEqual(prefill["device_name"], "mlx5_2")
                decode = json.loads(paths["decode0"].read_text())
                self.assertEqual(decode["device_name"], "mlx5_3")
                self.assertEqual(decode["global_segment_size"], expected_size)
        with self.assertRaisesRegex(ValueError, "must name one NIC"):
            settings({"DECODE_RDMA_DEVICE": "mlx5_2,mlx5_3"})

    def test_reject_gpu_overlap_including_leading_zero(self):
        with self.assertRaisesRegex(ValueError, "different GPU"):
            engine_plan(
                settings({"MODE": "pd", "PREFILL_GPUS": "01", "DECODE_GPUS": "1"})
            )

    def test_reject_port_overlap(self):
        with self.assertRaisesRegex(ValueError, "Port ranges overlap"):
            engine_plan(settings({"MASTER_PORT": "18080"}))

    def test_only_actual_tcp_listeners_are_probed(self):
        cfg = settings({"MODE": "pd"})
        engines, ports = engine_plan(cfg)
        self.assertEqual(set(ports), {50061, 19003, 18080, 18081, 19080})
        self.assertNotIn(21000, ports)
        self.assertNotIn(21001, ports)
        self.assertNotIn(19081, ports)
        self.assertIn("bootstrap", tcp_listeners(cfg, engines)[19080])

    def test_busy_port_report_identifies_the_purpose(self):
        with socket.socket() as listener, tempfile.TemporaryDirectory() as directory:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            cfg = settings({"MASTER_PORT": str(port)})
            engines, _ = engine_plan(cfg)
            report_path = Path(directory) / "ports.json"
            with self.assertRaisesRegex(RuntimeError, f"{port}: Mooncake Master"):
                check_tcp_ports(cfg, engines, report_path)
            entries = json.loads(report_path.read_text())
            entry = next(e for e in entries if e["port"] == port)
            self.assertEqual(entry["status"], "unavailable")
            self.assertIn("MASTER_PORT", entry["purpose"])

    def test_master_admin_port_is_checked_and_passed_to_the_binary(self):
        cfg = settings({"MASTER_PORT": "50161", "MASTER_METRICS_PORT": "19013"})
        engines, ports = engine_plan(cfg)
        self.assertIn(19013, ports)
        self.assertIn("MASTER_METRICS_PORT", tcp_listeners(cfg, engines)[19013])
        self.assertEqual(
            master_command(cfg),
            [
                "mooncake_master",
                "--port=50161",
                "--metrics_port=19013",
            ],
        )
        with self.assertRaisesRegex(ValueError, "Port ranges overlap"):
            engine_plan(settings({"MASTER_METRICS_PORT": "50061"}))

    def test_master_full_help_accepts_gflags_exit_one(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            help_output = (
                "Flags:\n -port (RPC port) type: int32\n -metrics_port (Admin)\n"
            )
            with patch(
                "runner.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [],
                    1,
                    stdout=help_output,
                ),
            ) as probe:
                report = check_master_options(run)
            self.assertEqual(probe.call_args.args[0], ["mooncake_master", "--helpfull"])
            self.assertEqual(report["missing_flags_in_help"], [])
            self.assertEqual((run / "master.help.txt").read_text(), help_output)

    def test_incomplete_help_cannot_block_actual_master_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch(
                "runner.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [],
                    1,
                    stdout="No modules matched: use --helpfull for all flags\n",
                ),
            ):
                report = check_master_options(run)
            self.assertTrue(report["diagnostic_only"])
            self.assertEqual(report["missing_flags_in_help"], ["port", "metrics_port"])
            self.assertTrue((run / "master.help.check.json").is_file())

    def test_master_help_timeout_is_logged_without_blocking_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with patch(
                "runner.subprocess.run",
                side_effect=subprocess.TimeoutExpired(
                    ["mooncake_master", "--helpfull"],
                    15,
                    output=b"partial output",
                ),
            ):
                report = check_master_options(run)
            self.assertIsNone(report["exit_code"])
            self.assertIn("timed out", report["error"])
            self.assertEqual((run / "master.help.txt").read_text(), "partial output")

    def test_reject_invalid_numeric_configuration(self):
        for env in (
            {"TIME_SCALE": "nan"},
            {"REQUEST_RATE": "0"},
            {"NUM_REQUESTS": "0"},
            {"GPU_MEMORY_UTILIZATION": "1.5"},
        ):
            with self.assertRaises(ValueError):
                settings(env)

    def test_nic_allow_list_is_recorded_and_must_include_store_device(self):
        cfg = settings({"MC_TE_FILTERS": "mlx5_2, mlx5_3", "STORE_DEVICE": "mlx5_2"})
        self.assertEqual(cfg["MC_TE_FILTERS"], "mlx5_2,mlx5_3")
        with self.assertRaisesRegex(ValueError, "STORE_DEVICE must be included"):
            settings({"MC_TE_FILTERS": "mlx5_2", "STORE_DEVICE": "mlx5_0"})

    def test_store_counter_parser_excludes_histograms(self):
        metric = (
            "vllm:mooncake_store_operation_bytes_total{"
            'operation="save_put",status="ok"}'
        )
        counters = store_counters(
            f"{metric} 1024\n# comment\n"
            "vllm:mooncake_store_operation_time_seconds_sum{} 1\n"
        )
        self.assertEqual(counters, {metric: 1024})

    def test_prepare_cli_persists_the_exact_selected_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "prepared"
            process = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("runner.py")), "prepare"],
                input=json.dumps(row()),
                text=True,
                capture_output=True,
                env={**os.environ, "RUN_DIR": str(run), "NUM_REQUESTS": "1"},
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            selected = json.loads((run / "selected_trace.jsonl").read_text())
            self.assertEqual(selected["hash_ids"], [11, 12])
            self.assertEqual(selected["input_length"], 1024)
            self.assertEqual(selected["effective_output_length"], 12)
            self.assertTrue((run / "plan.json").is_file())


class RuntimeFixTests(unittest.TestCase):
    def test_transport_errors_are_not_hidden_by_successful_http_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "prefill0.log").write_text(
                "200 OK\nlocal protectionerror\ntransport retry counter exceeded\n"
            )
            engines = [{"name": "prefill0"}, {"name": "decode0"}]
            self.assertEqual(audit_transport_errors(run, engines), 2)
            report = json.loads((run / "transport_errors.json").read_text())
            self.assertEqual(report["prefill0"]["examples"][0]["line"], 2)
            self.assertEqual(report["decode0"]["error_lines"], 0)

    def test_actual_multi_connector_observer_preserves_store_metrics(self):
        # Execute the real observer method without importing CUDA-dependent
        # vLLM modules on a CPU/Windows development machine.
        source = Path(__file__).parents[2] / (
            "vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py"
        )
        tree = ast.parse(source.read_text())
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "MultiKVConnectorPromMetrics"
        )
        observe = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "observe"
        )
        namespace = {"Any": Any, "logger": MagicMock()}
        exec(
            compile(ast.Module(body=[observe], type_ignores=[]), str(source), "exec"),
            namespace,
        )
        store = MagicMock()
        metrics = SimpleNamespace(_prom_metrics={"MooncakeStoreConnector": store})
        payload = {
            "MooncakeConnector": {"data": {"bytes_transferred": [1024]}},
            "MooncakeStoreConnector": {"data": {"save_put": [{"num_bytes": 2048}]}},
        }
        namespace["observe"](metrics, payload, engine_idx=2)
        store.observe.assert_called_once_with(
            payload["MooncakeStoreConnector"]["data"], 2
        )
        self.assertIn("MooncakeConnector", payload)
        namespace["observe"](
            SimpleNamespace(_prom_metrics={}),
            {"MooncakeConnector": payload["MooncakeConnector"]},
        )

    def test_runtime_sync_is_backed_up_atomic_and_restricted_to_one_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = Path(
                "distributed/kv_transfer/kv_connector/v1/multi_connector.py"
            )
            runtime, source = root / "runtime/vllm", root / "source/vllm"
            for base in (runtime, source):
                (base / relative).parent.mkdir(parents=True)
            (runtime / relative).write_text("old Python\n")
            (source / relative).write_text("fixed Python\n")
            (runtime / "native.so").write_bytes(b"unchanged native library")
            cfg = settings(
                {
                    "CONTAINER_REPO": str(root / "source"),
                    "RUN_DIR": str(root / "results/run"),
                }
            )
            with (
                patch("runner.active_vllm_processes", return_value=[]),
                patch(
                    "runner.gpu_snapshot",
                    return_value=[{"index": "1", "used_mib": "0"}],
                ),
                patch(
                    "runner.importlib.util.find_spec",
                    return_value=SimpleNamespace(
                        origin=str(runtime / "__init__.py"),
                    ),
                ),
            ):
                sync_runtime(cfg)
            self.assertEqual((runtime / relative).read_text(), "fixed Python\n")
            self.assertEqual(
                (runtime / "native.so").read_bytes(), b"unchanged native library"
            )
            backup = root / "results/run-runtime-backup/multi_connector.py"
            self.assertEqual(backup.read_text(), "old Python\n")
            with (
                patch("runner.active_vllm_processes", return_value=[1234]),
                self.assertRaisesRegex(RuntimeError, "vLLM is running"),
            ):
                sync_runtime(cfg)


class Response:
    def __init__(self, status=200, delay=0, usage=True):
        self.status_code, self.delay, self.include_usage = status, delay, usage
        self.text = "prefill failed"
        self.cancelled = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aread(self):
        return b"backend failed"

    def json(self):
        return {}

    async def aiter_lines(self):
        try:
            await asyncio.sleep(self.delay)
            yield 'data: {"choices":[{"text":"ok"}]}'
            if self.include_usage:
                yield (
                    'data: {"choices":[],"usage":'
                    '{"prompt_tokens":2,"completion_tokens":1}}'
                )
            yield "data: [DONE]"
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class Client:
    def __init__(self, response, prefill_status=200):
        self.response, self.prefill_status = response, prefill_status
        self.calls = []

    def stream(self, method, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response

    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        await asyncio.sleep(0.01)
        return Response(status=self.prefill_status)


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_transport_failure_stops_pending_requests_before_timeout(self):
        supervisor = MagicMock()
        cfg = settings({"BENCHMARK_TIMEOUT": "30"})
        rows = [
            {
                "source_line": 1,
                "input_length": 2,
                "effective_output_length": 1,
                "timestamp": 0,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            path = run / "single0.log"
            path.write_text("200 OK\n")

            async def append_error():
                await asyncio.sleep(0.05)
                with path.open("a") as file:
                    file.write("local protection error\n")

            writer = asyncio.create_task(append_error())
            summary = await asyncio.wait_for(
                replay(
                    Client(Response(delay=10)),
                    cfg,
                    [{"name": "single0", "port": 1, "role": "single"}],
                    rows,
                    [[1, 2]],
                    run,
                    supervisor,
                ),
                timeout=5,
            )
            await writer
            self.assertIn("local protection error", summary["fatal_error"])
            self.assertFalse(summary["benchmark_timed_out"])
            self.assertEqual(summary["failed"], 1)
            result = json.loads((run / "requests.jsonl").read_text())
            self.assertEqual(result["status"], "cancelled")

    async def test_child_exit_stops_replay_and_preserves_cause(self):
        supervisor = MagicMock()
        supervisor.check.side_effect = [
            None,
            None,
            RuntimeError("single0 exited with code 1"),
        ]
        cfg = settings({"BENCHMARK_TIMEOUT": "30"})
        rows = [
            {
                "source_line": 1,
                "input_length": 2,
                "effective_output_length": 1,
                "timestamp": 0,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            summary = await asyncio.wait_for(
                replay(
                    Client(Response(delay=10)),
                    cfg,
                    [{"name": "single0", "port": 1, "role": "single"}],
                    rows,
                    [[1, 2]],
                    Path(directory),
                    supervisor,
                ),
                timeout=5,
            )
            self.assertIn("single0 exited with code 1", summary["fatal_error"])

    async def test_stream_usage_and_backend_error(self):
        engine = {"name": "test", "port": 1}
        result = await stream_completion(Client(Response()), engine, {}, {})
        self.assertEqual(result["text"], "ok")
        self.assertEqual(result["usage"]["completion_tokens"], 1)
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            await stream_completion(Client(Response(status=500)), engine, {}, {})
        with self.assertRaisesRegex(RuntimeError, "without usage"):
            await stream_completion(Client(Response(usage=False)), engine, {}, {})

    async def test_pd_transfer_ids_and_error_cancellation(self):
        prefill = {"name": "p", "port": 1, "bootstrap_port": 3, "engine_id": "engine-p"}
        decode = {"name": "d", "port": 2}
        client = Client(Response())
        body = {
            "stream": True,
            "max_tokens": 9,
            "min_tokens": 9,
            "stream_options": {"include_usage": True},
        }
        await pd_completion(client, prefill, decode, body, "request-1")
        p_body, d_body = [call[1]["json"] for call in client.calls]
        self.assertEqual(p_body["max_tokens"], 1)
        self.assertNotIn("stream_options", p_body)
        self.assertEqual(d_body["max_tokens"], 9)
        self.assertEqual(
            p_body["kv_transfer_params"]["transfer_id"],
            d_body["kv_transfer_params"]["transfer_id"],
        )
        slow = Response(delay=10)
        with self.assertRaisesRegex(RuntimeError, "Prefill HTTP 500"):
            await pd_completion(
                Client(slow, prefill_status=500), prefill, decode, body, "bad"
            )
        self.assertTrue(slow.cancelled)

    async def test_backpressure_lag_and_token_count_validation(self):
        class Supervisor:
            def check(self):
                pass

        cfg = settings(
            {"ARRIVAL_MODE": "rate", "REQUEST_RATE": "1000", "MAX_CONCURRENCY": "1"}
        )
        rows = [
            {"source_line": i + 1, "input_length": 2, "effective_output_length": 1}
            for i in range(2)
        ]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            summary = await replay(
                Client(Response(delay=0.04)),
                cfg,
                [{"name": "single0", "port": 1, "role": "single"}],
                rows,
                [[1, 2], [1, 2]],
                run,
                Supervisor(),
            )
            self.assertEqual(summary["successful"], 2)
            results = [
                json.loads(line)
                for line in (run / "requests.jsonl").read_text().splitlines()
            ]
            self.assertGreater(results[1]["dispatch_lag_seconds"], 0.02)
            rows[0]["input_length"] = 3
            summary = await replay(
                Client(Response()),
                cfg,
                [{"name": "single0", "port": 1, "role": "single"}],
                rows[:1],
                [[1, 2, 3]],
                run,
                Supervisor(),
            )
            self.assertEqual(summary["failed"], 1)

    async def test_benchmark_timeout_cancels_requests_and_keeps_summary(self):
        class Supervisor:
            def check(self):
                pass

        cfg = settings({"BENCHMARK_TIMEOUT": "0.03"})
        rows = [
            {
                "source_line": 1,
                "input_length": 2,
                "effective_output_length": 1,
                "timestamp": 0,
            }
        ]
        slow = Response(delay=10)
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            summary = await replay(
                Client(slow),
                cfg,
                [{"name": "single0", "port": 1, "role": "single"}],
                rows,
                [[1, 2]],
                run,
                Supervisor(),
            )
            self.assertTrue(summary["benchmark_timed_out"])
            self.assertEqual(summary["failed"], 1)
            self.assertTrue((run / "summary.json").is_file())
            recorded = json.loads((run / "requests.jsonl").read_text())
            self.assertEqual(recorded["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
