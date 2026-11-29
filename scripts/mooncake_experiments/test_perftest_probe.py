# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for native test routing, readiness and process cleanup."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from perftest_probe import (
    case_plan,
    configuration,
    experiment,
    port_is_listening,
    run_case,
)


class NativeProbeTests(unittest.TestCase):
    def test_cases_use_one_visible_gpu_and_matching_peer_options(self):
        cases = case_plan(configuration({"SINGLE_GPU": "3", "PERFTEST_GID_INDEX": "0"}))
        self.assertEqual([case["port"] for case in cases], [18515, 18516, 18517])
        for case in cases:
            self.assertEqual(case["client"][:-1], case["server"])
            self.assertEqual(case["client"][-1], "127.0.0.1")
            self.assertEqual(case["server"][-2:], ["-x", "0"])
        self.assertEqual(cases[0]["cuda_visible_devices"], "")
        self.assertNotIn("--use_cuda=0", cases[0]["server"])
        for case in cases[1:]:
            self.assertEqual(case["cuda_visible_devices"], "0")
            self.assertIn("--use_cuda=0", case["server"])
        self.assertIn("--use_cuda_dmabuf", cases[2]["server"])

    def test_listener_readiness_ignores_non_listening_tcp_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "tcp"
            table.write_text("header\n 0: 00000000:4853 00000000:0000 01\n")
            self.assertFalse(port_is_listening(18515, [table]))
            table.write_text("header\n 0: 00000000:4853 00000000:0000 0A\n")
            self.assertTrue(port_is_listening(18515, [table]))

    def test_timeout_cleans_up_the_owned_server(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = configuration({"RUN_DIR": directory})
            supervisor = MagicMock()
            server = MagicMock()
            server.poll.return_value = None
            supervisor.children = [("server", server, None)]
            with (
                patch("perftest_probe.Supervisor", return_value=supervisor),
                patch("perftest_probe.port_is_listening", return_value=False),
                patch("perftest_probe.time.monotonic", side_effect=[0, 100]),
            ):
                result = run_case(cfg, case_plan(cfg)[0], Path(directory))
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("timeout", result["error"])
            supervisor.stop.assert_called_once()

    def test_success_requires_a_completed_native_result_row(self):
        for output, expected in (
            ("help only\n", "FAIL"),
            ("65536 100 3.1 2.8\n", "PASS"),
        ):
            with (
                self.subTest(output=output),
                tempfile.TemporaryDirectory() as directory,
            ):
                cfg = configuration({"RUN_DIR": directory})
                run = Path(directory)
                supervisor = MagicMock()
                children = []
                supervisor.children = children

                def start(
                    name, command, env, children=children, run=run, output=output
                ):
                    child = MagicMock(returncode=0)
                    child.poll.return_value = 0
                    children.append((name, child, None))
                    (run / f"{name}.log").write_text(output)

                supervisor.start.side_effect = start
                with (
                    patch("perftest_probe.Supervisor", return_value=supervisor),
                    patch("perftest_probe.port_is_listening", return_value=True),
                ):
                    result = run_case(cfg, case_plan(cfg)[0], run)
                self.assertEqual(result["status"], expected)
                self.assertFalse(result["data_verified"])
                supervisor.stop.assert_called_once()

    def test_cpu_baseline_failure_skips_gpu_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = configuration({"RUN_DIR": directory, "PERFTEST_GPU_UUID": "GPU-test"})
            with (
                patch("perftest_probe.gpu_snapshot", return_value=[{"used_mib": "0"}]),
                patch("perftest_probe.socket.socket"),
                patch(
                    "perftest_probe.subprocess.run",
                    return_value=MagicMock(stdout="", stderr=""),
                ),
                patch(
                    "perftest_probe.run_case",
                    return_value={"name": "cpu", "status": "FAIL"},
                ) as run,
                self.assertRaisesRegex(RuntimeError, "Native RDMA cases failed"),
            ):
                experiment(cfg)
            run.assert_called_once()
            summary = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(
                [case["status"] for case in summary["cases"]],
                ["FAIL", "SKIPPED", "SKIPPED"],
            )
