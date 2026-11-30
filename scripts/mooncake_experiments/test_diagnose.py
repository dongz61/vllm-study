# SPDX-License-Identifier: Apache-2.0
"""Checks for concise diagnostics of interrupted and failed experiments."""

import json
import tempfile
import unittest
from pathlib import Path

from diagnose import latest_run, log_excerpt, report


class DiagnoseTests(unittest.TestCase):
    def test_probe_results_are_discoverable_and_show_failure_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "20261129T141208Z-store-probe-123"
            run.mkdir()
            (run / "probe.log").write_text("local protection error\n")
            (run / "failure.json").write_text("{}")
            (run / "probe.progress.json").write_text(
                '{"stage":"GPU_roundtrip_65536_1_buffers_put"}'
            )
            self.assertEqual(latest_run(root), run)
            text = report(run)
            self.assertIn("GPU_roundtrip_65536_1_buffers_put", text)
            self.assertIn("local protection error", text)

    def test_latest_run_ignores_backups_and_unstarted_preparations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempted = root / "20261126T101347Z-pd-1676528"
            attempted.mkdir()
            (attempted / "failure.json").write_text("{}")
            (root / "20261126T101348Z-pd-1676529-runtime-backup").mkdir()
            (root / "20261126T101349Z-single-1676530").mkdir()
            self.assertEqual(latest_run(root), attempted)

    def test_report_keeps_first_fault_even_when_user_interrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "failure.json").write_text(
                json.dumps({"type": "SystemExit", "error": "143"})
            )
            (run / "prefill0.log").write_text(
                "ready\nE1126 10:14:29 worker_pool: local protection error\n"
                "transfer engine returned -1\n"
            )
            (run / "master.log").write_text(
                "Master Admin Metrics: Requests (Success/Total per sec)"
                + "PutFail=0 " * 5000
                + "\nservice stopped\n"
            )
            (run / "requests.jsonl").write_text(
                json.dumps({"index": 0, "status": "error", "error": "Decode failed"})
            )
            text = report(run)
            self.assertIn('"143"', text)
            self.assertIn("local protection error", text)
            self.assertIn("Decode failed", text)
            self.assertIn("service stopped", text)
            self.assertNotIn("PutFail", text)
            self.assertLess(len(text), 2000)

    def test_first_traceback_context_survives_long_shutdown_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decode0.log"
            path.write_text(
                "ready\nERROR output_handler failed\nTraceback\nAssertionError: bad\n"
                + "shutting down\n" * 200
            )
            text = log_excerpt(path, after=3)
            self.assertIn("AssertionError: bad", text)
            self.assertEqual(text.count("shutting down"), 1)

    def test_decode_startup_excerpt_keeps_long_traceback_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decode0.log"
            path.write_text(
                "ERROR EngineCore failed to start.\nTraceback\n"
                + '  File "worker.py", line 151, in load_from_config\n' * 44
                + "ValueError: embedded mode requires global_segment_size > 0\n"
            )
            self.assertIn("ValueError: embedded mode", log_excerpt(path))


if __name__ == "__main__":
    unittest.main()
