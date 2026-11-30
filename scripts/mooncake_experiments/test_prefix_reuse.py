# SPDX-License-Identifier: Apache-2.0

import io
import json
import tempfile
import unittest
from pathlib import Path

from prefix_reuse import analyze_run, analyze_trace, estimate_reuse
from runner import settings


def row(length, hashes):
    return {
        "input_length": length,
        "output_length": 1,
        "timestamp": 0,
        "hash_ids": hashes,
    }


class PrefixReuseTests(unittest.TestCase):
    def test_counts_complete_prefixes_and_same_prefill_reuse(self):
        rows = [
            row(8, [1, 2]),
            row(5, [1, 3]),
            row(9, [1, 2, 4]),
            row(9, [9, 2, 4]),
            row(8, [1, 2]),
            row(9, [1, 9, 7]),
        ]
        result = estimate_reuse(rows, block_tokens=4, prefill_count=2)
        self.assertEqual(result["shared_prefix_tokens"], 20)
        self.assertEqual(result["same_prefill_prefix_tokens"], 16)
        self.assertEqual(result["requests_with_prefix_hit"], 4)

    def test_scan_offsets_replay_the_same_window_with_blank_and_skipped_rows(self):
        cfg = settings(
            {
                "MODE": "pd",
                "PREFILL_GPUS": "0,4",
                "DECODE_GPUS": "5",
                "HASH_BLOCK_TOKENS": "4",
                "MAX_MODEL_LEN": "8",
                "NUM_REQUESTS": "2",
            }
        )
        lines = [row(5, [1, 0]), row(9, [3, 0, 0]), row(5, [2, 0]), row(5, [2, 0])]
        trace = "\n\n".join(json.dumps(item) for item in lines)
        windows = analyze_trace(io.StringIO(trace), cfg, scan_step=1)
        window = windows["top_windows"][0]
        self.assertEqual(window["trace_offset"], 2)
        self.assertEqual(window["extra_cross_prefill_pp"], 40.0)
        replay = analyze_trace(io.StringIO(trace), {**cfg, "TRACE_OFFSET": 2}, None)
        self.assertEqual(replay["ideal"]["shared_prefix_tokens"], 4)

    def test_saved_run_deltas_exclude_decode_kv_transfer(self):
        cfg = settings({"MODE": "pd", "PREFILL_GPUS": "0,4", "HASH_BLOCK_TOKENS": "4"})
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "config.json").write_text(json.dumps(cfg))
            (run / "selected_trace.jsonl").write_text(json.dumps(row(5, [1, 0])) + "\n")
            self.assertIsNone(analyze_run(run)["observed_prefill"])
            for engine in ("prefill0", "prefill1", "decode0"):
                for phase, counts in (("before", (5, 0, 0)), ("after", (40, 10, 5))):
                    samples = []
                    for source, count in zip(
                        ("local_compute", "local_cache_hit", "external_kv_transfer"),
                        counts,
                        strict=True,
                    ):
                        samples.append(
                            f'vllm:prompt_tokens_by_source_total{{source="{source}"}} '
                            f"{count}\n"
                        )
                    path = run / f"metrics.{phase}.{engine}.prom"
                    path.write_text("".join(samples))
            observed = analyze_run(run)["observed_prefill"]
            self.assertEqual(observed["prompt_tokens"], 100)
            self.assertEqual(observed["local_prefix_pct"], 20)
            self.assertEqual(observed["store_prefix_pct"], 10)
            self.assertEqual(observed["total_prefix_pct"], 30)


if __name__ == "__main__":
    unittest.main()
