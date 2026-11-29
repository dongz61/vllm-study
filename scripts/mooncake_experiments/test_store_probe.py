# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the Store probe's transfer and failure boundaries."""

import ctypes
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from runner import settings
from store_probe import supervise, transfer_buffers


class StoreProbeTests(unittest.TestCase):
    def test_scatter_gather_preserves_bytes_and_passes_replication(self):
        payload = bytes(range(251)) * 263
        source = ctypes.create_string_buffer(payload)
        target = ctypes.create_string_buffer(len(payload))
        src, dst = ctypes.addressof(source), ctypes.addressof(target)
        sizes = [32768, len(payload) - 32768]
        store, replication = MagicMock(), object()

        def put(keys, addresses, lengths, config):
            self.assertIs(config, replication)
            store.data = b"".join(
                ctypes.string_at(ptr, size)
                for ptr, size in zip(addresses[0], lengths[0])
            )
            return [0]

        def get(keys, addresses, lengths):
            offset = 0
            for ptr, size in zip(addresses[0], lengths[0]):
                ctypes.memmove(ptr, store.data[offset : offset + size], size)
                offset += size
            return [offset]

        store.batch_put_from_multi_buffers.side_effect = put
        store.batch_is_exist.return_value = [1]
        store.batch_get_into_multi_buffers.side_effect = get
        stages = []
        result = transfer_buffers(
            store,
            "key",
            [src, src + sizes[0]],
            [dst, dst + sizes[0]],
            sizes,
            replication,
            stages.append,
        )
        self.assertEqual(target.raw, payload)
        self.assertEqual(result["get"], [len(payload)])
        self.assertEqual(stages, ["put", "exists", "get"])

    def test_failed_put_stops_before_get_and_short_read_is_rejected(self):
        store = MagicMock()
        store.batch_put_from_multi_buffers.return_value = [-1]
        with self.assertRaisesRegex(RuntimeError, "batch_put"):
            transfer_buffers(store, "key", [1], [2], [65536], object(), lambda _: None)
        store.batch_get_into_multi_buffers.assert_not_called()
        store.batch_put_from_multi_buffers.return_value = [0]
        store.batch_is_exist.return_value = [1]
        store.batch_get_into_multi_buffers.return_value = [32768]
        with self.assertRaisesRegex(RuntimeError, "batch_get"):
            transfer_buffers(store, "key", [1], [2], [65536], object(), lambda _: None)

    def test_busy_gpu_is_rejected_before_any_service_is_started(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = settings({"RUN_DIR": directory, "SINGLE_GPU": "3"})
            with (
                patch("store_probe.gpu_snapshot", return_value=[{"used_mib": "4096"}]),
                patch("store_probe.Supervisor") as supervisor,
                self.assertRaisesRegex(RuntimeError, "GPU 3 is busy"),
            ):
                supervise(cfg, 90)
            supervisor.assert_not_called()

    def test_native_transport_error_stops_child_and_preserves_last_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            cfg = settings({"RUN_DIR": directory, "SINGLE_GPU": "3"})
            supervisor = MagicMock()
            children = []
            supervisor.children = children

            def start(name, command, env):
                child = MagicMock()
                child.poll.return_value = None
                children.append((name, child, None))
                if name == "probe":
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
                    (run / "probe.log").write_text("local protection error\n")
                    (run / "probe.progress.json").write_text(
                        json.dumps(
                            {
                                "stage": "GPU_roundtrip_65536_1_buffers_put",
                            }
                        )
                    )
                else:
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")

            supervisor.start.side_effect = start
            with (
                patch("store_probe.gpu_snapshot", return_value=[{"used_mib": "0"}]),
                patch(
                    "store_probe.Path.glob",
                    return_value=[Path("/dev/infiniband/uverbs0")],
                ),
                patch("store_probe.check_tcp_ports"),
                patch("store_probe.importlib.metadata.version", return_value="test"),
                patch("store_probe.socket.create_connection", return_value=MagicMock()),
                patch("store_probe.Supervisor", return_value=supervisor),
                self.assertRaisesRegex(RuntimeError, "local protection error"),
            ):
                supervise(cfg, 90)
            supervisor.stop.assert_called_once()
            progress = json.loads((run / "probe.progress.json").read_text())
            self.assertEqual(progress["stage"], "GPU_roundtrip_65536_1_buffers_put")


if __name__ == "__main__":
    unittest.main()
