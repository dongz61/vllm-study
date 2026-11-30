# SPDX-License-Identifier: Apache-2.0
"""Exercise host-to-container configuration forwarding without running Docker."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


def bash_executable():
    git = shutil.which("git")
    if os.name == "nt" and git:
        candidate = Path(git).resolve().parents[1] / "bin/bash.exe"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("bash")


class WrapperTests(unittest.TestCase):
    @unittest.skipUnless(bash_executable(), "Bash is not installed")
    def test_native_wrapper_rejects_busy_gpu_and_stops_only_its_diagnostic(self):
        script = Path(__file__).with_name("perftest.sh").resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            startup, capture = root / "bash_env.sh", root / "docker_args.txt"
            startup.write_text(
                'MOCK_RESULTS_POSIX=$(cd "$MOCK_RESULTS" && pwd)\n'
                'MOCK_REPO_POSIX=$(cd "$MOCK_REPO" && pwd)\n'
                "git() { echo fixture-commit; }\n"
                "flock() { return 0; }\n"
                'nvidia-smi() { echo "GPU-test, $MOCK_USED_MIB"; }\n'
                "docker() {\n"
                ' printf "<%s>" "$@" >> "$DOCKER_CAPTURE"\n'
                ' printf "\\n" >> "$DOCKER_CAPTURE"\n'
                ' if [[ "$1" == inspect ]]; then\n'
                '  case "$*" in\n'
                "   *vllm-study.rdma-source*) echo source-id ;;\n"
                "   *vllm-study.rdma-gpu*) echo GPU-test ;;\n"
                '   *vllm-study.rdma-repo*) echo "$MOCK_REPO_POSIX" ;;\n'
                '   *.Mounts*) echo "$MOCK_RESULTS_POSIX" ;;\n'
                "   *.State.Running*) echo false ;;\n"
                "   *.Id*) echo source-id ;;\n"
                '   *) echo "{}" ;;\n'
                "  esac\n"
                ' elif [[ "$*" == *perftest_probe.py* ]]; then return 17\n'
                " fi\n"
                "}\n",
                encoding="utf-8",
            )
            for used, expected in (("4096", 2), ("0", 17)):
                with self.subTest(used=used):
                    capture.write_text("")
                    env = {
                        **os.environ,
                        "BASH_ENV": startup.as_posix(),
                        "MOCK_RESULTS": root.as_posix(),
                        "MOCK_REPO": script.parents[2].as_posix(),
                        "DOCKER_CAPTURE": capture.as_posix(),
                        "MOCK_USED_MIB": used,
                        "SINGLE_GPU": "3",
                        "CONTAINER": "fixture-source",
                        "GPU_BUSY_MIB": "512",
                    }
                    for name in ("CONFIG_FILE", "PERFTEST_DIAG_CONTAINER"):
                        env.pop(name, None)
                    result = subprocess.run(
                        [bash_executable(), script.as_posix()],
                        env=env,
                        text=True,
                        capture_output=True,
                        timeout=15,
                    )
                    self.assertEqual(
                        result.returncode, expected, result.stdout + result.stderr
                    )
                    args = capture.read_text()
                    if used == "4096":
                        self.assertEqual(args, "")
                    else:
                        self.assertIn("<stop><-t><10><fixture-source-rdma-gpu3>", args)
                        self.assertNotIn("<stop><-t><10><fixture-source>", args)
                        self.assertIn("perftest_build.sh", args)
                        self.assertIn("<fixture-source-rdma-gpu3><uv>", args)

    @unittest.skipUnless(bash_executable(), "Bash is not installed")
    def test_gpu_registration_flag_reaches_docker_without_empty_override(self):
        script = Path(__file__).with_name("run.sh").resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            startup, capture = root / "bash_env.sh", root / "docker_args.txt"
            startup.write_text(
                "git() { echo fixture-commit; }\n"
                "docker() {\n"
                '  printf "<%s>" "$@" >> "$DOCKER_CAPTURE"\n'
                '  printf "\\n" >> "$DOCKER_CAPTURE"\n'
                '  if [[ "${1:-}" == inspect && "${2:-}" == -f ]]; then\n'
                "    echo true\n"
                "  fi\n"
                "}\n",
                encoding="utf-8",
            )
            for value in ("0", "1", ""):
                with self.subTest(value=value):
                    capture.write_text("")
                    env = {
                        **os.environ,
                        "BASH_ENV": startup.as_posix(),
                        "DOCKER_CAPTURE": capture.as_posix(),
                        "WITH_NVIDIA_PEERMEM": value,
                        "TRACE_PATH": "/nonexistent-trace-for-probe",
                    }
                    env.pop("CONFIG_FILE", None)
                    result = subprocess.run(
                        [bash_executable(), script.as_posix(), "--probe-store"],
                        env=env,
                        text=True,
                        capture_output=True,
                        timeout=15,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    args = capture.read_text()
                    if value:
                        self.assertIn(f"<--env><WITH_NVIDIA_PEERMEM={value}>", args)
                    else:
                        self.assertNotIn("<--env><WITH_NVIDIA_PEERMEM", args)
                    self.assertIn("store_probe.py", args)
                    self.assertNotIn("<prepare>", args)

    @unittest.skipUnless(bash_executable(), "Bash is not installed")
    def test_decode_overrides_and_trace_defaults_reach_prepare_and_run(self):
        script = Path(__file__).with_name("run.sh").resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            startup, capture = root / "bash_env.sh", root / "docker_args.txt"
            trace = root / "trace.jsonl"
            trace.touch()
            startup.write_text(
                "git() { echo fixture-commit; }\n"
                "docker() {\n"
                '  printf "<pool=%s>" "$DECODE_STORE_SEGMENT_SIZE" '
                '>> "$DOCKER_CAPTURE"\n'
                '  printf "<nic=%s>" "$DECODE_RDMA_DEVICE" >> "$DOCKER_CAPTURE"\n'
                '  printf "<defaults=%s><arrival=%s><scale=%s>" '
                '"$USE_VLLM_DEFAULTS" "$ARRIVAL_MODE" "$TIME_SCALE" '
                '>> "$DOCKER_CAPTURE"\n'
                '  printf "<%s>" "$@" >> "$DOCKER_CAPTURE"\n'
                '  printf "\\n" >> "$DOCKER_CAPTURE"\n'
                '  if [[ "${1:-}" == inspect && "${2:-}" == -f ]]; then\n'
                "    echo true\n"
                "  fi\n"
                "}\n",
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "BASH_ENV": startup.as_posix(),
                "DOCKER_CAPTURE": capture.as_posix(),
                "DECODE_STORE_SEGMENT_SIZE": "0",
                "DECODE_RDMA_DEVICE": "mlx5_3",
                "MODE": "pd",
                "TRACE_PATH": trace.as_posix(),
                "USE_VLLM_DEFAULTS": "1",
            }
            for name in ("CONFIG_FILE", "ARRIVAL_MODE", "TIME_SCALE"):
                env.pop(name, None)
            result = subprocess.run(
                [bash_executable(), script.as_posix()],
                env=env,
                text=True,
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = capture.read_text().splitlines()
            for action in ("prepare", "run"):
                with self.subTest(action=action):
                    call = next(line for line in args if line.endswith(f"<{action}>"))
                    self.assertIn("<--env><DECODE_STORE_SEGMENT_SIZE>", call)
                    self.assertIn("<--env><DECODE_RDMA_DEVICE>", call)
                    self.assertIn("<--env><USE_VLLM_DEFAULTS>", call)
                    self.assertIn("<--env><ARRIVAL_MODE>", call)
                    self.assertIn("<--env><TIME_SCALE>", call)
                    self.assertTrue(
                        call.startswith(
                            "<pool=0><nic=mlx5_3><defaults=1><arrival=trace><scale=1>"
                        )
                    )

    @unittest.skipUnless(bash_executable(), "Bash is not installed")
    def test_prefix_analysis_accepts_saved_run_or_streamed_trace(self):
        script = Path(__file__).with_name("run.sh").resolve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            startup = root / "bash_env.sh"
            trace = root / "trace.jsonl"
            trace.write_text("trace fixture\n")
            startup.write_text(
                "docker() {\n"
                '  if [[ "$1" == inspect && "$2" == -f ]]; then\n'
                "    echo true\n"
                '  elif [[ "$*" == *prefix_reuse.py* ]]; then\n'
                '    printf "<%s>" "$@"\n'
                "    cat\n"
                "  fi\n"
                "}\n",
                encoding="utf-8",
            )
            env = {**os.environ, "BASH_ENV": startup.as_posix()}
            env.pop("CONFIG_FILE", None)
            for args, path, marker in (
                (["d-out-1000-cur256"], "/missing-trace", "<d-out-1000-cur256>"),
                (
                    ["--scan-step", "100"],
                    trace.as_posix(),
                    "<--scan-step><100>trace fixture",
                ),
            ):
                with self.subTest(args=args):
                    result = subprocess.run(
                        [bash_executable(), script.as_posix(), "--prefix-reuse", *args],
                        env={**env, "TRACE_PATH": path},
                        text=True,
                        capture_output=True,
                        timeout=15,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertIn(marker, result.stdout)
                    self.assertIn("prefix_reuse.py", result.stdout)


if __name__ == "__main__":
    unittest.main()
