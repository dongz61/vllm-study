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


if __name__ == "__main__":
    unittest.main()
