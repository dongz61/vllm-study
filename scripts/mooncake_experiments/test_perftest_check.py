# SPDX-License-Identifier: Apache-2.0
"""Regression checks for perftest's nonzero help exit and required features."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_run_wrapper import bash_executable


@unittest.skipUnless(bash_executable(), "Bash is not installed")
class PerftestCheckTests(unittest.TestCase):
    def check_fixture(
        self, directory, *, exit_code=1, dmabuf_macro=True, dmabuf_help=True
    ):
        root = Path(directory)
        source, run = root / "source", root / "run"
        source.mkdir()
        run.mkdir()
        (source / "config.h").write_text(
            "#define HAVE_CUDA 1\n"
            + ("#define HAVE_CUDA_DMABUF 1\n" if dmabuf_macro else ""),
            newline="\n",
        )
        binary = source / "ib_write_bw"
        binary.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' '  --use_cuda=<device>'\n"
            + ("printf '%s\\n' '  --use_cuda_dmabuf'\n" if dmabuf_help else "")
            + f"exit {exit_code}\n",
            newline="\n",
        )
        binary.chmod(0o755)
        startup = root / "bash_env.sh"
        startup.write_text("ldd() { echo fixture-libraries; }\n", newline="\n")
        script = Path(__file__).with_name("perftest_check.sh").resolve()
        result = subprocess.run(
            [bash_executable(), script.as_posix(), source.as_posix(), run.as_posix()],
            env={**os.environ, "BASH_ENV": startup.as_posix()},
            text=True,
            capture_output=True,
            timeout=15,
        )
        return result, run

    def test_complete_help_can_exit_zero_or_one(self):
        for code in (0, 1):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                result, run = self.check_fixture(directory, exit_code=code)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(
                    (run / "perftest.help.exit.txt").read_text().strip(), str(code)
                )
                self.assertTrue((run / "perftest.config.h").is_file())

    def test_nonzero_help_does_not_hide_missing_feature_or_option(self):
        for kwargs, expected in (
            ({"dmabuf_macro": False}, "feature missing: HAVE_CUDA_DMABUF"),
            ({"dmabuf_help": False}, "option missing: --use_cuda_dmabuf"),
        ):
            with (
                self.subTest(kwargs=kwargs),
                tempfile.TemporaryDirectory() as directory,
            ):
                result, _ = self.check_fixture(directory, **kwargs)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)

    def test_crash_exit_is_rejected_even_if_flags_were_printed(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.check_fixture(directory, exit_code=139)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("failed unexpectedly (exit=139)", result.stderr)
