#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All rights reserved.
"""Check offline dependency validation without configuring or compiling the project."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
HELPER = ROOT / "3rdparty/LLM_kernels/cmake/ExistingSubmodule.cmake"


@unittest.skipUnless(shutil.which("cmake"), "cmake is not installed")
class ExistingSubmoduleTest(unittest.TestCase):
    def check(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "source with spaces"
            submodule = source / "thirdparty/dep"
            submodule.mkdir(parents=True)
            if mode != "missing":
                (submodule / ".git").mkdir()
            git = folder / "fake_git.py"
            git.write_text(f"#!{sys.executable}\n# Copyright 2026 Tencent Inc. All rights reserved.\n" +
                           "import os, sys\n" +
                           "mode = os.environ['FAKE_SUBMODULE_MODE']\n" +
                           "if mode == 'git_error':\n    raise SystemExit(3)\n" +
                           "if sys.argv[1] == 'ls-tree':\n" +
                           "    print('' if mode == 'unrecorded' else '160000 commit ' + 'a'*40"
                           " + '\\tthirdparty/dep')\n" +
                           "elif sys.argv[1:] == ['rev-parse', '--verify', 'HEAD']:\n" +
                           "    print(('b' if mode == 'mismatch' else 'a')*40)\n" +
                           "else:\n"
                           "    raise SystemExit('Unexpected operation; working-tree patches must be allowed')\n")
            git.chmod(0o755)
            script = folder / "check.cmake"
            script.write_text(f'set(GIT_EXECUTABLE "{git}")\ninclude("{HELPER}")\n' +
                              f'ksana_require_existing_submodule("{source}" "thirdparty/dep")\n')
            return subprocess.run(["cmake", "-P", str(script)], env=dict(os.environ, FAKE_SUBMODULE_MODE=mode),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_matching_revision_and_working_tree_patches_are_allowed(self):
        result = self.check("matching")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("Using recorded local submodule", result.stdout)

    def test_wrong_revision_is_rejected_with_both_hashes(self):
        result = self.check("mismatch")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("a" * 40, result.stdout)
        self.assertIn("b" * 40, result.stdout)

    def test_missing_checkout_is_rejected(self):
        result = self.check("missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Required local submodule is missing", result.stdout)

    def test_unrecorded_repository_is_rejected(self):
        result = self.check("unrecorded")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot read recorded submodule revision", result.stdout)

    def test_git_errors_do_not_silently_disable_validation(self):
        result = self.check("git_error")
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
