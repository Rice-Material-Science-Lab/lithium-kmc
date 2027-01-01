#!/usr/bin/env python3
"""Regression tests for check_wasm_build_config.py.

Each test copies the real repo files into a temp dir, introduces one kind of
drift, and asserts the checker fails (or passes for the clean copy).
Run: python3 -m unittest scripts/test_check_wasm_build_config.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import re
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("checker", HERE / "check_wasm_build_config.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

FILES = ["lkmc-wasm.cpp", "scripts/build-wasm.sh", ".github/workflows/push-to-other-repo.yml"]


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for f in FILES:
            (self.tmp / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, self.tmp / f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def run_checker(self) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = checker.main(self.tmp)
        return code, err.getvalue()

    def edit(self, rel: str, fn):
        p = self.tmp / rel
        p.write_text(fn(p.read_text()))

    def drop_export(self, rel: str, name: str):
        self.edit(rel, lambda t: t.replace(f"'{name}',", "", 1))

    def test_clean_repo_passes(self):
        code, err = self.run_checker()
        self.assertEqual(code, 0, err)

    def test_pr78_drift_is_caught(self):
        # November: the build command lacked the two PR #78 exports.
        for name in ("_get_intercalation_json", "_get_intercalation_json_len"):
            self.drop_export("scripts/build-wasm.sh", name)
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("_get_intercalation_json_len", err)
        self.assertIn("header em++ command differs", err)

    def test_header_missing_export_is_caught(self):
        # d94be05: the header comment lacked _add_graphite_lattice.
        self.drop_export("lkmc-wasm.cpp", "_add_graphite_lattice")
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("header em++ command differs", err)

    def test_new_keepalive_without_export_is_caught(self):
        self.edit("lkmc-wasm.cpp", lambda t: t.replace(
            "    EMSCRIPTEN_KEEPALIVE\n    int get_height()",
            "    EMSCRIPTEN_KEEPALIVE\n    int get_new_thing() { return 1; }\n\n"
            "    EMSCRIPTEN_KEEPALIVE\n    int get_height()", 1))
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("_get_new_thing", err)

    def test_export_without_keepalive_is_caught(self):
        for rel in ("scripts/build-wasm.sh", "lkmc-wasm.cpp"):
            self.edit(rel, lambda t: t.replace("'_malloc','_free'", "'_ghost','_malloc','_free'"))
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("_ghost", err)

    def test_duplicate_export_is_caught(self):
        for rel in ("scripts/build-wasm.sh", "lkmc-wasm.cpp"):
            self.edit(rel, lambda t: t.replace("'_malloc','_free'", "'_malloc','_free','_free'"))
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("duplicates", err)

    def test_inline_em_in_workflow_is_caught(self):
        self.edit(".github/workflows/push-to-other-repo.yml", lambda t: t.replace(
            "run: bash scripts/build-wasm.sh", "run: em++ lkmc-wasm.cpp -o public/lkmc-wasm.js", 1))
        code, err = self.run_checker()
        self.assertEqual(code, 1)
        self.assertIn("inline em++", err)


if __name__ == "__main__":
    unittest.main()
