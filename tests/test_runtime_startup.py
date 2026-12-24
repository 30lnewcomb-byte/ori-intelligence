"""Startup checks for the lightweight HTTP entry point."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


class RuntimeStartupTests(unittest.TestCase):
    def test_tensorflow_imports_are_deferred_until_background_loading(self) -> None:
        repository_root = Path(__file__).resolve().parents[1]
        source = (repository_root / "runtime.py").read_text(encoding="utf-8")
        tree = ast.parse(source)

        top_level_modules: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_modules.add(node.module)

        heavy_modules = {
            "tensorflow",
            "tensorflow_core.model",
            "tensorflow_core.ori_model",
            "tensorflow_core.specialized_workers",
            "tensorflow_core.vision",
        }
        self.assertTrue(
            heavy_modules.isdisjoint(top_level_modules),
            f"Heavy TensorFlow modules imported at module scope: {heavy_modules & top_level_modules}",
        )

        loader = next(
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "load_models_in_background"
        )
        deferred_modules: set[str] = set()
        for node in ast.walk(loader):
            if isinstance(node, ast.Import):
                deferred_modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                deferred_modules.add(node.module)

        self.assertIn("tensorflow", deferred_modules)
        self.assertIn("tensorflow_core.ori_model", deferred_modules)
        self.assertIn("tensorflow_core.specialized_workers", deferred_modules)


if __name__ == "__main__":
    unittest.main()
