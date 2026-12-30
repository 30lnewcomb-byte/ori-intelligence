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

class SmallBFallbackSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repository_root = Path(__file__).resolve().parents[1]
        cls.runtime_source = (repository_root / "runtime.py").read_text(encoding="utf-8")
        cls.worker_source = (repository_root / "small_b_runtime.py").read_text(encoding="utf-8")
        cls.runtime_tree = ast.parse(cls.runtime_source)
        cls.worker_tree = ast.parse(cls.worker_source)

    @staticmethod
    def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
        return next(
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        )

    def test_small_b_request_contains_only_plain_chat_fields(self):
        request_function = self._function(self.runtime_tree, "request_small_b")
        body_assignment = next(
            node
            for node in ast.walk(request_function)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "body" for target in node.targets)
            and isinstance(node.value, ast.Dict)
        )
        keys = {
            key.value
            for key in body_assignment.value.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        self.assertEqual(keys, {"messages", "temperature", "max_tokens", "top_k"})
        self.assertNotIn("tools", keys)

    def test_small_b_request_requires_https_and_uses_bearer_auth(self):
        request_function = self._function(self.runtime_tree, "request_small_b")
        constants = {
            node.value
            for node in ast.walk(request_function)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        self.assertIn("https://", constants)
        self.assertIn("Authorization", constants)
        self.assertIn("Bearer ", constants)
        self.assertIn("ORI_SMALL_B_API_KEY", constants)

    def test_main_calls_small_b_only_when_primary_is_unusable_and_no_tools_are_present(self):
        chat_function = self._function(self.runtime_tree, "chat")
        fallback_branch = next(
            node
            for node in ast.walk(chat_function)
            if isinstance(node, ast.If)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "request_small_b"
                for call in ast.walk(node)
            )
        )
        condition = ast.unparse(fallback_branch.test)
        self.assertIn("not content", condition)
        self.assertIn("not tool_calls", condition)
        self.assertIn("not payload.tools", condition)

    def test_small_b_rejects_tool_payloads(self):
        chat_function = self._function(self.worker_tree, "chat")
        tool_guard = next(
            node
            for node in ast.walk(chat_function)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Attribute)
            and isinstance(node.test.value, ast.Name)
            and node.test.value.id == "payload"
            and node.test.attr == "tools"
        )
        guard_source = ast.unparse(tool_guard)
        self.assertIn("422", guard_source)
        self.assertIn("does not execute or generate tool calls", guard_source)
