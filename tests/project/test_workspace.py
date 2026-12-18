"""防止运行时引用原工程或引入 RSL-RL。"""
import ast
from pathlib import Path
import unittest

from bpx_supermimic.config import load_config, validate
from bpx_supermimic.validation import check_project


class WorkspaceTest(unittest.TestCase):
    def test_layout(self):
        validate(load_config())
        self.assertEqual(check_project().name, "policy.onnx")
        for folder in ("src", "scripts"):
            for path in Path(folder).rglob("*.py"):
                tree = ast.parse(path.read_text())
                self.assertIsNotNone(ast.get_docstring(tree), path)
                names = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names.extend(x.name for x in node.names)
                    if isinstance(node, ast.ImportFrom):
                        names.append(node.module or "")
                self.assertFalse(any(n.startswith(("rsl_rl", "bpx_him", "bpx_dreamwaq")) for n in names), path)
