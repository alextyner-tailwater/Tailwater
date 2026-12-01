"""Every example script compiles, and the tailwater names the new (20+) examples use exist."""
import ast
import py_compile
from pathlib import Path

import pytest

import tailwater as tw

EX = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))


@pytest.mark.parametrize("path", EX, ids=[p.name for p in EX])
def test_example_compiles(path):
    py_compile.compile(str(path), doraise=True)


@pytest.mark.parametrize("path", [p for p in EX if p.name[:2].isdigit() and int(p.name[:2]) >= 20],
                         ids=lambda p: p.name)
def test_new_examples_reference_real_names(path):
    import importlib
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tailwater"):
            mod = importlib.import_module(node.module)
            for a in node.names:
                assert hasattr(mod, a.name) or importlib.util.find_spec(f"{node.module}.{a.name}"), \
                    f"{path.name}: {node.module}.{a.name}"
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tw":
            assert hasattr(tw, node.attr), f"{path.name}: tw.{node.attr}"
