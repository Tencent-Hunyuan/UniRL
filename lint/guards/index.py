"""Shared single-pass repository index, AST/YAML caches, and low-level helpers."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import tomllib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

ROOT = Path(__file__).resolve().parents[2]
SKIP_PARTS = frozenset({".git", "upstream", "vendor", "__pycache__"})
TOOLING_DIRS = ("benchmarks", "datasets", "lint")
DOCSTRING_DIRS = (*TOOLING_DIRS, "examples", "experimental", "CPPO", "DRPO", "FlowDPPO", "unirl")
RECIPE_SCAN_DIRS = ("examples", "experimental", "CPPO", "DRPO", "FlowDPPO", "unirl")
RECIPE_PACKAGES = ("unirl", "experimental")
REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_READ_THREADS = 32


def normalize_pkg(name: str) -> str:
    """Normalize a PEP 503 Python distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def matches_prefix(module: str, prefix: str) -> bool:
    """Return True when ``module`` equals ``prefix`` or sits beneath it."""
    return module == prefix or module.startswith(prefix + ".")


def is_dataclass(cls: ast.ClassDef) -> bool:
    """Return True when ``cls`` carries a ``@dataclass`` decorator."""
    for dec in cls.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Name) and target.id == "dataclass") or (
            isinstance(target, ast.Attribute) and target.attr == "dataclass"
        ):
            return True
    return False


def is_classvar(annotation: ast.expr) -> bool:
    """Return True when ``annotation`` marks a ``ClassVar`` attribute."""
    node = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return (isinstance(node, ast.Name) and node.id == "ClassVar") or (
        isinstance(node, ast.Attribute) and node.attr == "ClassVar"
    )


def resolve_relative(root: Path, path: Path, node: ast.ImportFrom) -> str | None:
    """Resolve an ``ImportFrom`` node (absolute or relative) to its dotted module path."""
    if node.level == 0:
        return node.module
    package = path.relative_to(root).parts[:-1]
    if node.level > len(package):
        return None
    anchor = package[: len(package) - (node.level - 1)]
    suffix = tuple(node.module.split(".")) if node.module else ()
    return ".".join((*anchor, *suffix)) or None


def stmt_children(node: ast.AST) -> Iterator[ast.AST]:
    """Yield child statement blocks while skipping expression subtrees."""
    for attr in ("body", "orelse", "finalbody"):
        block = getattr(node, attr, None)
        if block:
            yield from block
    handlers = getattr(node, "handlers", None)
    if handlers:
        for handler in handlers:
            yield from handler.body
    cases = getattr(node, "cases", None)
    if cases:
        for case in cases:
            yield from case.body


def mapping_entries(node: yaml.MappingNode) -> dict[str, tuple[int, yaml.Node]]:
    """Expand ``<<`` merge keys in a ``MappingNode`` while preserving 1-based key line numbers."""
    out: dict[str, tuple[int, yaml.Node]] = {}
    for k_node, v_node in node.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value == "<<":
            if isinstance(v_node, yaml.MappingNode):
                for mk, mv in mapping_entries(v_node).items():
                    out.setdefault(mk, mv)
            elif isinstance(v_node, yaml.SequenceNode):
                for item in v_node.value:
                    if isinstance(item, yaml.MappingNode):
                        for mk, mv in mapping_entries(item).items():
                            out.setdefault(mk, mv)
    for k_node, v_node in node.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value != "<<":
            out[k_node.value] = (k_node.start_mark.line + 1, v_node)
    return out


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
    )


def _extract_imports(root: Path, path: Path, tree: ast.AST) -> list[tuple[int, str, tuple[str, ...], bool, bool]]:
    imports: list[tuple[int, str, tuple[str, ...], bool, bool]] = []
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, in_tc = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name, (), alias.asname is None, in_tc))
        elif isinstance(node, ast.ImportFrom):
            module = resolve_relative(root, path, node)
            if module:
                imports.append((node.lineno, module, tuple(alias.name for alias in node.names), False, in_tc))
        elif isinstance(node, ast.If):
            tc_branch = in_tc or _is_type_checking(node.test)
            for child in node.body:
                stack.append((child, tc_branch))
            for child in node.orelse:
                stack.append((child, in_tc))
        else:
            for child in stmt_children(node):
                stack.append((child, in_tc))
    return imports


class RepoIndex:
    """Single-walk file index with shared parallel text reads, AST cache, and YAML cache."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self.py_files: list[Path] = []
        self.modules: dict[str, Path] = {}
        self.recipes: list[Path] = []
        self.exp_requirements: list[Path] = []
        self.patch_dirs: list[Path] = []
        self._texts: dict[Path, str] = {}
        self._parsed: dict[Path, tuple[str, ast.AST] | None] = {}
        self._imports: dict[Path, list[tuple[int, str, tuple[str, ...], bool, bool]]] = {}
        self._yaml_docs: dict[Path, list[yaml.Node]] = {}
        self._pyproject: dict | None = None
        self.sig_cache: dict[str, object] = {}
        self._scan()

    def _scan(self) -> None:
        packages: dict[str, Path] = {}
        modules: dict[str, Path] = {}
        py_set: set[Path] = set()
        dirs: list[Path] = []
        recipes: list[Path] = []
        exp_reqs: list[Path] = []
        patch_dirs: list[Path] = []
        scan_roots = set(DOCSTRING_DIRS) | set(RECIPE_SCAN_DIRS)
        recipe_roots = set(RECIPE_SCAN_DIRS)
        for name in sorted(scan_roots):
            base = self.root / name
            if not base.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                rel_dir = Path(dirpath).relative_to(self.root)
                parts = rel_dir.parts
                dirnames[:] = [d for d in dirnames if d not in SKIP_PARTS]
                dirs.extend(Path(dirpath, d) for d in dirnames)
                if (
                    len(parts) >= 4
                    and parts[:3] == ("unirl", "rollout", "engine")
                    and parts[-1] in ("patches", "_patches")
                ):
                    patch_dirs.append(Path(dirpath))
                importable = parts[0] in RECIPE_PACKAGES and all(p.isidentifier() for p in parts)
                in_recipe_root = parts[0] in recipe_roots
                in_exp = parts[0] == "experimental"
                for fname in filenames:
                    path = Path(dirpath, fname)
                    if fname.endswith(".py"):
                        py_set.add(path)
                        if importable:
                            stem = fname[:-3]
                            if stem == "__init__":
                                packages[".".join(parts)] = path
                                packages[".".join((*parts, stem))] = path
                            elif stem.isidentifier():
                                modules[".".join((*parts, stem))] = path
                    elif in_recipe_root and fnmatch.fnmatch(fname, "*.y*ml"):
                        recipes.append(path)
                    elif in_exp and fnmatch.fnmatch(fname, "requirements*.txt"):
                        exp_reqs.append(path)
        for path in self.root.glob("*.py"):
            py_set.add(path)
        self.py_files = sorted(py_set)
        self.dirs: list[Path] = sorted(dirs)
        self.modules = {**packages, **modules}
        self.recipes = sorted(recipes)
        self.exp_requirements = sorted(exp_reqs)
        self.patch_dirs = sorted(patch_dirs)

    def read_many(self, paths: list[Path]) -> dict[Path, str]:
        missing = [p for p in paths if p not in self._texts]
        if missing:
            with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
                for path, text in zip(missing, pool.map(self._read_one, missing), strict=True):
                    if text is not None:
                        self._texts[path] = text
        return {p: self._texts[p] for p in paths if p in self._texts}

    def text(self, path: Path) -> str | None:
        if path in self._texts:
            return self._texts[path]
        content = self._read_one(path)
        if content is not None:
            self._texts[path] = content
        return content

    @staticmethod
    def _read_one(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def parse(self, path: Path) -> tuple[str, ast.AST] | None:
        if path in self._parsed:
            return self._parsed[path]
        content = self.text(path)
        if content is None:
            self._parsed[path] = None
            return None
        try:
            tree = ast.parse(content, filename=str(path))
        except SyntaxError:
            self._parsed[path] = None
            return None
        result = (content, tree)
        self._parsed[path] = result
        return result

    def imports(self, path: Path) -> list[tuple[int, str, tuple[str, ...], bool, bool]]:
        cached = self._imports.get(path)
        if cached is not None:
            return cached
        parsed = self.parse(path)
        result = [] if parsed is None else _extract_imports(self.root, path, parsed[1])
        self._imports[path] = result
        return result

    def yaml_docs(self, path: Path) -> list[yaml.Node]:
        cached = self._yaml_docs.get(path)
        if cached is not None:
            return cached
        content = self.text(path)
        if content is None:
            self._yaml_docs[path] = []
            return []
        try:
            docs = [doc for doc in yaml.compose_all(content, Loader=YAML_LOADER) if doc is not None]
        except yaml.YAMLError:
            docs = []
        self._yaml_docs[path] = docs
        return docs

    def py_under(self, *prefixes: str) -> list[Path]:
        return [p for p in self.py_files if p.relative_to(self.root).parts[0] in prefixes]

    def dirs_under(self, *prefixes: str) -> list[Path]:
        return [d for d in self.dirs if d.relative_to(self.root).parts[0] in prefixes]

    def preload_py(self, paths: list[Path]) -> None:
        self.read_many(paths)

    def pyproject(self) -> dict:
        if self._pyproject is None:
            self._pyproject = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))
        return self._pyproject

    def pyproject_dep_specs(
        self,
        *,
        extras: tuple[str, ...] | None = None,
        include_overrides: bool = True,
    ) -> list[str]:
        pp = self.pyproject()
        specs = list(pp["project"]["dependencies"])
        opt = pp["project"].get("optional-dependencies", {})
        selected = opt.keys() if extras is None else (e for e in extras if e in opt)
        for name in selected:
            specs.extend(opt[name])
        if include_overrides:
            specs.extend(pp.get("tool", {}).get("uv", {}).get("override-dependencies", []))
        return specs
