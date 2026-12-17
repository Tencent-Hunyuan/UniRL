#!/usr/bin/env python3
"""Unified single-pass AST, YAML, and README static guard runner for UniRL."""

from __future__ import annotations

import argparse
import ast
import fnmatch
import os
import posixpath
import re
import subprocess
import sys
import tomllib
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml
from markdown_it import MarkdownIt
from markdown_it.token import Token

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = frozenset({".git", "upstream", "vendor", "__pycache__"})
DOCSTRING_DIRS = ("benchmarks", "datasets", "examples", "experimental", "lint", "CPPO", "DRPO", "FlowDPPO", "unirl")
RECIPE_SCAN_DIRS = ("examples", "experimental", "CPPO", "DRPO", "FlowDPPO", "unirl")
RECIPE_PACKAGES = ("unirl", "experimental")
MAX_DOCSTRING_LINE = 120  # matches [tool.ruff] line-length
_READ_THREADS = 32

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_FLOOR_RE = re.compile(r"(?:>=|==)\s*([0-9][0-9A-Za-z.]*)")
_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_HYDRA_RESERVED = frozenset({"_target_", "_partial_", "_recursive_", "_convert_", "_args_"})
# Role key path -> trainer-injected kwargs supplied by remote_hydra(...) (must not be duplicated in YAML).
_TRAINER_ROLE_INJECTED: dict[tuple[str, ...], frozenset[str]] = {
    ("pipeline",): frozenset({"bundle"}),
    ("ar", "pipeline"): frozenset({"bundle"}),
    ("diffusion", "pipeline"): frozenset({"bundle"}),
    ("backend",): frozenset({"bundle"}),
    ("ar", "backend"): frozenset({"bundle"}),
    ("diffusion", "backend"): frozenset({"bundle"}),
    ("stack",): frozenset({"fsdp_backend", "algorithm", "ar_algorithm", "image_algorithm"}),
    ("ar", "stack"): frozenset({"fsdp_backend", "algorithm"}),
    ("diffusion", "stack"): frozenset({"fsdp_backend", "algorithm"}),
    ("rollout",): frozenset({"pipeline"}),
    ("sync",): frozenset({"backend", "rollout"}),
    ("sync", "ar"): frozenset({"backend", "rollout"}),
    ("sync", "diffusion"): frozenset({"backend", "rollout"}),
    ("track_builder",): frozenset({"pipeline"}),
    ("reward_stack",): frozenset({"rollout", "reward"}),
    ("algorithm",): frozenset({"pipeline", "backend"}),
}
# Top-level Hydra-instantiated sections that accept `_args_`; all other blocks are keyword-only.
_HYDRA_INSTANTIATE_ROOTS = frozenset({"data_source", "reward", "transfer_queue", "sampling"})
# Documented pyproject.toml extras that requirements.txt aligns with (see requirements.txt header).
_REQUIREMENTS_PROFILE_EXTRAS = ("train", "infer", "eval", "sglang")

_MOVE_DOCSTRING = (
    "move upstream-divergence records, numerical constraints, and implementer contracts to the nearest README.md; "
    "keep runtime-only facts (shapes, dtypes, ranges) — in the one line as ``[B, C, H, W]``, or as a trailing "
    "# annotation"
)

UPWARD = (
    "unirl.algorithms",
    "unirl.data",
    "unirl.models",
    "unirl.reward",
    "unirl.rollout",
    "unirl.train",
    "unirl.trainer",
)

# owner -> (forbidden prefixes, allowed sub-prefixes carved back out of forbidden).
CORE_DEPENDENCY_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "config": (UPWARD, ()),
    "data": (UPWARD, ("unirl.data",)),
    "sde": (UPWARD, ()),
    "types": (UPWARD, ()),
    "utils": (UPWARD, ()),
    "model contracts": (UPWARD, ("unirl.models.types",)),
    "models": (("unirl.algorithms", "unirl.data", "unirl.reward", "unirl.rollout", "unirl.trainer"), ()),
    "algorithms": (
        ("unirl.data", "unirl.models", "unirl.reward", "unirl.rollout", "unirl.trainer"),
        ("unirl.models.types",),
    ),
    "train": (
        ("unirl.algorithms", "unirl.models", "unirl.reward", "unirl.rollout", "unirl.trainer"),
        ("unirl.algorithms.base", "unirl.models.types"),
    ),
    "distributed": (
        (
            "unirl.algorithms",
            "unirl.data",
            "unirl.models",
            "unirl.reward",
            "unirl.rollout",
            "unirl.train",
            "unirl.trainer",
        ),
        (),
    ),
    "reward": (("unirl.algorithms", "unirl.data", "unirl.models", "unirl.rollout", "unirl.train", "unirl.trainer"), ()),
    "rollout": (("unirl.algorithms", "unirl.data", "unirl.reward", "unirl.train", "unirl.trainer"), ()),
}

# Self-shrinking ratchets for named open coupling debt (unirl/README.md).
# (owner, forbidden_prefix) -> (guidance, {relpath: exact allowed target sub-prefix}).
DEPENDENCY_DEBT_RATCHETS: dict[tuple[str, str], tuple[str, dict[str, str]]] = {
    (
        "models",
        "unirl.train",
    ): (
        "depend on unirl.models.types contracts instead of reaching into unirl.train",
        {
            "unirl/models/cosmos3/track_builder.py": "unirl.train.sft.track_builder",
            "unirl/models/hunyuan_image3/bundle.py": "unirl.train.backend.veomni.ep",
            "unirl/models/qwen3_5/bundle.py": "unirl.train.backend.veomni",
            "unirl/models/qwen3_moe/bundle.py": "unirl.train.backend.veomni",
        },
    ),
    (
        "algorithms",
        "unirl.train",
    ): (
        "expose adapter/train capabilities through a model/backend protocol instead of importing unirl.train",
        {
            "unirl/algorithms/aropd.py": "unirl.train.lora",
            "unirl/algorithms/base.py": "unirl.train.lora",
            "unirl/algorithms/diffusionnft.py": "unirl.train.lora",
            "unirl/algorithms/diffusionopd.py": "unirl.train.lora",
        },
    ),
}

# Pre-existing derived-recipe merge leak locked behind a self-shrinking ratchet:
# (recipe_relpath, block_key_path, target_dotted, param_name).
RECIPE_PARAM_DEBT_RATCHET: frozenset[tuple[str, str, str, str]] = frozenset(
    {
        (
            "examples/diffusion/wan22/wan22_t2v_14b_dancegrpo_fastvideo.yaml",
            "rollout",
            "unirl.rollout.engine.fastvideo.engine.FastVideoRolloutEngine",
            "stage_attrs",
        ),
        (
            "examples/diffusion/wan22/wan22_t2v_14b_dancegrpo_fastvideo.yaml",
            "rollout",
            "unirl.rollout.engine.fastvideo.engine.FastVideoRolloutEngine",
            "forward_batch_size",
        ),
    }
)

HOT_PATH_PURE_COMPUTE_DIRS = ("unirl/algorithms", "unirl/sde")
HOT_PATH_LOOP_SYNC_METHODS = frozenset({"item", "cpu", "tolist", "numpy", "nonzero"})
# Exact occurrence-count ratchet: (relpath, kind) -> frozen count (fails on both growth and removal).
HOT_PATH_DEBT_RATCHET: dict[tuple[str, str], int] = {
    ("unirl/algorithms/bagel_flow_unigrpo.py", "empty_cache"): 1,
    ("unirl/algorithms/bagel_flow_unigrpo.py", "loop:item"): 1,
    ("unirl/algorithms/cosmos3_sft.py", "loop:tolist"): 1,
    ("unirl/algorithms/cppo.py", "loop:item"): 1,
    ("unirl/algorithms/diffusionnft.py", "loop:item"): 1,
    ("unirl/algorithms/dppo.py", "loop:item"): 1,
    ("unirl/algorithms/drpo.py", "loop:item"): 1,
    ("unirl/algorithms/flowdppo.py", "loop:cpu"): 2,
    ("unirl/algorithms/flowdppo.py", "loop:item"): 2,
    ("unirl/algorithms/flowgrpo.py", "loop:item"): 1,
    ("unirl/algorithms/grpo.py", "loop:item"): 2,
    ("unirl/algorithms/gspo.py", "loop:item"): 1,
    ("unirl/algorithms/sft.py", "loop:item"): 1,
}

# Pass-through third-party wire bags skipped by canonical-naming YAML scans.
WIRE_BAG_KEYS = frozenset(
    {
        "engine_kwargs",
        "omni_extra",
        "deploy_config_override",
        "sampler_kwargs",
        "chat_template_kwargs",
        "name_remap",
        "params",
    }
)
CANONICAL_NAME_SKIP_FILES = frozenset({"experimental/refl/reward/videoalign/model/configs.py"})

# banned_synonym -> (canonical_name, frozen legacy files).
# Checked on Python @dataclass fields, __init__ params, and untargeted YAML recipe keys;
# keys inside `_target_` blocks follow Python signatures (avoiding Catch-22 for legacy targets).
CANONICAL_VOCABULARY: dict[str, tuple[str, frozenset[str]]] = {
    "model_path": (
        "pretrained_model_ckpt_path",
        frozenset({"unirl/rollout/engine/vllm_omni/config.py", "experimental/refl/reward/face/scorer.py"}),
    ),
    "reward_model_path": (
        "pretrained_model_ckpt_path",
        frozenset({"experimental/refl/reward/videoalign/scorer.py"}),
    ),
    "model_name_or_path": ("pretrained_model_ckpt_path", frozenset()),
    "vae_precision": ("vae_dtype", frozenset({"unirl/models/cosmos3/config.py"})),
    "master_precision": ("master_dtype", frozenset({"unirl/models/cosmos3/config.py"})),
    "flow_shift": ("shift", frozenset({"unirl/models/cosmos3/config.py"})),
    "timestep_shift": (
        "shift",
        frozenset({"unirl/models/sensenova_u1/config.py", "unirl/algorithms/sft.py"}),
    ),
    "sp_degree": ("sp_size", frozenset({"unirl/rollout/engine/sglang_diffusion/config.py"})),
    "cfg_weight": (
        "guidance_scale",
        frozenset({"unirl/models/janus_pro/image_ar.py", "unirl/models/janus_pro/conditions.py"}),
    ),
    "eval_cfg_text_scale": (
        "guidance_scale",
        frozenset(
            {
                "unirl/trainer/pe.py",
                "unirl/trainer/unified_model.py",
                "examples/pe/pe_it2i_sglang_lora_editreward.yaml",
                "examples/pe/pe_it2i_trainside_editreward.yaml",
            }
        ),
    ),
    "startup_timeout": ("startup_timeout_s", frozenset({"unirl/reward/managed_process.py"})),
    "shutdown_timeout": ("shutdown_timeout_s", frozenset({"unirl/reward/managed_process.py"})),
    "cliprange_value": ("clip_range_value", frozenset({"unirl/algorithms/ppo.py"})),
    "target_decay": ("ema_decay", frozenset({"unirl/train/configs.py"})),
    "logging_dir": (
        "log_dir",
        frozenset({"examples/unified_model/hi3_vllmomni.yaml", "examples/unified_model/hi3_vllmomni_veomni_ep.yaml"}),
    ),
    "img_size": ("image_size", frozenset({"unirl/models/janus_pro/image_ar.py"})),
}

# Named existing DELETE-WHEN gaps (patch_dir, entry_name) — adding any new patch fails immediately.
PATCH_DELETE_WHEN_DEBT_RATCHET: frozenset[tuple[str, str]] = frozenset(
    {
        ("unirl/rollout/engine/sglang_diffusion/_patches", "wrap_mp_process_for_children"),
        ("unirl/rollout/engine/fastvideo/_patches", "conditions"),
        ("unirl/rollout/engine/fastvideo/_patches", "contracts"),
        ("unirl/rollout/engine/fastvideo/_patches", "denoising"),
        ("unirl/rollout/engine/fastvideo/_patches", "multiproc"),
        ("unirl/rollout/engine/fastvideo/_patches", "offload"),
        ("unirl/rollout/engine/fastvideo/_patches", "unipc"),
        ("unirl/rollout/engine/fastvideo/_patches", "weights"),
    }
)

# README guard constants (consolidated from check_readmes.py).
_VENDORED_PARTS = frozenset({"vendor", "upstream"})
_VENDORED_TOP = frozenset({"unirl-reward-service"})
_BENCHMARK_DATA_RE = re.compile(r"^benchmarks/[^/]+/[^/]+/data(?:/|$)")
_COMMITTED_ROOTS = (
    ".claude/",
    ".cursor/",
    ".github/",
    "unirl/",
    "unirl-reward-service/",
    "examples/",
    "experimental/",
    "lint/",
    "benchmarks/",
    "assets/",
    "CPPO/",
    "DRPO/",
    "FlowDPPO/",
)
_COMMITTED_ROOT_DIRS = frozenset(r.rstrip("/") for r in _COMMITTED_ROOTS)
_COMMITTED_DATASET_EXTS = (".py", ".yaml", ".yml", ".md", ".sh", ".toml", ".txt", ".jsonl")
_PLACEHOLDER_CHARS = (" ", "*", "<", ">", "{", "}", "$", "=", "|", ",", ":", "...")
_TODO_RE = re.compile(r"\b(TODO|FIXME|XXX)\b")
_YAML_RE = re.compile(r"""(?<![^\s'"`(=])(?:\./)*(examples/[^\s'"`()<>|;&=]+\.ya?ml/?)(?=[\s'"`),;]|$)""")
_EXTERNAL_URL_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")
_SLUG_CATS = frozenset({"Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Nd"})
_README_GUIDE_HINT = "see .claude/skills/development/readme-guide/SKILL.md"
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_MD = MarkdownIt("commonmark")


@dataclass(frozen=True)
class _Signature:
    """Statically extracted callable parameter set for a recipe ``_target_``."""

    params: frozenset[str]
    required: frozenset[str]
    pos_params: tuple[str, ...] = ()
    open_args: bool = False
    open_kwargs: bool = False


def _normalize_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _matches_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
    )


def _resolve_relative(root: Path, path: Path, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    package = path.relative_to(root).parts[:-1]
    if node.level > len(package):
        return None
    anchor = package[: len(package) - (node.level - 1)]
    suffix = tuple(node.module.split(".")) if node.module else ()
    return ".".join((*anchor, *suffix)) or None


def _stmt_children(node: ast.AST) -> Iterator[ast.AST]:
    """Yield child statement lists (skipping expression subtrees where imports/docstrings cannot live)."""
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


def _extract_imports(root: Path, path: Path, tree: ast.AST) -> list[tuple[int, str, tuple[str, ...], bool, bool]]:
    """Return ``(lineno, module, from_names, is_bare_import, in_type_checking)`` for all imports."""
    imports: list[tuple[int, str, tuple[str, ...], bool, bool]] = []
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, in_tc = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name, (), alias.asname is None, in_tc))
        elif isinstance(node, ast.ImportFrom):
            module = _resolve_relative(root, path, node)
            if module:
                imports.append((node.lineno, module, tuple(alias.name for alias in node.names), False, in_tc))
        elif isinstance(node, ast.If):
            tc_branch = in_tc or _is_type_checking(node.test)
            for child in node.body:
                stack.append((child, tc_branch))
            for child in node.orelse:
                stack.append((child, in_tc))
        else:
            for child in _stmt_children(node):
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
        self._sig_cache: dict[str, _Signature | None] = {}
        self._scan()

    def _scan(self) -> None:
        packages: dict[str, Path] = {}
        modules: dict[str, Path] = {}
        py_set: set[Path] = set()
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

    @staticmethod
    def _read_one(path: Path) -> str | None:
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return None

    def parse(self, path: Path) -> tuple[str, ast.AST] | None:
        if path in self._parsed:
            return self._parsed[path]
        text = self._texts.get(path)
        if text is None:
            text = self._read_one(path)
            if text is None:
                self._parsed[path] = None
                return None
            self._texts[path] = text
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            self._parsed[path] = None
            return None
        result = (text, tree)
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
        text = self._texts.get(path)
        if text is None:
            text = self._read_one(path)
            if text is None:
                self._yaml_docs[path] = []
                return []
            self._texts[path] = text
        try:
            docs = [doc for doc in yaml.compose_all(text, Loader=_YAML_LOADER) if doc is not None]
        except yaml.YAMLError:
            docs = []
        self._yaml_docs[path] = docs
        return docs

    def py_under(self, *prefixes: str) -> list[Path]:
        return [p for p in self.py_files if p.relative_to(self.root).parts[0] in prefixes]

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


# ---------------------------------------------------------------------------
# Guard 1: recipe-targets (symbol resolution + AST signature + derived merge)
# ---------------------------------------------------------------------------


def _is_dataclass(cls: ast.ClassDef) -> bool:
    for dec in cls.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Name) and target.id == "dataclass") or (
            isinstance(target, ast.Attribute) and target.attr == "dataclass"
        ):
            return True
    return False


def _is_classvar(annotation: ast.expr) -> bool:
    node = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return (isinstance(node, ast.Name) and node.id == "ClassVar") or (
        isinstance(node, ast.Attribute) and node.attr == "ClassVar"
    )


def _field_call_info(value: ast.expr | None) -> tuple[bool, bool]:
    """Return ``(is_init_field, has_default)`` for a dataclass field default expression."""
    if value is None:
        return True, False
    if isinstance(value, ast.Call):
        fn = value.func
        is_field = (isinstance(fn, ast.Name) and fn.id == "field") or (
            isinstance(fn, ast.Attribute) and fn.attr == "field"
        )
        if is_field:
            is_init = True
            has_default = False
            for kw in value.keywords:
                if kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    is_init = False
                if kw.arg in ("default", "default_factory"):
                    has_default = True
            return is_init, has_default
    return True, True


def _module_bindings(root: Path, path: Path, tree: ast.AST) -> tuple[dict[str, ast.AST], dict[str, tuple[str, str]]]:
    """Map top-level local definitions and imported symbols in ``path``."""
    defs: dict[str, ast.AST] = {}
    imported: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defs[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defs[target.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defs[node.target.id] = node
        elif isinstance(node, ast.ImportFrom):
            mod = _resolve_relative(root, path, node)
            if not mod:
                continue
            for alias in node.names:
                if alias.name != "*":
                    imported[alias.asname or alias.name] = (mod, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported[alias.asname or alias.name.split(".")[0]] = (alias.name, "")
    return defs, imported


def _resolve_ast_symbol(
    index: RepoIndex,
    module_path: Path,
    name: str,
    seen: frozenset[tuple[Path, str]] = frozenset(),
) -> tuple[Path, ast.AST] | None:
    """Follow re-exports in ``module_path`` to the defining AST node for ``name``."""
    key = (module_path, name)
    if key in seen:
        return None
    parsed = index.parse(module_path)
    if parsed is None:
        return None
    defs, imported = _module_bindings(index.root, module_path, parsed[1])
    if name in defs:
        return module_path, defs[name]
    if name in imported:
        mod, orig = imported[name]
        if orig:
            sub = index.modules.get(mod)
            if sub is not None:
                return _resolve_ast_symbol(index, sub, orig, seen | {key})
            sub_mod = index.modules.get(f"{mod}.{orig}")
            if sub_mod is not None:
                return sub_mod, ast.Module(body=[], type_ignores=[])
    return None


def _resolve_base_class(
    index: RepoIndex,
    cls_path: Path,
    base_expr: ast.expr,
) -> tuple[Path, ast.ClassDef] | None:
    """Resolve a class base expression to a first-party ``(path, ClassDef)`` when possible."""
    parsed = index.parse(cls_path)
    if parsed is None:
        return None
    defs, imported = _module_bindings(index.root, cls_path, parsed[1])
    if isinstance(base_expr, ast.Subscript):
        base_expr = base_expr.value
    if isinstance(base_expr, ast.Name):
        bname = base_expr.id
        if bname in defs and isinstance(defs[bname], ast.ClassDef):
            return cls_path, defs[bname]
        if bname in imported:
            mod, orig = imported[bname]
            sub = index.modules.get(mod)
            if sub is not None and orig:
                res = _resolve_ast_symbol(index, sub, orig)
                if res is not None and isinstance(res[1], ast.ClassDef):
                    return res[0], res[1]
    elif isinstance(base_expr, ast.Attribute) and isinstance(base_expr.value, ast.Name):
        alias = base_expr.value.id
        if alias in imported:
            mod, orig = imported[alias]
            target_mod = f"{mod}.{orig}" if orig else mod
            sub = index.modules.get(target_mod)
            if sub is not None:
                res = _resolve_ast_symbol(index, sub, base_expr.attr)
                if res is not None and isinstance(res[1], ast.ClassDef):
                    return res[0], res[1]
    return None


def _func_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, drop_first: bool) -> _Signature:
    args = fn.args
    pos = list(args.posonlyargs) + list(args.args)
    if drop_first and pos:
        pos = pos[1:]
    n_defaults = len(args.defaults)
    n_req_pos = max(0, len(pos) - n_defaults)
    pos_names = tuple(a.arg for a in pos)
    params = set(pos_names) | {a.arg for a in args.kwonlyargs}
    required = set(pos_names[:n_req_pos])
    for kw_arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if default is None:
            required.add(kw_arg.arg)
    return _Signature(
        frozenset(params),
        frozenset(required),
        pos_names,
        args.vararg is not None,
        args.kwarg is not None,
    )


def _forwards_kwargs_to_super(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if fn.args.kwarg is None:
        return False
    kw_name = fn.args.kwarg.arg
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        has_star_kw = any(
            kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id == kw_name for kw in node.keywords
        )
        if has_star_kw and isinstance(node.func, ast.Attribute) and node.func.attr == "__init__":
            return True
    return False


def _class_signature(
    index: RepoIndex,
    cls_path: Path,
    cls: ast.ClassDef,
    seen: frozenset[tuple[Path, str]] = frozenset(),
) -> _Signature:
    """Resolve ``cls`` construction parameters across ``__init__`` / ``@dataclass`` MRO."""
    key = (cls_path, cls.name)
    if key in seen:
        return _Signature(frozenset(), frozenset(), open_kwargs=True)
    next_seen = seen | {key}

    init_fn = next(
        (n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"),
        None,
    )
    if init_fn is not None:
        sig = _func_signature(init_fn, drop_first=True)
        if sig.open_kwargs and _forwards_kwargs_to_super(init_fn) and cls.bases:
            base_params: set[str] = set(sig.params)
            base_required: set[str] = set(sig.required)
            any_open = False
            resolved_any = False
            for base_expr in cls.bases:
                base = _resolve_base_class(index, cls_path, base_expr)
                if base is None:
                    any_open = True
                    continue
                resolved_any = True
                bsig = _class_signature(index, base[0], base[1], next_seen)
                base_params.update(bsig.params)
                base_required.update(bsig.required - sig.params)
                if bsig.open_kwargs:
                    any_open = True
            if resolved_any and not any_open:
                return _Signature(
                    frozenset(base_params),
                    frozenset(base_required),
                    sig.pos_params,
                    sig.open_args,
                    open_kwargs=False,
                )
        return sig

    if _is_dataclass(cls):
        pos_order: list[str] = []
        params: set[str] = set()
        required: set[str] = set()
        for base_expr in cls.bases:
            base = _resolve_base_class(index, cls_path, base_expr)
            if base is None:
                continue
            bsig = _class_signature(index, base[0], base[1], next_seen)
            for p in bsig.pos_params:
                if p not in params:
                    pos_order.append(p)
            params.update(bsig.params)
            required.update(bsig.required)
        for stmt in cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if _is_classvar(stmt.annotation):
                    continue
                is_init, has_default = _field_call_info(stmt.value)
                fname = stmt.target.id
                if is_init:
                    if fname not in params:
                        pos_order.append(fname)
                    params.add(fname)
                    if has_default:
                        required.discard(fname)
                    else:
                        required.add(fname)
                else:
                    params.discard(fname)
                    required.discard(fname)
                    if fname in pos_order:
                        pos_order.remove(fname)
        return _Signature(frozenset(params), frozenset(required), tuple(pos_order), open_kwargs=False)

    for base_expr in cls.bases:
        base = _resolve_base_class(index, cls_path, base_expr)
        if base is not None:
            return _class_signature(index, base[0], base[1], next_seen)
    return _Signature(frozenset(), frozenset(), open_kwargs=bool(cls.bases))


def _find_class_method(
    index: RepoIndex,
    cls_path: Path,
    cls: ast.ClassDef,
    method_name: str,
    seen: frozenset[tuple[Path, str]] = frozenset(),
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    key = (cls_path, cls.name)
    if key in seen:
        return None
    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == method_name:
            return stmt
    for base_expr in cls.bases:
        base = _resolve_base_class(index, cls_path, base_expr)
        if base is not None:
            hit = _find_class_method(index, base[0], base[1], method_name, seen | {key})
            if hit is not None:
                return hit
    return None


def _resolve_target_signature(index: RepoIndex, dotted: str) -> _Signature | None:
    """Return the extracted ``_Signature`` for a first-party ``_target_`` dotpath, or ``None`` if unresolved."""
    if dotted in index._sig_cache:
        return index._sig_cache[dotted]
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        mod_file = index.modules.get(".".join(parts[:split]))
        if mod_file is None:
            continue
        attr_chain = parts[split:]
        res = _resolve_ast_symbol(index, mod_file, attr_chain[0])
        if res is None:
            index._sig_cache[dotted] = None
            return None
        def_path, node = res
        if len(attr_chain) == 1:
            if isinstance(node, ast.ClassDef):
                sig = _class_signature(index, def_path, node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = _func_signature(node, drop_first=False)
            else:
                sig = _Signature(frozenset(), frozenset(), open_kwargs=True)
            index._sig_cache[dotted] = sig
            return sig
        if len(attr_chain) == 2 and isinstance(node, ast.ClassDef):
            method = _find_class_method(index, def_path, node, attr_chain[1])
            if method is not None:
                sig = _func_signature(method, drop_first=True)
                index._sig_cache[dotted] = sig
                return sig
        index._sig_cache[dotted] = None
        return None
    index._sig_cache[dotted] = None
    return None


def _mapping_entries(node: yaml.MappingNode) -> dict[str, tuple[int, yaml.Node]]:
    """Expand ``<<`` merge keys in a ``MappingNode`` preserving key line numbers."""
    out: dict[str, tuple[int, yaml.Node]] = {}
    for k_node, v_node in node.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value == "<<":
            if isinstance(v_node, yaml.MappingNode):
                for mk, mv in _mapping_entries(v_node).items():
                    out.setdefault(mk, mv)
            elif isinstance(v_node, yaml.SequenceNode):
                for item in v_node.value:
                    if isinstance(item, yaml.MappingNode):
                        for mk, mv in _mapping_entries(item).items():
                            out.setdefault(mk, mv)
    for k_node, v_node in node.value:
        if isinstance(k_node, yaml.ScalarNode) and k_node.value != "<<":
            out[k_node.value] = (k_node.start_mark.line + 1, v_node)
    return out


def _resolve_default_path(index: RepoIndex, recipe_path: Path, item: str) -> Path:
    suffix = item if item.endswith((".yaml", ".yml")) else f"{item}.yaml"
    if suffix.startswith("/"):
        return index.root / "examples" / suffix.lstrip("/")
    return recipe_path.parent / suffix


def _compose_merged_mapping(
    index: RepoIndex,
    path: Path,
    errors: list[str],
    seen: frozenset[Path] = frozenset(),
) -> tuple[dict[str, tuple[int, object]] | None, bool]:
    """Build a merged mapping tree across local/absolute ``defaults:`` chains, failing closed on bad entries."""
    if path in seen:
        errors.append(f"{path.relative_to(index.root).as_posix()}: cyclic defaults: chain")
        return None, False
    docs = index.yaml_docs(path)
    if not docs or not isinstance(docs[0], yaml.MappingNode):
        return None, False
    own_tree = _node_to_tree(docs[0])
    defaults_entry = own_tree.get("defaults")
    if defaults_entry is None:
        return own_tree, False
    dline, dval = defaults_entry
    rel_str = path.relative_to(index.root).as_posix()
    raw_text = index._texts.get(path, "")
    first_line = raw_text.splitlines()[0].strip() if raw_text else ""
    if first_line != "# @package _global_":
        errors.append(
            f"{rel_str}:1: derived recipe using defaults: must begin with '# @package _global_' "
            "(see unirl/config/README.md)"
        )
    if not isinstance(dval, list):
        errors.append(f"{rel_str}:{dline}: defaults: must be a list of string recipe references")
        return own_tree, True
    if dval.count("_self_") > 1:
        errors.append(f"{rel_str}:{dline}: duplicate '_self_' entry in defaults: (rejected by Hydra)")
        return own_tree, True

    merged: dict[str, tuple[int, object]] = {}
    for item in dval:
        if item == "_self_":
            merged = _deep_merge(merged, own_tree)
        elif isinstance(item, str):
            cand = _resolve_default_path(index, path, item)
            if not cand.is_file():
                errors.append(f"{rel_str}:{dline}: defaults: target '{item}' does not resolve to a recipe file")
                continue
            base_tree, _ = _compose_merged_mapping(index, cand, errors, seen | {path})
            if base_tree is not None:
                merged = _deep_merge(merged, base_tree)
        else:
            errors.append(
                f"{rel_str}:{dline}: unsupported non-string defaults: entry {item!r} — "
                "use flat string recipe references (see unirl/config/README.md)"
            )
    if "_self_" not in dval:
        merged = _deep_merge(merged, own_tree)
    return merged, True


def _node_to_tree(node: yaml.Node) -> object:
    if isinstance(node, yaml.MappingNode):
        return {k: (line, _node_to_tree(v)) for k, (line, v) in _mapping_entries(node).items()}
    if isinstance(node, yaml.SequenceNode):
        return [_node_to_tree(it) for it in node.value]
    if isinstance(node, yaml.ScalarNode):
        return node.value
    return None


def _deep_merge(
    base: dict[str, tuple[int, object]],
    override: dict[str, tuple[int, object]],
) -> dict[str, tuple[int, object]]:
    out = dict(base)
    for k, (line, val) in override.items():
        if k in out and isinstance(out[k][1], dict) and isinstance(val, dict):
            out[k] = (line, _deep_merge(out[k][1], val))
        else:
            out[k] = (line, val)
    return out


def _walk_target_trees(
    obj: object,
    key_path: tuple[str, ...] = (),
) -> Iterator[tuple[tuple[str, ...], int, str, dict[str, tuple[int, object]]]]:
    if isinstance(obj, dict):
        tgt = obj.get("_target_")
        if tgt is not None and isinstance(tgt[1], str):
            yield key_path, tgt[0], tgt[1], obj
        for k, (_, v) in obj.items():
            if not k.startswith("_"):
                yield from _walk_target_trees(v, (*key_path, k))
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_target_trees(item, key_path)


def check_recipe_targets(index: RepoIndex) -> tuple[list[str], str]:
    """Verify recipe ``_target_`` symbols, parameter names/required args (incl. merged defaults), and tier rules."""
    index.read_many(index.recipes)
    errors: list[str] = []
    ratchet_seen: set[tuple[str, str, str, str]] = set()
    total_targets = 0

    for path in index.recipes:
        rel = path.relative_to(index.root)
        rel_str = rel.as_posix()
        merged_tree, is_derived = _compose_merged_mapping(index, path, errors)
        if merged_tree is None:
            continue

        for key_path, lineno, dotted, mapping in _walk_target_trees(merged_tree):
            if not any(_matches_prefix(dotted, pkg) for pkg in RECIPE_PACKAGES):
                continue
            total_targets += 1
            sig = _resolve_target_signature(index, dotted)
            if sig is None:
                errors.append(f"{rel_str}:{lineno}: unresolved _target_ '{dotted}'")
            else:
                provided = {k: kl for k, (kl, _) in mapping.items() if k not in _HYDRA_RESERVED}
                block_path = ".".join(key_path)
                if not sig.open_kwargs:
                    for k, kline in sorted(provided.items()):
                        if k not in sig.params:
                            rkey = (rel_str, block_path, dotted, k)
                            if rkey in RECIPE_PARAM_DEBT_RATCHET:
                                ratchet_seen.add(rkey)
                            else:
                                suffix = " (leaked via defaults: merge)" if is_derived else ""
                                errors.append(f"{rel_str}:{kline}: unexpected parameter '{k}' for '{dotted}'{suffix}")
                role_injected = _TRAINER_ROLE_INJECTED.get(key_path, frozenset())
                if rel_str.startswith("examples/unified_model/") and key_path in (
                    ("sync", "ar"),
                    ("sync", "diffusion"),
                ):
                    role_injected = frozenset({"backend"})
                injected = role_injected & sig.params
                for dup in sorted(set(provided) & injected):
                    errors.append(
                        f"{rel_str}:{provided[dup]}: '{dup}' on '{block_path}' collides with "
                        f"trainer-injected argument for '{dotted}' — remove it from the recipe"
                    )
                pos_bound: set[str] = set()
                args_entry = mapping.get("_args_")
                if args_entry is not None:
                    allows_pos = bool(key_path) and key_path[0] in _HYDRA_INSTANTIATE_ROOTS
                    if not allows_pos:
                        errors.append(
                            f"{rel_str}:{args_entry[0]}: _args_ is ignored by keyword-only worker dispatch on "
                            f"'{block_path}' — pass named keyword parameters instead"
                        )
                    elif isinstance(args_entry[1], list):
                        n_args = len(args_entry[1])
                        if not sig.open_args and n_args > len(sig.pos_params):
                            errors.append(
                                f"{rel_str}:{args_entry[0]}: _args_ passes {n_args} positional argument(s), "
                                f"but '{dotted}' accepts at most {len(sig.pos_params)}"
                            )
                        pos_bound = set(sig.pos_params[:n_args])
                missing = sorted(sig.required - set(provided) - pos_bound - injected)
                if missing:
                    errors.append(f"{rel_str}:{lineno}: '{dotted}' missing required parameter(s): {', '.join(missing)}")

            if dotted.startswith("experimental."):
                if rel.parts[0] != "experimental":
                    errors.append(
                        f"{rel_str}:{lineno}: core recipe targets '{dotted}' — the dependency arrow points the other way"
                    )
                elif len(rel.parts) == 2:
                    errors.append(
                        f"{rel_str}:{lineno}: recipe at the experimental/ root targets '{dotted}' — "
                        "a recipe belongs inside one package (experimental/<name>/...)"
                    )
                elif dotted.split(".")[1] != rel.parts[1]:
                    errors.append(
                        f"{rel_str}:{lineno}: recipe under 'experimental/{rel.parts[1]}/' targets sibling '{dotted}' — "
                        "shared code graduates into core"
                    )

    for rel_str, block_path, dotted, bad_key in sorted(RECIPE_PARAM_DEBT_RATCHET - ratchet_seen):
        errors.append(
            f"{rel_str}: recipe parameter debt ({block_path}.{bad_key} on {dotted}) resolved — "
            "remove this entry from RECIPE_PARAM_DEBT_RATCHET in lint/check_guards.py"
        )
    return errors, f"{total_targets} recipe _target_ blocks validated (symbols + signatures)."


# ---------------------------------------------------------------------------
# Guard 2: experimental-boundaries
# ---------------------------------------------------------------------------


def _append_exp_import_err(errors: list[str], rel: Path, lineno: int, module: str, own: str | None) -> None:
    if own is None:
        errors.append(
            f"{rel}:{lineno}: imports {module!r} from top-level experimental/ — "
            "the tier root is not a shared space; code lives inside one package"
        )
    else:
        errors.append(
            f"{rel}:{lineno}: imports {module!r} from a sibling package — "
            "shared code graduates into core, it is not borrowed sideways"
        )


def check_experimental_boundaries(index: RepoIndex) -> tuple[list[str], str]:
    """Enforce core/experimental isolation and additive-only experimental requirements."""
    errors: list[str] = []
    unirl_py = index.py_under("unirl")
    exp_py = index.py_under("experimental")
    index.preload_py(unirl_py + exp_py)

    for path in unirl_py:
        rel = path.relative_to(index.root)
        for lineno, module, _, _, _ in index.imports(path):
            if _matches_prefix(module, "experimental"):
                errors.append(f"{rel}:{lineno}: core imports {module!r} — the arrow points the other way")

    exp_root = index.root / "experimental"
    for path in exp_py:
        rel = path.relative_to(index.root)
        exp_rel = path.relative_to(exp_root)
        own = exp_rel.parts[0] if len(exp_rel.parts) > 1 else None
        for lineno, module, names, _, _ in index.imports(path):
            if module == "experimental":
                if not names:
                    errors.append(
                        f"{rel}:{lineno}: bare 'import experimental' reaches every sibling — "
                        "import your own package or core explicitly"
                    )
                for name in names:
                    if name != own:
                        _append_exp_import_err(errors, rel, lineno, f"experimental.{name}", own)
            elif module.startswith("experimental.") and module.split(".")[1] != own:
                _append_exp_import_err(errors, rel, lineno, module, own)

    if index.exp_requirements:
        core_pkgs = {_normalize_pkg(_REQ_NAME_RE.match(dep).group(1)) for dep in index.pyproject_dep_specs()}
        for req_file in index.exp_requirements:
            rel = req_file.relative_to(index.root)
            for lineno, raw in enumerate(req_file.read_text(encoding="utf-8").splitlines(), 1):
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("-"):
                    errors.append(
                        f"{rel}:{lineno}: {line!r} — pip option/include lines are not allowed; "
                        "declare additive name-based pins only"
                    )
                    continue
                match = _REQ_NAME_RE.match(line)
                rest = line[match.end() :] if match else ""
                if not match or (rest and rest[0] not in " \t@[<>=!~;,"):
                    errors.append(f"{rel}:{lineno}: {line!r} — unparseable requirement; use PEP 508 name-based pins")
                elif _normalize_pkg(match.group(1)) in core_pkgs:
                    errors.append(
                        f"{rel}:{lineno}: {line!r} re-declares a core dependency — "
                        "requirements are additive-only (same-process colocation cannot version-isolate)"
                    )
    return errors, "ok"


# ---------------------------------------------------------------------------
# Guard 3: docstring-lines
# ---------------------------------------------------------------------------


def check_docstring_lines(index: RepoIndex) -> tuple[list[str], str]:
    """Enforce one-line docstrings within the ruff line length across first-party Python files."""
    targets = [
        p
        for p in index.py_files
        if len(p.relative_to(index.root).parts) == 1 or p.relative_to(index.root).parts[0] in DOCSTRING_DIRS
    ]
    index.preload_py(targets)
    errors: list[str] = []
    total = 0
    for path in targets:
        parsed = index.parse(path)
        if parsed is None:
            continue
        source, tree = parsed
        lines = source.splitlines()
        rel = path.relative_to(index.root)
        stack: list[ast.AST] = [tree]
        while stack:
            node = stack.pop()
            stack.extend(_stmt_children(node))
            if not isinstance(node, _DOC_OWNERS) or not node.body:
                continue
            first = node.body[0]
            if not (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                continue
            doc = first.value
            total += 1
            if not doc.value.strip():
                errors.append(f"{rel}:{doc.lineno}: empty docstring — write one line or delete it")
                continue
            span = doc.end_lineno - doc.lineno + 1
            if span > 1:
                errors.append(f"{rel}:{doc.lineno}: docstring spans {span} lines — one line only; {_MOVE_DOCSTRING}")
                continue
            width = len(lines[doc.lineno - 1])
            if width > MAX_DOCSTRING_LINE:
                errors.append(
                    f"{rel}:{doc.lineno}: docstring line is {width} chars (max {MAX_DOCSTRING_LINE}) — "
                    "shorten the summary; detail belongs in the nearest README.md"
                )
    return errors, f"{total} docstrings, all one line."


# ---------------------------------------------------------------------------
# Guard 4: core-dependencies (+ bidirectional debt ratchets)
# ---------------------------------------------------------------------------


def _core_owner(rel: Path) -> str | None:
    parts = rel.parts[1:]  # strip leading 'unirl'
    if parts[:2] == ("models", "types"):
        return "model contracts"
    return parts[0] if parts and parts[0] in CORE_DEPENDENCY_RULES else None


def check_core_dependencies(index: RepoIndex) -> tuple[list[str], str]:
    """Enforce core layer import directions plus self-shrinking ratchets on named coupling debt."""
    unirl_py = index.py_under("unirl")
    index.preload_py(unirl_py)
    errors: list[str] = []
    ratchet_seen: dict[tuple[str, str], set[str]] = {key: set() for key in DEPENDENCY_DEBT_RATCHETS}

    for path in unirl_py:
        rel = path.relative_to(index.root)
        owner = _core_owner(rel)
        if owner is None:
            continue
        rel_str = rel.as_posix()
        forbidden, allowed = CORE_DEPENDENCY_RULES[owner]
        for lineno, module, names, is_bare_import, in_tc in index.imports(path):
            if in_tc:
                continue
            if is_bare_import and _matches_prefix(module, "unirl"):
                errors.append(
                    f"{rel_str}:{lineno}: {owner} imports the bare 'unirl' namespace, "
                    "which reaches every loaded sibling; use `from ... import ...` or alias a dotted import with `as`"
                )
                continue
            dotted_targets = [module] if not names else [module if n == "*" else f"{module}.{n}" for n in names]
            for target in dotted_targets:
                if target == "unirl":
                    errors.append(
                        f"{rel_str}:{lineno}: {owner} imports the bare 'unirl' namespace, "
                        "which reaches every loaded sibling; import a specific submodule explicitly"
                    )
                    continue
                if any(_matches_prefix(target, prefix) for prefix in allowed):
                    continue
                if any(_matches_prefix(target, prefix) for prefix in forbidden):
                    errors.append(
                        f"{rel_str}:{lineno}: {owner} imports {target!r}; "
                        "depend on a lower-level contract/mechanism or move the integration to its owner"
                    )
                    continue
                for (r_owner, r_prefix), (guidance, frozen) in DEPENDENCY_DEBT_RATCHETS.items():
                    if owner == r_owner and _matches_prefix(target, r_prefix):
                        allowed_sub = frozen.get(rel_str)
                        if allowed_sub is not None and _matches_prefix(target, allowed_sub):
                            ratchet_seen[(r_owner, r_prefix)].add(rel_str)
                        else:
                            errors.append(f"{rel_str}:{lineno}: new coupling debt ({owner} -> {target!r}); {guidance}")

    for key, (_, frozen) in DEPENDENCY_DEBT_RATCHETS.items():
        for rel_str in sorted(set(frozen) - ratchet_seen[key]):
            errors.append(
                f"{rel_str}: coupling debt ({key[0]} -> {key[1]}) resolved — "
                "remove this path from DEPENDENCY_DEBT_RATCHETS in lint/check_guards.py"
            )
    return errors, "ok"


# ---------------------------------------------------------------------------
# Guard 5: dep-floors
# ---------------------------------------------------------------------------


def _extract_floors(spec: str) -> list[str]:
    return _FLOOR_RE.findall(spec)


def _version_key(ver: str) -> tuple[int, ...]:
    nums = [int(p) for p in re.findall(r"\d+", ver)]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def check_dep_floors(index: RepoIndex) -> tuple[list[str], str]:
    """Verify requirements.txt dependency floors match the effective floor of pyproject.toml's install profile."""
    req_path = index.root / "requirements.txt"
    if not req_path.is_file():
        return [], "skipped (no requirements.txt)"

    declared: dict[str, set[str]] = {}
    for raw in index.pyproject_dep_specs(extras=_REQUIREMENTS_PROFILE_EXTRAS, include_overrides=False):
        spec = raw.split(";", 1)[0].strip()
        match = _REQ_NAME_RE.match(spec)
        if not match:
            continue
        pkg = _normalize_pkg(match.group(1))
        declared.setdefault(pkg, set()).update(_extract_floors(spec[match.end() :]))

    errors: list[str] = []
    checked = 0
    for lineno, raw in enumerate(req_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _REQ_NAME_RE.match(line)
        if not match:
            continue
        pkg = _normalize_pkg(match.group(1))
        req_floors = _extract_floors(line[match.end() :])
        floor = max(req_floors, key=_version_key) if req_floors else None
        checked += 1
        if pkg not in declared:
            errors.append(
                f"requirements.txt:{lineno}: {pkg!r} is missing from pyproject.toml's aligned profile "
                f"(base + {', '.join(_REQUIREMENTS_PROFILE_EXTRAS)})"
            )
        elif declared[pkg]:
            effective = max(declared[pkg], key=_version_key)
            if floor is None or _version_key(floor) != _version_key(effective):
                got = "unbounded" if floor is None else repr(floor)
                errors.append(
                    f"requirements.txt:{lineno}: {pkg!r} floor {got} disagrees with effective pyproject.toml floor "
                    f"{effective!r} — align both files so installs and API assumptions match"
                )
        elif floor is not None:
            errors.append(
                f"requirements.txt:{lineno}: {pkg!r} declares floor {floor!r} while pyproject.toml is unbounded — "
                "align both files so installs and API assumptions match"
            )
    return errors, f"{checked} requirements.txt floors align with pyproject.toml."


# ---------------------------------------------------------------------------
# Guard 6: hot-path-hygiene (allocator/GC/sync + loop/comprehension host-sync)
# ---------------------------------------------------------------------------


def _walk_hot_path_calls(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Yield ``(lineno, kind)`` for forbidden allocator/GC/sync and loop/comprehension host-sync calls."""
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, in_loop = stack.pop()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # First generator's iter runs once outside the loop; everything else runs per iteration.
            if node.generators:
                stack.append((node.generators[0].iter, in_loop))
                for if_expr in node.generators[0].ifs:
                    stack.append((if_expr, True))
                for gen in node.generators[1:]:
                    stack.append((gen.iter, True))
                    for if_expr in gen.ifs:
                        stack.append((if_expr, True))
            if isinstance(node, ast.DictComp):
                stack.append((node.key, True))
                stack.append((node.value, True))
            else:
                stack.append((node.elt, True))
            continue

        if isinstance(node, (ast.For, ast.AsyncFor)):
            # Iterable and else clause execute once in the enclosing loop context; only body repeats.
            stack.append((node.iter, in_loop))
            for stmt in node.orelse:
                stack.append((stmt, in_loop))
            stack.append((node.target, True))
            for stmt in node.body:
                stack.append((stmt, True))
            continue
        if isinstance(node, ast.While):
            for stmt in node.orelse:
                stack.append((stmt, in_loop))
            stack.append((node.test, True))
            for stmt in node.body:
                stack.append((stmt, True))
            continue

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "empty_cache":
                yield node.lineno, "empty_cache"
            elif attr == "collect" and isinstance(node.func.value, ast.Name) and node.func.value.id == "gc":
                yield node.lineno, "gc.collect"
            elif (
                attr == "synchronize" and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "cuda"
            ):
                yield node.lineno, "cuda.synchronize"
            elif in_loop and attr in HOT_PATH_LOOP_SYNC_METHODS:
                yield node.lineno, f"loop:{attr}"
        for child in ast.iter_child_nodes(node):
            stack.append((child, in_loop))


def check_hot_path_hygiene(index: RepoIndex) -> tuple[list[str], str]:
    """Block allocator/GC/sync calls and loop/comprehension host-syncs in pure compute layers (algorithms, sde)."""
    targets = [
        p
        for p in index.py_under("unirl")
        if p.relative_to(index.root).as_posix().startswith(HOT_PATH_PURE_COMPUTE_DIRS)
    ]
    index.preload_py(targets)
    errors: list[str] = []
    counts: Counter[tuple[str, str]] = Counter()
    sites: dict[tuple[str, str], list[int]] = {}
    alloc_guidance = (
        "keep empty_cache/gc.collect/cuda.synchronize at lifecycle boundaries "
        "(train/backend/, rollout/engine/, distributed/), not in algorithms/ or sde/ "
        "(see hot-path-and-backend-changes/SKILL.md)"
    )
    sync_guidance = (
        "avoid host-device sync (.item()/.cpu()/.tolist()/.numpy()) inside compute loops/comprehensions; "
        "accumulate on GPU and transfer once at the step boundary (see hot-path-and-backend-changes/SKILL.md)"
    )

    for path in targets:
        parsed = index.parse(path)
        if parsed is None:
            continue
        rel_str = path.relative_to(index.root).as_posix()
        for lineno, kind in _walk_hot_path_calls(parsed[1]):
            key = (rel_str, kind)
            counts[key] += 1
            sites.setdefault(key, []).append(lineno)

    for key, count in sorted(counts.items()):
        rel_str, kind = key
        limit = HOT_PATH_DEBT_RATCHET.get(key, 0)
        if count > limit:
            guidance = sync_guidance if kind.startswith("loop:") else alloc_guidance
            lines_str = ", ".join(str(ln) for ln in sorted(sites[key]))
            if limit == 0:
                errors.append(f"{rel_str}:{lines_str}: forbidden {kind} in pure compute layer — {guidance}")
            else:
                errors.append(f"{rel_str}:{lines_str}: {kind} count grew ({count} > frozen {limit}) — {guidance}")

    for key, limit in sorted(HOT_PATH_DEBT_RATCHET.items()):
        actual = counts.get(key, 0)
        if actual < limit:
            rel_str, kind = key
            action = "remove" if actual == 0 else f"lower limit from {limit} to {actual} in"
            errors.append(
                f"{rel_str}: hot-path debt ({kind}) shrank — {action} HOT_PATH_DEBT_RATCHET in lint/check_guards.py"
            )
    return errors, "ok"


# ---------------------------------------------------------------------------
# Guard 7: canonical-naming (single name per concept across Python & untargeted YAML)
# ---------------------------------------------------------------------------


def _walk_untargeted_yaml_keys(node: yaml.Node) -> Iterator[tuple[int, str]]:
    """Yield ``(lineno, key)`` for non-wire YAML keys outside ``_target_`` mappings."""
    if isinstance(node, yaml.MappingNode):
        entries = _mapping_entries(node)
        if "_target_" in entries:
            return
        for key, (lineno, v_node) in entries.items():
            if key in WIRE_BAG_KEYS:
                continue
            if not key.startswith("_"):
                yield lineno, key
            yield from _walk_untargeted_yaml_keys(v_node)
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            yield from _walk_untargeted_yaml_keys(item)


def check_canonical_naming(index: RepoIndex) -> tuple[list[str], str]:
    """Enforce one canonical name per config concept across Python configs and untargeted recipe keys."""
    errors: list[str] = []
    ratchet_seen: dict[str, set[str]] = {syn: set() for syn in CANONICAL_VOCABULARY}

    py_targets = index.py_under("unirl", "experimental")
    index.preload_py(py_targets)
    for path in py_targets:
        rel_str = path.relative_to(index.root).as_posix()
        if rel_str in CANONICAL_NAME_SKIP_FILES:
            continue
        parsed = index.parse(path)
        if parsed is None:
            continue
        for node in ast.walk(parsed[1]):
            if not isinstance(node, ast.ClassDef):
                continue
            checked_names: list[tuple[int, str, str]] = []
            if _is_dataclass(node):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        if not _is_classvar(stmt.annotation):
                            checked_names.append((stmt.lineno, stmt.target.id, "dataclass field"))
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "__init__":
                    pos = list(stmt.args.posonlyargs) + list(stmt.args.args)
                    for arg in pos[1:] + list(stmt.args.kwonlyargs):
                        checked_names.append((arg.lineno, arg.arg, "__init__ parameter"))
            for lineno, name, kind in checked_names:
                if name not in CANONICAL_VOCABULARY:
                    continue
                canonical, frozen = CANONICAL_VOCABULARY[name]
                if rel_str in frozen:
                    ratchet_seen[name].add(rel_str)
                else:
                    errors.append(
                        f"{rel_str}:{lineno}: non-canonical {kind} '{name}' — "
                        f"use canonical name '{canonical}' (see CANONICAL_VOCABULARY in lint/check_guards.py)"
                    )

    index.read_many(index.recipes)
    for path in index.recipes:
        rel_str = path.relative_to(index.root).as_posix()
        if rel_str.startswith("unirl/"):
            continue
        for doc in index.yaml_docs(path):
            for lineno, key in _walk_untargeted_yaml_keys(doc):
                if key not in CANONICAL_VOCABULARY:
                    continue
                canonical, frozen = CANONICAL_VOCABULARY[key]
                if rel_str in frozen:
                    ratchet_seen[key].add(rel_str)
                else:
                    errors.append(
                        f"{rel_str}:{lineno}: non-canonical top-level recipe key '{key}' — "
                        f"use canonical name '{canonical}' (see CANONICAL_VOCABULARY in lint/check_guards.py)"
                    )

    for syn, (_, frozen) in CANONICAL_VOCABULARY.items():
        for rel_str in sorted(frozen - ratchet_seen[syn]):
            errors.append(
                f"{rel_str}: legacy synonym '{syn}' removed — "
                "delete this path from CANONICAL_VOCABULARY in lint/check_guards.py"
            )
    return errors, f"{len(CANONICAL_VOCABULARY)} banned synonyms checked across Python configs and untargeted recipes."


# ---------------------------------------------------------------------------
# Guard 8: patch-delete-when (upstream rollout patches carry DELETE-WHEN rows)
# ---------------------------------------------------------------------------


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _parse_delete_when_table(readme_text: str) -> dict[str, str]:
    """Extract ``{backticked_name: delete_when_cell}`` from Markdown tables having a ``DELETE-WHEN`` column."""
    entries: dict[str, str] = {}
    lines = readme_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and "DELETE-WHEN" in line.upper():
            headers = [c.upper() for c in _split_md_row(line)]
            dw_idx = next((idx for idx, h in enumerate(headers) if "DELETE-WHEN" in h), None)
            if dw_idx is not None and i + 1 < len(lines) and set(lines[i + 1].strip()) <= {"|", "-", ":", " "}:
                i += 2
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = _split_md_row(lines[i])
                    if len(cells) > dw_idx:
                        dw_val = cells[dw_idx].strip()
                        for token in _BACKTICK_RE.findall(cells[0]):
                            entries[token] = dw_val
                            if token.endswith(".py"):
                                entries[token[:-3]] = dw_val
                    i += 1
                continue
        i += 1
    return entries


def _inventory_patch_entries(index: RepoIndex, pdir: Path) -> list[tuple[str, str]]:
    """Return ``(entry_name, location_label)`` for every patch module and installed patch function in ``pdir``."""
    rel_dir = pdir.relative_to(index.root).as_posix()
    pkg_prefix = rel_dir.replace("/", ".") + "."
    found: dict[str, str] = {}
    for py_file in sorted(pdir.glob("*.py")):
        fname = py_file.name
        stem = py_file.stem
        if fname.startswith(("patch_", "compat_")):
            found[stem] = f"{rel_dir}/{fname}"
        if fname in ("runtime.py", "hijack.py"):
            parsed = index.parse(py_file)
            if parsed is None:
                continue
            for node in parsed[1].body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith(("patch_", "install_", "wrap_")):
                    # Skip top-level orchestrator wrappers in hijack.py that delegate to module patches.
                    if fname == "hijack.py" and node.name in ("patch_fastvideo", "patch_worker_runtime"):
                        continue
                    found[node.name] = f"{rel_dir}/{fname}:{node.lineno}"
            if fname == "hijack.py":
                for lineno, module, _, _, _ in index.imports(py_file):
                    if module.startswith(pkg_prefix):
                        sub = module[len(pkg_prefix) :].split(".", 1)[0]
                        if sub not in ("compat", "io_struct", "hijack"):
                            found.setdefault(sub, f"{rel_dir}/{sub}.py (imported at hijack.py:{lineno})")
    plugin_file = pdir.parent / "plugin.py"
    if plugin_file.is_file():
        parsed = index.parse(plugin_file)
        if parsed is not None:
            plugin_rel = plugin_file.relative_to(index.root).as_posix()
            for node in parsed[1].body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith(("patch_", "register_")):
                    if node.name == "register_unirl_runtime":
                        continue
                    found[node.name] = f"{plugin_rel}:{node.lineno}"
    return sorted(found.items())


def check_patch_delete_when(index: RepoIndex) -> tuple[list[str], str]:
    """Require every rollout engine upstream patch module/function to document a non-empty DELETE-WHEN row."""
    if not index.patch_dirs:
        return [], "skipped (no patch directories)"

    errors: list[str] = []
    ratchet_seen: set[tuple[str, str]] = set()
    checked = 0

    for pdir in index.patch_dirs:
        rel_dir = pdir.relative_to(index.root).as_posix()
        readme = pdir / "README.md"
        entries = _parse_delete_when_table(readme.read_text(encoding="utf-8")) if readme.is_file() else {}
        patch_items = _inventory_patch_entries(index, pdir)
        if not patch_items and not entries:
            errors.append(
                f"{rel_dir}: missing README.md with a DELETE-WHEN table (see hot-path-and-backend-changes/SKILL.md)"
            )
            continue
        for name, loc in patch_items:
            checked += 1
            dw = entries.get(name) or entries.get(f"{name}.py")
            if dw:
                continue
            rkey = (rel_dir, name)
            if rkey in PATCH_DELETE_WHEN_DEBT_RATCHET:
                ratchet_seen.add(rkey)
            else:
                errors.append(f"{loc}: '{name}' missing non-empty DELETE-WHEN row in {rel_dir}/README.md")

    for rel_dir, name in sorted(PATCH_DELETE_WHEN_DEBT_RATCHET - ratchet_seen):
        errors.append(
            f"{rel_dir} ({name}): DELETE-WHEN row added or patch removed — "
            "delete this entry from PATCH_DELETE_WHEN_DEBT_RATCHET in lint/check_guards.py"
        )
    return errors, f"{checked} upstream patch entry points checked for DELETE-WHEN rows."


# ---------------------------------------------------------------------------
# Guard 9: readmes (casing, local links/assets/anchors, repo paths, no TODOs)
# ---------------------------------------------------------------------------


def _is_vendored_readme(rel_path: str) -> bool:
    parts = rel_path.split("/")
    return (
        parts[0] in _VENDORED_TOP
        or bool(_VENDORED_PARTS.intersection(parts))
        or bool(_BENCHMARK_DATA_RE.match(rel_path))
    )


def _scan_git_inventory(root: Path) -> tuple[set[str], set[str], list[Path]]:
    """Inventory git-tracked files, directories (including repo root ``.``), and first-party READMEs."""
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "--cached", "-z"])
    files: set[str] = set()
    dirs: set[str] = {"."}
    readmes: set[Path] = set()
    for entry in raw.decode("utf-8").split("\0"):
        if not entry:
            continue
        full = root / entry
        if not full.exists():
            continue
        parent = posixpath.dirname(entry)
        while parent:
            dirs.add(parent)
            parent = posixpath.dirname(parent)
        if full.is_dir():
            dirs.add(entry)
            continue
        files.add(entry)
        if not _is_vendored_readme(entry) and (
            posixpath.basename(entry).lower() == "readme.md" or entry == "INSTALL.md"
        ):
            readmes.add(full)
    return files, dirs, sorted(readmes)


def _github_slug(visible_text: str) -> str:
    text = visible_text.strip().lower()
    text = "".join(ch for ch in text if unicodedata.category(ch) in _SLUG_CATS or ch in (" ", "-", "_"))
    return text.replace(" ", "-")


def _inline_visible_text(tokens: list[Token]) -> str:
    out: list[str] = []
    for tok in tokens:
        if tok.type in ("text", "code_inline"):
            out.append(tok.content)
        elif tok.type in ("softbreak", "hardbreak"):
            out.append(" ")
    return "".join(out)


def _extract_anchors(tokens: list[Token]) -> set[str]:
    anchors: set[str] = set()
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        inline = tokens[i + 1]
        base = _github_slug(_inline_visible_text(inline.children or []))
        if not base:
            continue
        candidate = base
        n = 0
        while candidate in anchors:
            n += 1
            candidate = f"{base}-{n}"
        anchors.add(candidate)
    return anchors


class _HTMLRefParser(HTMLParser):
    """Capture ``src`` and ``href`` attributes from HTML fragments."""

    def __init__(self, base_line: int) -> None:
        super().__init__()
        self._base_line = base_line
        self.refs: list[tuple[int, str, bool]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lineno = self._base_line + self.getpos()[0] - 1
        is_img_tag = tag == "img"
        for k, v in attrs:
            if k == "src":
                self.refs.append((lineno, (v or "").strip(), True))
            elif k == "href" and v:
                self.refs.append((lineno, v.strip(), is_img_tag))


def _has_placeholder(token: str) -> bool:
    return any(ch in token for ch in _PLACEHOLDER_CHARS)


def _split_colon_qualifier(tok: str) -> str:
    if ":" not in tok:
        return tok
    head = tok.partition(":")[0]
    ext = posixpath.splitext(head)[1]
    return head if ext and ext[1:].isalnum() and not _has_placeholder(head) else tok


def _is_git_ignored(root: Path, rel_path: str) -> bool:
    proc = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "--", rel_path], check=False)
    if proc.returncode not in (0, 1):
        proc.check_returncode()
    return proc.returncode == 0


def _check_local_ref(
    root: Path,
    rel: str,
    lineno: int,
    raw: str,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    errors: list[str],
    *,
    require_file: bool = False,
) -> None:
    if not raw:
        if require_file:
            errors.append(f"{rel}:{lineno}: empty image/asset source")
        return
    if _EXTERNAL_URL_RE.match(raw):
        return
    try:
        parsed = urlsplit(raw)
    except ValueError:
        errors.append(f"{rel}:{lineno}: malformed link ({raw})")
        return
    path_part = unquote(parsed.path)
    anchor = unquote(parsed.fragment)
    trailing_slash = path_part.endswith("/")
    if not path_part:
        target = rel
    elif path_part.startswith("/"):
        target = posixpath.normpath(path_part.lstrip("/"))
    else:
        target = posixpath.normpath(posixpath.join(fdir, path_part))
    if target.startswith("../"):
        errors.append(f"{rel}:{lineno}: broken link ({raw}) -> {target!r} escapes repo root")
        return
    if require_file:
        if trailing_slash or target not in files:
            errors.append(f"{rel}:{lineno}: broken image/asset ({raw}) -> {target!r} is not a tracked file")
            return
    elif trailing_slash:
        if target not in dirs:
            errors.append(f"{rel}:{lineno}: broken directory link ({raw}) -> {target!r} is not a tracked directory")
            return
    elif target not in files and target not in dirs:
        errors.append(f"{rel}:{lineno}: broken link ({raw}) -> {target!r} does not exist; update or remove it")
        return
    if anchor and target.lower().endswith(".md") and target in files:
        if target not in anchors_by_file:
            anchors_by_file[target] = _extract_anchors(_MD.parse((root / target).read_text(encoding="utf-8")))
        if anchor not in anchors_by_file[target]:
            errors.append(
                f"{rel}:{lineno}: broken anchor ({raw}) -> '#{anchor}' not found in {target}; "
                "update the anchor to match an existing heading"
            )


def _check_html(
    root: Path,
    fragment: str,
    rel: str,
    base_line: int,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    errors: list[str],
) -> None:
    parser = _HTMLRefParser(base_line)
    parser.feed(fragment)
    parser.close()
    for lineno, dest, is_img in parser.refs:
        _check_local_ref(root, rel, lineno, dest, fdir, files, dirs, anchors_by_file, errors, require_file=is_img)


def _check_code_inline(
    root: Path,
    raw_tok: str,
    rel: str,
    lineno: int,
    files: set[str],
    dirs: set[str],
    errors: list[str],
) -> None:
    stripped = raw_tok.strip()
    cand_raw = _split_colon_qualifier(stripped).partition("#")[0]
    trailing_slash = cand_raw.endswith("/")
    cand = cand_raw.rstrip("/")
    base = posixpath.basename(cand)
    if base.lower() == "readme.md" and base != "README.md":
        errors.append(f"{rel}:{lineno}: non-canonical README reference `{stripped}` — use 'README.md'")
        return
    if _has_placeholder(cand):
        return
    had_dot_slash = cand.startswith("./")
    unprefixed = cand
    while unprefixed.startswith("./"):
        unprefixed = unprefixed[2:]
    is_committed = (
        unprefixed in _COMMITTED_ROOT_DIRS
        or unprefixed.startswith(_COMMITTED_ROOTS)
        or (had_dot_slash and "/" not in unprefixed and bool(posixpath.splitext(unprefixed)[1]))
    )
    is_dataset_file = unprefixed.startswith("datasets/") and unprefixed.endswith(_COMMITTED_DATASET_EXTS)
    if not (is_committed or is_dataset_file):
        return
    norm = posixpath.normpath(unprefixed)
    if norm.startswith("../"):
        errors.append(f"{rel}:{lineno}: stale repo path `{stripped}` — escapes repository root")
        return
    if trailing_slash:
        if norm not in dirs and not (is_dataset_file and _is_git_ignored(root, norm)):
            errors.append(
                f"{rel}:{lineno}: stale repo directory `{stripped}` — not a tracked directory; "
                "update to the current path or remove the reference"
            )
    elif norm not in files and norm not in dirs:
        if is_dataset_file and _is_git_ignored(root, norm):
            return
        errors.append(
            f"{rel}:{lineno}: stale repo path `{stripped}` — file/directory does not exist; "
            "update to the current path or remove the reference"
        )


def _walk_inline(
    root: Path,
    children: list[Token],
    rel: str,
    base_line: int,
    fdir: str,
    files: set[str],
    dirs: set[str],
    anchors_by_file: dict[str, set[str]],
    seen_hrefs: set[str],
    errors: list[str],
) -> None:
    cur_line = base_line
    html_buf: list[str] = []
    html_start = base_line
    for tok in children:
        if tok.type in ("softbreak", "hardbreak"):
            cur_line += 1
            if html_buf:
                html_buf.append("\n")
            continue
        if tok.type == "link_open":
            href = tok.attrGet("href")
            if href:
                seen_hrefs.add(href)
                _check_local_ref(root, rel, cur_line, href, fdir, files, dirs, anchors_by_file, errors)
        elif tok.type == "image":
            src = (tok.attrGet("src") or "").strip()
            seen_hrefs.add(src)
            _check_local_ref(root, rel, cur_line, src, fdir, files, dirs, anchors_by_file, errors, require_file=True)
            for child in tok.children or ():
                if child.type == "code_inline":
                    _check_code_inline(root, child.content, rel, cur_line, files, dirs, errors)
        elif tok.type == "html_inline":
            if not html_buf:
                html_start = cur_line
            html_buf.append(tok.content)
            cur_line += tok.content.count("\n")
        elif tok.type == "code_inline":
            _check_code_inline(root, tok.content, rel, cur_line, files, dirs, errors)
    if html_buf:
        _check_html(root, "".join(html_buf), rel, html_start, fdir, files, dirs, anchors_by_file, errors)


def check_readmes(index: RepoIndex) -> tuple[list[str], str]:
    """Validate first-party README casing, local links/assets/anchors, repo paths, and TODO absence."""
    if not (index.root / ".git").exists():
        return [], "skipped (no .git directory)"
    files, dirs, readmes = _scan_git_inventory(index.root)
    raw_texts = index.read_many(readmes)
    texts = {p.relative_to(index.root).as_posix(): raw_texts[p] for p in readmes if p in raw_texts}
    parsed: dict[str, tuple[list[Token], dict]] = {}
    for rel, txt in texts.items():
        env: dict = {}
        parsed[rel] = (_MD.parse(txt, env), env)
    anchors_by_file = {rel: _extract_anchors(toks) for rel, (toks, _) in parsed.items()}
    errors: list[str] = []

    for rel, text in texts.items():
        name = posixpath.basename(rel)
        if name != "README.md" and rel != "INSTALL.md":
            errors.append(
                f"{rel}:1: non-canonical filename {name!r} — rename to 'README.md' with `git mv` and update links"
            )
        fdir = posixpath.dirname(rel)
        for lineno, line in enumerate(text.splitlines(), 1):
            if _TODO_RE.search(line):
                errors.append(
                    f"{rel}:{lineno}: TODO/FIXME/XXX marker in README — resolve or remove ({_README_GUIDE_HINT})"
                )
        tokens, env = parsed[rel]
        defined_refs: dict[str, dict] = env.get("references", {})
        seen_hrefs: set[str] = set()
        for tok in tokens:
            base_line = tok.map[0] + 1 if tok.map else 1
            if tok.type in ("fence", "code_block"):
                offset = base_line + (1 if tok.type == "fence" else 0)
                for idx, code_line in enumerate(tok.content.splitlines()):
                    for m in _YAML_RE.finditer(code_line):
                        raw_yaml = m.group(1)
                        ypath = posixpath.normpath(raw_yaml)
                        if not _has_placeholder(ypath) and (raw_yaml.endswith("/") or ypath not in files):
                            errors.append(f"{rel}:{offset + idx}: missing recipe `{raw_yaml}` in code block")
            elif tok.type == "html_block":
                _check_html(index.root, tok.content, rel, base_line, fdir, files, dirs, anchors_by_file, errors)
            elif tok.type == "inline" and tok.children:
                visible = _inline_visible_text(tok.children)
                if _TODO_RE.search(visible) and not _TODO_RE.search(tok.content):
                    errors.append(
                        f"{rel}:{base_line}: TODO/FIXME/XXX marker in README — resolve or remove ({_README_GUIDE_HINT})"
                    )
                _walk_inline(
                    index.root, tok.children, rel, base_line, fdir, files, dirs, anchors_by_file, seen_hrefs, errors
                )
        for ref_info in defined_refs.values():
            href = ref_info["href"]
            if href and href not in seen_hrefs:
                _check_local_ref(
                    index.root, rel, ref_info["map"][0] + 1, href, fdir, files, dirs, anchors_by_file, errors
                )

    return sorted(errors), f"{len(texts)} READMEs checked, all links/assets/anchors/paths valid."


GUARDS: dict[str, Callable[[RepoIndex], tuple[list[str], str]]] = {
    "recipe-targets": check_recipe_targets,
    "experimental-boundaries": check_experimental_boundaries,
    "docstring-lines": check_docstring_lines,
    "core-dependencies": check_core_dependencies,
    "dep-floors": check_dep_floors,
    "hot-path-hygiene": check_hot_path_hygiene,
    "canonical-naming": check_canonical_naming,
    "patch-delete-when": check_patch_delete_when,
    "readmes": check_readmes,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UniRL static AST, YAML, and README guards in a single pass.")
    parser.add_argument("--only", help="Comma-separated guard names to run.")
    parser.add_argument("--list", action="store_true", help="List available guard names and exit.")
    args = parser.parse_args(argv)

    if args.list:
        for name in GUARDS:
            print(name)
        return 0

    selected = list(GUARDS) if not args.only else [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [name for name in selected if name not in GUARDS]
    if unknown:
        print(f"check-guards: unknown guard(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    index = RepoIndex(ROOT)
    failed = False
    for name in selected:
        errors, summary = GUARDS[name](index)
        if errors:
            failed = True
            print(f"{name}: FAILED ({len(errors)} violation(s))", file=sys.stderr)
            for err in errors:
                print(f"  {err}", file=sys.stderr)
        else:
            print(f"{name}: {summary}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
