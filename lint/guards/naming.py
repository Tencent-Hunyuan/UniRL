"""Static guards: canonical config vocabulary and unprefixed repo-local tooling module paths."""

from __future__ import annotations

import ast
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import yaml

from guards.index import TOOLING_DIRS, RepoIndex, is_classvar, is_dataclass, mapping_entries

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


def _walk_untargeted_yaml_keys(node: yaml.Node) -> Iterator[tuple[int, str]]:
    if isinstance(node, yaml.MappingNode):
        entries = mapping_entries(node)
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
            if is_dataclass(node):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        if not is_classvar(stmt.annotation):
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
                        f"use canonical name '{canonical}' (see CANONICAL_VOCABULARY in lint/guards/naming.py)"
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
                        f"use canonical name '{canonical}' (see CANONICAL_VOCABULARY in lint/guards/naming.py)"
                    )

    for syn, (_, frozen) in CANONICAL_VOCABULARY.items():
        for rel_str in sorted(frozen - ratchet_seen[syn]):
            errors.append(
                f"{rel_str}: legacy synonym '{syn}' removed — "
                "delete this path from CANONICAL_VOCABULARY in lint/guards/naming.py"
            )
    return errors, f"{len(CANONICAL_VOCABULARY)} banned synonyms checked across Python configs and untargeted recipes."


def _git_ignored(root: Path, rel_paths: list[str]) -> tuple[set[str], str | None]:
    if not rel_paths or not (root / ".git").exists():
        return set(), None
    proc = subprocess.run(
        ["git", "check-ignore", "-z", "--stdin"],
        cwd=root,
        input=b"\0".join(os.fsencode(p) for p in rel_paths),
        capture_output=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        return set(), f"git check-ignore failed (exit {proc.returncode}): {detail}"
    return {os.fsdecode(p) for p in proc.stdout.split(b"\0") if p}, None


def check_tooling_naming(index: RepoIndex) -> tuple[list[str], str]:
    """Reject leading-underscore packages, directories, and non-dunder modules in repo-local tooling."""
    tooling_dirs = index.dirs_under(*TOOLING_DIRS)
    tooling_py = index.py_under(*TOOLING_DIRS)
    candidates: list[tuple[str, str]] = []
    for directory in tooling_dirs:
        if directory.name.startswith("_"):
            candidates.append((directory.relative_to(index.root).as_posix(), "directory"))
    for path in tooling_py:
        stem = path.stem
        is_dunder = len(stem) > 4 and stem.startswith("__") and stem.endswith("__")
        if stem.startswith("_") and not is_dunder:
            candidates.append((path.relative_to(index.root).as_posix(), "module"))
    ignored, git_err = _git_ignored(index.root, [rel for rel, _ in candidates])
    if git_err is not None:
        return [git_err], "failed"
    errors = [
        f"{rel}: private-prefixed {kind} in repo-local tooling — "
        "keep unpackaged tooling unprefixed (R-PRIVATIZE applies only to packaged unirl/)"
        for rel, kind in candidates
        if rel not in ignored
    ]
    return (
        errors,
        f"{len(tooling_dirs)} dirs and {len(tooling_py)} modules checked across {', '.join(TOOLING_DIRS)}.",
    )
