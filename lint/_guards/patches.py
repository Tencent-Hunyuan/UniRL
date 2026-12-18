"""Static guard: require rollout engine upstream patches to carry non-empty ``DELETE-WHEN`` rows."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from _guards.index import RepoIndex

_BACKTICK_RE = re.compile(r"`([^`]+)`")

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


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _parse_delete_when_table(readme_text: str) -> dict[str, str]:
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
            "delete this entry from PATCH_DELETE_WHEN_DEBT_RATCHET in lint/_guards/patches.py"
        )
    return errors, f"{checked} upstream patch entry points checked for DELETE-WHEN rows."
