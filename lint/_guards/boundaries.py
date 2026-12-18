"""Static guards: core/experimental dependency directions, dependency floors, and docstring line limits."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from _guards.index import (
    DOCSTRING_DIRS,
    REQ_NAME_RE,
    RepoIndex,
    matches_prefix,
    normalize_pkg,
    stmt_children,
)

MAX_DOCSTRING_LINE = 120  # matches [tool.ruff] line-length
_FLOOR_RE = re.compile(r"(?:>=|==)\s*([0-9][0-9A-Za-z.]*)")
_DOC_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
# Documented pyproject.toml extras that requirements.txt aligns with (see requirements.txt header).
_REQUIREMENTS_PROFILE_EXTRAS = ("train", "infer", "eval", "sglang")

_MOVE_DOCSTRING = (
    "move upstream-divergence records, numerical constraints, and implementer contracts to the nearest README.md; "
    "keep runtime-only facts (shapes, dtypes, ranges) — in the one line as ``[B, C, H, W]``, or as a trailing "
    "# annotation"
)

_UPWARD = (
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
    "config": (_UPWARD, ()),
    "data": (_UPWARD, ("unirl.data",)),
    "sde": (_UPWARD, ()),
    "types": (_UPWARD, ()),
    "utils": (_UPWARD, ()),
    "model contracts": (_UPWARD, ("unirl.models.types",)),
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
            if matches_prefix(module, "experimental"):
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
        core_pkgs = {normalize_pkg(REQ_NAME_RE.match(dep).group(1)) for dep in index.pyproject_dep_specs()}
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
                match = REQ_NAME_RE.match(line)
                rest = line[match.end() :] if match else ""
                if not match or (rest and rest[0] not in " \t@[<>=!~;,"):
                    errors.append(f"{rel}:{lineno}: {line!r} — unparseable requirement; use PEP 508 name-based pins")
                elif normalize_pkg(match.group(1)) in core_pkgs:
                    errors.append(
                        f"{rel}:{lineno}: {line!r} re-declares a core dependency — "
                        "requirements are additive-only (same-process colocation cannot version-isolate)"
                    )
    return errors, "ok"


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
            stack.extend(stmt_children(node))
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
            if is_bare_import and matches_prefix(module, "unirl"):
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
                if any(matches_prefix(target, prefix) for prefix in allowed):
                    continue
                if any(matches_prefix(target, prefix) for prefix in forbidden):
                    errors.append(
                        f"{rel_str}:{lineno}: {owner} imports {target!r}; "
                        "depend on a lower-level contract/mechanism or move the integration to its owner"
                    )
                    continue
                for (r_owner, r_prefix), (guidance, frozen) in DEPENDENCY_DEBT_RATCHETS.items():
                    if owner == r_owner and matches_prefix(target, r_prefix):
                        allowed_sub = frozen.get(rel_str)
                        if allowed_sub is not None and matches_prefix(target, allowed_sub):
                            ratchet_seen[(r_owner, r_prefix)].add(rel_str)
                        else:
                            errors.append(f"{rel_str}:{lineno}: new coupling debt ({owner} -> {target!r}); {guidance}")

    for key, (_, frozen) in DEPENDENCY_DEBT_RATCHETS.items():
        for rel_str in sorted(set(frozen) - ratchet_seen[key]):
            errors.append(
                f"{rel_str}: coupling debt ({key[0]} -> {key[1]}) resolved — "
                "remove this path from DEPENDENCY_DEBT_RATCHETS in lint/_guards/boundaries.py"
            )
    return errors, "ok"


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
        match = REQ_NAME_RE.match(spec)
        if not match:
            continue
        pkg = normalize_pkg(match.group(1))
        declared.setdefault(pkg, set()).update(_FLOOR_RE.findall(spec[match.end() :]))

    errors: list[str] = []
    checked = 0
    for lineno, raw in enumerate(req_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = REQ_NAME_RE.match(line)
        if not match:
            continue
        pkg = normalize_pkg(match.group(1))
        req_floors = _FLOOR_RE.findall(line[match.end() :])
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
