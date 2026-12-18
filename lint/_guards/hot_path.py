"""Static guard: block allocator/GC/sync calls and loop host-syncs in pure compute layers."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator

from _guards.index import RepoIndex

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


def _walk_hot_path_calls(tree: ast.AST) -> Iterator[tuple[int, str]]:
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
        "avoid host-device sync (.item()/.cpu()/.tolist()/.numpy()/nonzero()) inside compute loops/comprehensions; "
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
                f"{rel_str}: hot-path debt ({kind}) shrank — {action} HOT_PATH_DEBT_RATCHET in lint/_guards/hot_path.py"
            )
    return errors, "ok"
