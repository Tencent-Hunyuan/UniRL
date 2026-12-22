#!/usr/bin/env python3
"""Unified single-pass AST, YAML, and README static guard runner for UniRL."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from guards import (
    ROOT,
    RepoIndex,
    check_canonical_naming,
    check_core_dependencies,
    check_dep_floors,
    check_docstring_lines,
    check_experimental_boundaries,
    check_hot_path_hygiene,
    check_patch_delete_when,
    check_readmes,
    check_recipe_targets,
    check_tooling_naming,
)

GUARDS: dict[str, Callable[[RepoIndex], tuple[list[str], str]]] = {
    "recipe-targets": check_recipe_targets,
    "experimental-boundaries": check_experimental_boundaries,
    "docstring-lines": check_docstring_lines,
    "core-dependencies": check_core_dependencies,
    "dep-floors": check_dep_floors,
    "hot-path-hygiene": check_hot_path_hygiene,
    "canonical-naming": check_canonical_naming,
    "tooling-naming": check_tooling_naming,
    "patch-delete-when": check_patch_delete_when,
    "readmes": check_readmes,
}


def main(argv: list[str] | None = None) -> int:
    """Run all (or ``--only`` selected) static guards against one shared ``RepoIndex``."""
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
