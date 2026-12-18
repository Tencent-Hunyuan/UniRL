"""Static guard: recipe ``_target_`` resolution, AST signatures, and ``defaults:`` merge checks."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import yaml

from _guards.index import (
    RECIPE_PACKAGES,
    RepoIndex,
    is_classvar,
    is_dataclass,
    mapping_entries,
    matches_prefix,
    resolve_relative,
)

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


@dataclass(frozen=True)
class Signature:
    """Statically extracted callable parameter set for a recipe ``_target_``."""

    params: frozenset[str]
    required: frozenset[str]
    pos_params: tuple[str, ...] = ()
    open_args: bool = False
    open_kwargs: bool = False


def _field_call_info(value: ast.expr | None) -> tuple[bool, bool]:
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
            mod = resolve_relative(root, path, node)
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


def _resolve_base_class(index: RepoIndex, cls_path: Path, base_expr: ast.expr) -> tuple[Path, ast.ClassDef] | None:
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


def _func_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, drop_first: bool) -> Signature:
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
    return Signature(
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
) -> Signature:
    key = (cls_path, cls.name)
    if key in seen:
        return Signature(frozenset(), frozenset(), open_kwargs=True)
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
                return Signature(
                    frozenset(base_params),
                    frozenset(base_required),
                    sig.pos_params,
                    sig.open_args,
                    open_kwargs=False,
                )
        return sig

    if is_dataclass(cls):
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
                if is_classvar(stmt.annotation):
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
        return Signature(frozenset(params), frozenset(required), tuple(pos_order), open_kwargs=False)

    for base_expr in cls.bases:
        base = _resolve_base_class(index, cls_path, base_expr)
        if base is not None:
            return _class_signature(index, base[0], base[1], next_seen)
    return Signature(frozenset(), frozenset(), open_kwargs=bool(cls.bases))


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


def resolve_target_signature(index: RepoIndex, dotted: str) -> Signature | None:
    """Return the extracted ``Signature`` for a first-party ``_target_`` dotpath, or ``None`` if unresolved."""
    if dotted in index.sig_cache:
        return index.sig_cache[dotted]  # type: ignore[return-value]
    parts = dotted.split(".")
    for split in range(len(parts) - 1, 0, -1):
        mod_file = index.modules.get(".".join(parts[:split]))
        if mod_file is None:
            continue
        attr_chain = parts[split:]
        res = _resolve_ast_symbol(index, mod_file, attr_chain[0])
        if res is None:
            index.sig_cache[dotted] = None
            return None
        def_path, node = res
        if len(attr_chain) == 1:
            if isinstance(node, ast.ClassDef):
                sig = _class_signature(index, def_path, node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = _func_signature(node, drop_first=False)
            else:
                sig = Signature(frozenset(), frozenset(), open_kwargs=True)
            index.sig_cache[dotted] = sig
            return sig
        if len(attr_chain) == 2 and isinstance(node, ast.ClassDef):
            method = _find_class_method(index, def_path, node, attr_chain[1])
            if method is not None:
                sig = _func_signature(method, drop_first=True)
                index.sig_cache[dotted] = sig
                return sig
        index.sig_cache[dotted] = None
        return None
    index.sig_cache[dotted] = None
    return None


def _node_to_tree(node: yaml.Node) -> object:
    if isinstance(node, yaml.MappingNode):
        return {k: (line, _node_to_tree(v)) for k, (line, v) in mapping_entries(node).items()}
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


def _compose_merged_mapping(
    index: RepoIndex,
    path: Path,
    errors: list[str],
    seen: frozenset[Path] = frozenset(),
) -> tuple[dict[str, tuple[int, object]] | None, bool]:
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
    raw_text = index.text(path) or ""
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
            suffix = item if item.endswith((".yaml", ".yml")) else f"{item}.yaml"
            cand = index.root / "examples" / suffix.lstrip("/") if suffix.startswith("/") else path.parent / suffix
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
            if not any(matches_prefix(dotted, pkg) for pkg in RECIPE_PACKAGES):
                continue
            total_targets += 1
            sig = resolve_target_signature(index, dotted)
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
            "remove this entry from RECIPE_PARAM_DEBT_RATCHET in lint/_guards/recipes.py"
        )
    return errors, f"{total_targets} recipe _target_ blocks validated (symbols + signatures)."
