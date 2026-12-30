"""Bind resumable benchmark outputs to their generation inputs."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Dict, Optional

_NO_VALIDATORS: Mapping[str, Callable[[object], bool]] = MappingProxyType({})


def input_digest(rows: list) -> str:
    """Hash the ordered inputs independently of their on-disk formatting."""
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _values_equal(left: object, right: object) -> bool:
    return isinstance(left, bool) == isinstance(right, bool) and left == right


def _is_valid_record(
    record: object,
    required_validators: Mapping[str, Callable[[object], bool]],
    optional_validators: Mapping[str, Callable[[object], bool]],
) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("model"), str)
        and bool(record["model"].strip())
        and _values_equal(record.get("version"), 1)
        and all(key in record and check(record[key]) for key, check in required_validators.items())
        and all(check(record[key]) for key, check in optional_validators.items() if key in record)
    )


def generation_record(
    bench_dir: Path,
    expected: Dict,
    *,
    validators: Mapping[str, Callable[[object], bool]],
    optional_validators: Mapping[str, Callable[[object], bool]] = _NO_VALIDATORS,
    strict: bool,
    publish: bool = False,
) -> Optional[Dict]:
    """Check the requested fields and optionally bind the cache before its first output is written."""
    expected = {"version": 1, **expected}
    path = bench_dir / "generation.json"
    if not path.exists():
        if not strict:
            return None
        has_outputs = any((bench_dir / name).exists() for name in ("completions.jsonl", "scores.jsonl", "summary.json"))
        has_outputs = has_outputs or any((bench_dir / "images").glob("p*_s*.png"))
        # Another shard publishes the record before its first output.
        if not path.exists():
            if has_outputs:
                raise SystemExit(
                    f"{bench_dir}: existing outputs have no generation record. Use a new --tag or --stage score."
                )
            if not publish:
                return None
            if not _is_valid_record(expected, validators, optional_validators):
                raise SystemExit(f"{path}: invalid generation record to publish")
            from filelock import FileLock

            bench_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(bench_dir / ".generation.lock"):
                if not path.exists():
                    with TemporaryDirectory(dir=bench_dir) as tmp:
                        temporary = Path(tmp) / path.name
                        temporary.write_text(
                            json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
                        )
                        os.replace(temporary, path)

    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{path}: unreadable generation record: {exc}") from exc
    if not _is_valid_record(saved, validators, optional_validators):
        raise SystemExit(f"{path}: invalid or unsupported generation record")
    keys = expected.keys() | saved.keys() if strict else expected.keys()
    for key in sorted(keys):
        if key not in expected or key not in saved or not _values_equal(expected[key], saved[key]):
            raise SystemExit(
                f"{path}: {key} differs (cached {saved.get(key, '<absent>')!r}, "
                f"requested {expected.get(key, '<absent>')!r}). Use a new --tag."
            )
    return saved
