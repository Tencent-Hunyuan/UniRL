"""Bind resumable benchmark outputs to their generation inputs."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Optional


def input_digest(rows: list) -> str:
    """Hash the ordered inputs independently of their on-disk formatting."""
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def generation_record(bench_dir: Path, expected: Dict, *, score_only: bool, publish: bool = False) -> Optional[Dict]:
    """Check the requested fields and optionally bind the cache before its first output is written."""
    expected = {"version": 1, **expected}
    path = bench_dir / "generation.json"
    if not path.exists():
        has_outputs = any((bench_dir / name).exists() for name in ("completions.jsonl", "scores.jsonl", "summary.json"))
        has_outputs = has_outputs or any((bench_dir / "images").glob("p*_s*.png"))
        # Another shard publishes the record before its first output.
        if not path.exists():
            if has_outputs and not score_only:
                raise SystemExit(
                    f"{bench_dir}: existing outputs have no generation record. Use a new --tag or --stage score."
                )
            if not publish:
                return None
            bench_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=bench_dir) as tmp:
                temporary = Path(tmp) / path.name
                temporary.write_text(
                    json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
                )
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass  # Compare the winning shard's complete record below.

    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{path}: unreadable generation record: {exc}") from exc
    if (
        not isinstance(saved, dict)
        or not isinstance(saved.get("model"), str)
        or not saved["model"].strip()
        or saved.get("version") != 1
    ):
        raise SystemExit(f"{path}: invalid or unsupported generation record")
    keys = expected.keys() if score_only or "model" not in expected else expected.keys() | saved.keys()
    for key in sorted(keys):
        if key not in expected or key not in saved or expected[key] != saved[key]:
            raise SystemExit(
                f"{path}: {key} differs (cached {saved.get(key, '<absent>')!r}, "
                f"requested {expected.get(key, '<absent>')!r}). Use a new --tag."
            )
    return saved
