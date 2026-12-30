"""Resolve --ckpt / --lora into a base model + optional PEFT adapter dir."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from .cache import input_digest


@dataclass(frozen=True)
class ResolvedCkpt:
    base: str  # HF repo id or local path, loadable by from_pretrained
    adapter: Optional[str]  # PEFT adapter dir (adapter_config.json), or None


def _slug(name: str) -> str:
    parts = Path(name).parts if Path(name).exists() else name.rstrip("/").split("/")[-1:]
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "-".join(parts[-2:]).lstrip("-/")) or "ckpt"


def make_tag(ckpt: str, lora: Optional[str]) -> str:
    return f"{_slug(ckpt)}+{_slug(lora)}" if lora else _slug(ckpt)


def source_id(ckpt: str) -> str:
    """Keep complete Hub identifiers and resolve local checkpoint paths."""
    return str(Path(ckpt).resolve()) if Path(ckpt).exists() else ckpt


def resolve(base: str, adapter: Optional[str], work_dir: Path) -> ResolvedCkpt:
    """Resolve canonical ``base`` and ``adapter`` identities into loadable paths."""
    if not adapter:
        return ResolvedCkpt(base=base, adapter=None)
    if (Path(adapter) / "adapter_config.json").is_file():
        return ResolvedCkpt(base=base, adapter=adapter)
    from filelock import FileLock

    cache_dir = work_dir / ".adapters"
    cache_dir.mkdir(parents=True, exist_ok=True)
    exported = cache_dir / input_digest([base, adapter])
    with FileLock(exported.with_suffix(".lock")):
        if not exported.is_dir():
            print(f"[ckpt] exporting UniRL checkpoint {adapter} -> {exported}")
            with TemporaryDirectory(dir=cache_dir) as tmp:
                stage = Path(tmp) / "adapter"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "unirl.tools.export_adapter",
                        "--checkpoint",
                        adapter,
                        "--base",
                        base,
                        "--output",
                        str(stage),
                    ],
                    check=True,
                )
                stage.rename(exported)
    return ResolvedCkpt(base=base, adapter=str(exported))
