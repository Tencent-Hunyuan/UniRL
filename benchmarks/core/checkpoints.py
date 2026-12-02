"""Resolve --ckpt / --lora into a base model + optional PEFT adapter dir."""

from __future__ import annotations

import json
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
    tag: str  # results directory name


def _slug(name: str) -> str:
    parts = Path(name).parts if Path(name).exists() else name.rstrip("/").split("/")[-1:]
    return re.sub(r"[^A-Za-z0-9._-]+", "-", "-".join(parts[-2:]).lstrip("-/")) or "ckpt"


def make_tag(ckpt: str, lora: Optional[str]) -> str:
    return f"{_slug(ckpt)}+{_slug(lora)}" if lora else _slug(ckpt)


def source_id(ckpt: str) -> str:
    """Keep complete Hub identifiers and resolve local checkpoint paths."""
    return str(Path(ckpt).resolve()) if Path(ckpt).exists() else ckpt


def resolve(ckpt: str, lora: Optional[str], work_dir: Path) -> ResolvedCkpt:
    """``ckpt`` is the base model (HF id or local path)."""
    tag = make_tag(ckpt, lora)
    if not lora:
        return ResolvedCkpt(base=ckpt, adapter=None, tag=tag)
    if (Path(lora) / "adapter_config.json").is_file():
        return ResolvedCkpt(base=ckpt, adapter=lora, tag=tag)
    from filelock import FileLock  # Installed with the torch stack used by export_adapter.

    base = source_id(ckpt)
    source = str(Path(lora).resolve())
    legacy = work_dir / tag / "adapter"
    if (legacy / "adapter_model.safetensors").is_file():
        try:
            recorded = (legacy / ".source").read_text().strip()
            config = json.loads((legacy / "adapter_config.json").read_text())
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            pass  # An incomplete legacy export can be rebuilt from the raw checkpoint.
        else:
            if recorded == source and isinstance(config, dict) and config.get("base_model_name_or_path") == base:
                return ResolvedCkpt(base=ckpt, adapter=str(legacy), tag=tag)
    cache_dir = work_dir / ".adapters"
    cache_dir.mkdir(parents=True, exist_ok=True)
    exported = cache_dir / input_digest([base, source])
    with FileLock(exported.with_suffix(".lock")):
        if not exported.is_dir():
            print(f"[ckpt] exporting UniRL checkpoint {lora} -> {exported}")
            with TemporaryDirectory(dir=cache_dir) as tmp:
                stage = Path(tmp) / "adapter"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "unirl.tools.export_adapter",
                        "--checkpoint",
                        lora,
                        "--base",
                        base,
                        "--output",
                        str(stage),
                    ],
                    check=True,
                )
                (stage / ".source").write_text(source + "\n", encoding="utf-8")
                stage.rename(exported)
    return ResolvedCkpt(base=ckpt, adapter=str(exported), tag=tag)
