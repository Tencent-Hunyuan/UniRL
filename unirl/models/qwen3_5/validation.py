"""Fail-fast runtime contracts for Qwen3.5 AR training."""

from __future__ import annotations

from importlib import metadata
from typing import Any

from omegaconf import DictConfig
from packaging.version import InvalidVersion, Version

from unirl.config.require import require

_FSDP2_BACKEND_SUFFIXES = (".FSDPBackend", ".VeOmniBackend")
_SGLANG_ROLLOUT_SUFFIX = ".SGLangRolloutEngine"
_MIN_TRANSFORMERS = Version("5.0.0")
_MIN_SP_TRANSFORMERS = Version("5.9.0")
_MIN_FLASH_LINEAR_ATTENTION = Version("0.4.2")
_MIN_SGLANG = Version("0.5.19")
_MISSING = object()


def _target(cfg: Any) -> str:
    if cfg is None:
        return ""
    target = cfg.get("_target_", "")
    return "" if target is None else str(target)


def _installed_version(distribution: str) -> Version:
    try:
        raw = metadata.version(distribution)
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"Qwen3.5 requires {distribution!r}, but it is not installed in the training environment."
        ) from exc
    try:
        return Version(raw)
    except InvalidVersion as exc:
        raise RuntimeError(f"Qwen3.5 could not parse installed {distribution} version {raw!r}.") from exc


def _require_version(distribution: str, minimum: Version, *, reason: str) -> None:
    installed = _installed_version(distribution)
    if installed < minimum:
        raise RuntimeError(f"Qwen3.5 {reason} requires {distribution}>={minimum} (installed: {installed}).")


def validate_training_contract(
    *,
    pipeline_cfg: DictConfig,
    backend_cfg: DictConfig,
    rollout_cfg: DictConfig,
    stack_cfg: DictConfig,
    algorithm_cfg: DictConfig,
) -> None:
    """Validate the Qwen3.5 FSDP2/VeOmni + SGLang execution path."""
    rollout_target = _target(rollout_cfg)
    score_centering = algorithm_cfg.get("score_centering", False) is True
    if score_centering:
        require(
            rollout_target.endswith(_SGLANG_ROLLOUT_SUFFIX),
            "Qwen3.5 score centering currently requires a direct SGLangRolloutEngine so sampler and replay "
            "use the same placeholder mask.",
        )
    backend_target = _target(backend_cfg)
    require(
        backend_target.endswith(_FSDP2_BACKEND_SUFFIXES),
        "Qwen3.5 training is supported only on the FSDP2 backends "
        "(unirl.train.backend.fsdp.FSDPBackend or VeOmniBackend); "
        f"got backend._target_={backend_target!r}.",
    )

    _require_version("transformers", _MIN_TRANSFORMERS, reason="model loading")

    fsdp_cfg = backend_cfg.get("fsdp_cfg")
    raw_sp_size = None if fsdp_cfg is None else fsdp_cfg.get("sp_size", 1)
    sp_size = 1 if raw_sp_size is None else int(raw_sp_size)
    if backend_target.endswith(".VeOmniBackend") and sp_size > 1:
        _require_version(
            "transformers",
            _MIN_SP_TRANSFORMERS,
            reason=f"VeOmni sequence parallelism (sp_size={sp_size})",
        )
        _require_version(
            "flash-linear-attention",
            _MIN_FLASH_LINEAR_ATTENTION,
            reason=f"GDN sequence parallelism (sp_size={sp_size})",
        )

    # Token budgeting does not enable packed attention or sequence-parallel kernels.
    micro_planner_target = _target(stack_cfg.get("micro_planner"))
    require(
        not micro_planner_target.endswith(".TokenBudgetPlanner") or sp_size == 1,
        "Qwen3.5 TokenBudgetPlanner is validated only with sp_size=1 in this path; "
        "VeOmni sequence parallelism keeps its transformers>=5.9.0 guard.",
    )

    if not rollout_target.endswith(_SGLANG_ROLLOUT_SUFFIX):
        return

    _require_version("sglang", _MIN_SGLANG, reason="SGLang rollout")

    engine_cfg = rollout_cfg.get("config")
    chat_kwargs = None if engine_cfg is None else engine_cfg.get("chat_template_kwargs")
    rollout_thinking = _MISSING if chat_kwargs is None else chat_kwargs.get("enable_thinking", _MISSING)
    require(
        rollout_thinking is not _MISSING,
        "Qwen3.5 SGLang rollout must set "
        "rollout.config.chat_template_kwargs.enable_thinking explicitly so it can be checked "
        "against pipeline.enable_thinking.",
    )
    require(
        isinstance(rollout_thinking, bool),
        f"Qwen3.5 rollout.config.chat_template_kwargs.enable_thinking must be a bool; got {rollout_thinking!r}.",
    )
    train_thinking = pipeline_cfg.get("enable_thinking", False)
    require(
        isinstance(train_thinking, bool),
        f"Qwen3.5 pipeline.enable_thinking must be a bool; got {train_thinking!r}.",
    )
    require(
        train_thinking == rollout_thinking,
        "Qwen3.5 prompt mismatch: pipeline.enable_thinking="
        f"{train_thinking!r} but rollout.config.chat_template_kwargs.enable_thinking="
        f"{rollout_thinking!r}. Rollout/train prompt IDs would diverge and corrupt the GRPO ratio.",
    )

    raw_forbidden = None if engine_cfg is None else engine_cfg.get("response_forbidden_tokens")
    forbidden_tokens = set() if raw_forbidden is None else set(raw_forbidden)
    required_placeholders = {"<|image_pad|>", "<|video_pad|>"}
    require(
        required_placeholders.issubset(forbidden_tokens),
        "Qwen3.5 SGLang rollout must exclude multimodal placeholders from "
        "response sampling: set rollout.config.response_forbidden_tokens to "
        f"{sorted(required_placeholders)}. Replaying a placeholder as a text "
        "action is undefined.",
    )
    if score_centering:
        require(
            engine_cfg.get("model_family") == "qwen3_5_text" and forbidden_tokens == required_placeholders,
            "Qwen3.5 score centering requires model_family='qwen3_5_text' and exactly the image/video "
            "placeholders in response_forbidden_tokens so sampler and replay use the same support.",
        )


__all__ = ["validate_training_contract"]
