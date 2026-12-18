"""Reward HTTP wire decoding shared by the full and direct servers."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi import HTTPException
from PIL import Image

from reward_service.schemas import HistoryTurn, RewardRequest
from reward_service.scorers import ScoreItem
from reward_service.security import validate_video_path


def decode_image(image_b64: str) -> Image.Image:
    try:
        raw = base64.b64decode(image_b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid image_b64") from exc


def resolve_video(
    turn: HistoryTurn,
    *,
    allowed_video_dirs: tuple[Path, ...] = (),
) -> bytes | str | None:
    if turn.video_path is not None:
        return str(validate_video_path(turn.video_path, allowed_video_dirs))
    if turn.video_b64 is not None:
        try:
            return base64.b64decode(turn.video_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid video_b64") from exc
    return None


def request_to_item(
    request: RewardRequest,
    *,
    allow_video: bool = True,
    allowed_video_dirs: tuple[Path, ...] = (),
) -> ScoreItem:
    if not request.history:
        raise HTTPException(status_code=400, detail="history must not be empty")
    history: list[tuple[str, Image.Image | None]] = []
    videos: list[bytes | str | None] = []
    any_video = False
    for turn in request.history:
        image = decode_image(turn.image_b64) if turn.image_b64 is not None else None
        history.append((turn.text, image))
        if not allow_video and (turn.video_path is not None or turn.video_b64 is not None):
            raise HTTPException(status_code=400, detail="this scorer server does not accept video inputs")
        video = resolve_video(turn, allowed_video_dirs=allowed_video_dirs) if allow_video else None
        any_video = any_video or video is not None
        videos.append(video)
    return ScoreItem(
        history=history,
        videos=tuple(videos) if any_video else None,
        metadata=request.metadata,
    )


__all__ = ["decode_image", "request_to_item", "resolve_video"]
