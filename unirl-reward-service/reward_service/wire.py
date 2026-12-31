"""Reward HTTP wire decoding shared by the full and direct servers."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException
from PIL import Image
from starlette.requests import Request
from starlette.responses import JSONResponse

from reward_service.schemas import HistoryTurn, RewardRequest
from reward_service.scorers import ScoreItem

MAX_IMAGE_PIXELS = 4096 * 4096
MAX_DECODED_PIXELS = 8 * MAX_IMAGE_PIXELS  # 16 shipped edit rows/POST x (native source + 512^2) = 71 Mpx at 2048^2
MAX_REQUEST_BYTES = 64 * 1024 * 1024


@dataclass
class ImageBudget:
    """Pixel budget shared by every image decoded from one HTTP body."""

    pixels: int = MAX_DECODED_PIXELS

    def take(self, pixels: int) -> None:
        self.pixels -= pixels
        if self.pixels < 0:
            raise HTTPException(
                status_code=413,
                detail=f"decoded images exceed the {MAX_DECODED_PIXELS}-pixel limit for one request body",
            )


def decode_image(image_b64: str, *, budget: ImageBudget | None = None) -> Image.Image:
    """Decode one base64 image, enforcing the pixel caps before ``.convert("RGB")`` and spending ``budget``."""
    try:
        raw = base64.b64decode(image_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image_b64: {exc}") from exc
    try:
        image = Image.open(io.BytesIO(raw))
        width, height = image.size
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail=f"image exceeds the {MAX_IMAGE_PIXELS}-pixel limit",
        ) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image_b64: {exc}") from exc
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"image is {width}x{height}, above the {MAX_IMAGE_PIXELS}-pixel limit",
        )
    if budget is not None:
        budget.take(width * height)
    try:
        return image.convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image_b64: {exc}") from exc


def add_body_size_limit(app: FastAPI, max_bytes: int = MAX_REQUEST_BYTES) -> None:
    """Reject request bodies above ``max_bytes`` with 413 before JSON parsing, including chunked bodies."""

    @app.middleware("http")
    async def _reject_oversize(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared is not None and _declared_too_large(declared, max_bytes):
            return _too_large(max_bytes)
        received = bytearray()
        async for chunk in request.stream():
            received.extend(chunk)
            if len(received) > max_bytes:
                return _too_large(max_bytes)
        request._body = bytes(received)
        return await call_next(request)


def _declared_too_large(declared: str, max_bytes: int) -> bool:
    """Return whether an all-digit ``Content-Length`` exceeds ``max_bytes``, without big-int conversion."""
    digits = declared.strip().lstrip("0") or "0"
    if not (digits.isascii() and digits.isdigit()):
        return False
    limit = str(max_bytes)
    return len(digits) > len(limit) or (len(digits) == len(limit) and digits > limit)


def _too_large(max_bytes: int) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": f"request body exceeds {max_bytes} bytes"})


def resolve_video(turn: HistoryTurn) -> bytes | str | None:
    if turn.video_path is not None:
        path = Path(turn.video_path)
        if not path.is_file():
            raise HTTPException(
                status_code=400,
                detail=f"video_path does not exist or is not a regular file: {turn.video_path}",
            )
        return str(path)
    if turn.video_b64 is not None:
        try:
            return base64.b64decode(turn.video_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid video_b64: {exc}") from exc
    return None


def request_to_item(
    request: RewardRequest,
    *,
    allow_video: bool = True,
    budget: ImageBudget | None = None,
) -> ScoreItem:
    if not request.history:
        raise HTTPException(status_code=400, detail="history must not be empty")
    budget = budget if budget is not None else ImageBudget()
    history: list[tuple[str, Image.Image | None]] = []
    videos: list[bytes | str | None] = []
    any_video = False
    for turn in request.history:
        image = decode_image(turn.image_b64, budget=budget) if turn.image_b64 is not None else None
        history.append((turn.text, image))
        video = resolve_video(turn)
        if video is not None and not allow_video:
            raise HTTPException(status_code=400, detail="this scorer server does not accept video inputs")
        any_video = any_video or video is not None
        videos.append(video)
    return ScoreItem(
        history=history,
        videos=tuple(videos) if any_video else None,
        metadata=request.metadata,
    )


__all__ = ["ImageBudget", "add_body_size_limit", "decode_image", "request_to_item", "resolve_video"]
