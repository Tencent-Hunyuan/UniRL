"""HTTP request / response schemas.

The wire format carries images as base64-encoded bytes and videos as
either base64-encoded bytes (``video_b64``) or a path on the server's
local filesystem (``video_path``). Image-only T2I scorers consume the
images; video-aware scorers (e.g. ``videoalign``) consume the videos.
A turn must carry at least one media field — text-only turns are
rejected.

This module is the **single source of truth** for the RewardService wire
protocol. The training repo (UniRL) builds its HTTP payloads to
match these models but does not import this package at runtime; a contract
test there (``tests/reward/test_wire_contract.py``) validates its payloads
against ``ScoreRequest``, so the two sides cannot drift silently. Any change
to these models must be mirrored by that test.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

PROTOCOL_VERSION = "1"

MAX_HISTORY_TURNS = 512
MAX_TEXT_CHARS = 262_144
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_VIDEO_BYTES = 32 * 1024 * 1024
MAX_REWARDS = 64
MAX_REQUESTS = 1024


def _b64_len(byte_count: int) -> int:
    """Length of the base64 encoding of ``byte_count`` bytes."""
    return 4 * ((byte_count + 2) // 3)


class HistoryTurn(BaseModel):
    """One ``(text, media)`` pair in a conversation history.

    Exactly one of the video fields may be set per turn (mutual
    exclusion). Image and video may coexist if a future scorer wants
    a key-frame plus the full clip — current scorers only consume one
    of them.
    """

    text: str = Field(max_length=MAX_TEXT_CHARS)
    image_b64: str | None = Field(
        default=None,
        max_length=_b64_len(MAX_IMAGE_BYTES),
        description="Base64-encoded image bytes (any PIL-readable format)",
    )
    video_b64: str | None = Field(
        default=None,
        max_length=_b64_len(MAX_VIDEO_BYTES),
        description="Base64-encoded video file bytes (e.g. mp4); decoded server-side to a tempfile",
    )
    video_path: str | None = Field(
        default=None,
        description="Absolute path to a video file the server can read directly (shared-FS deployments)",
    )

    @model_validator(mode="after")
    def _check_media(self) -> "HistoryTurn":
        if self.video_b64 is not None and self.video_path is not None:
            raise ValueError("video_b64 and video_path are mutually exclusive")
        if self.image_b64 is None and self.video_b64 is None and self.video_path is None:
            raise ValueError("HistoryTurn must include at least one of image_b64, video_b64, or video_path")
        return self


class RewardRequest(BaseModel):
    """A single scoring request routed to one or more reward models."""

    history: list[HistoryTurn] = Field(max_length=MAX_HISTORY_TURNS)
    required_rewards: list[str] = Field(max_length=MAX_REWARDS)
    metadata: dict[str, Any] | None = None
    request_id: str | None = None
    sample_id: str | None = None
    group_id: str | None = None
    source_rank: int | None = None
    policy_version: int | None = None
    scorer_version: str | None = None
    idempotency_key: str | None = None

    def identity(self, *, actual_scorer_version: str | None = None) -> "RewardIdentity":
        return RewardIdentity(
            request_id=self.request_id,
            sample_id=self.sample_id,
            group_id=self.group_id,
            source_rank=self.source_rank,
            policy_version=self.policy_version,
            scorer_version=actual_scorer_version,
            idempotency_key=self.idempotency_key,
        )


class RewardIdentity(BaseModel):
    """Optional item identity echoed across chunked/retried score calls."""

    request_id: str | None = None
    sample_id: str | None = None
    group_id: str | None = None
    source_rank: int | None = None
    policy_version: int | None = None
    scorer_version: str | None = None
    idempotency_key: str | None = None


class ScoreRequest(BaseModel):
    """Top-level HTTP body: a batch of RewardRequest."""

    protocol_version: str = PROTOCOL_VERSION
    requests: list[RewardRequest] = Field(max_length=MAX_REQUESTS)


class ScoreResponse(BaseModel):
    """Top-level HTTP response: one entry per request, each a nested dict.

    results[i][reward_name][sub_metric] -> float

    If a reward model fails for a given request, its entry is omitted
    and the reward name is listed in `errors[i][reward_name]` instead.
    """

    results: list[dict[str, dict[str, float]]]
    errors: list[dict[str, str]] = Field(default_factory=list)
    identities: list[RewardIdentity] = Field(default_factory=list)
    protocol_version: str = PROTOCOL_VERSION
