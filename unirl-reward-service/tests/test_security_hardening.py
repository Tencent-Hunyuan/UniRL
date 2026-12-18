"""Security regression tests for unirl-reward-service."""

from __future__ import annotations

import base64
import io
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from reward_service.client import RewardClient
from reward_service.config import ServerCfg, ServiceCfg, load_config
from reward_service.schemas import HistoryTurn, RewardRequest
from reward_service.security import resolve_allowed_video_dirs
from reward_service.wire import decode_image, request_to_item, resolve_video


def _tiny_image_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(128, 64, 32)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_fake_scorer(*, fail_score: bool = False, fail_offload: bool = False):
    scorer = MagicMock()
    scorer.version = "v1"
    scorer.sub_metric_names = ["score"]
    scorer.supports_offload = True
    scorer.health.return_value = {"ok": True}
    if fail_score:
        scorer.score.side_effect = RuntimeError("failure reading /internal/secret/weights.pt")
    else:
        scorer.score.return_value = [{"score": 0.9}]
    if fail_offload:
        scorer.offload.side_effect = RuntimeError("cuda failure at /dev/nvidia0")
    return scorer


def test_server_cfg_defaults_host_to_loopback(tmp_path: Path) -> None:
    assert ServerCfg().host == "127.0.0.1"

    req_file = tmp_path / "env.txt"
    req_file.write_text("", encoding="utf-8")
    cfg_file = tmp_path / "service.yaml"
    cfg_file.write_text(
        f"""
rewards:
  - name: clip
    scorer: clip
    runtime_env: {req_file}
""".strip(),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.api_token is None
    assert cfg.server.allowed_video_dirs == ()


def test_load_config_parses_security_fields(tmp_path: Path) -> None:
    req_file = tmp_path / "env.txt"
    req_file.write_text("", encoding="utf-8")
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    cfg_file = tmp_path / "service.yaml"
    cfg_file.write_text(
        f"""
server:
  host: 127.0.0.1
  api_token: top-secret-token
  allowed_video_dirs:
    - {video_dir}
rewards:
  - name: clip
    scorer: clip
    runtime_env: {req_file}
""".strip(),
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.server.api_token == "top-secret-token"
    assert cfg.server.allowed_video_dirs == (str(video_dir),)


def test_direct_server_requires_bearer_auth_and_sanitizes_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNIRL_REWARD_API_TOKEN", "direct-secret-token")

    import reward_service.direct_server as direct_server

    fake_scorer = _make_fake_scorer(fail_score=True, fail_offload=True)
    monkeypatch.setitem(direct_server.SCORER_MODULES, "clip", "reward_service.schemas")
    monkeypatch.setattr(direct_server, "get_scorer_cls", lambda _name: (lambda **_params: fake_scorer))

    app = direct_server.create_direct_app("clip", {})
    payload = {
        "requests": [
            {
                "history": [{"text": "a cat", "image_b64": _tiny_image_b64()}],
                "required_rewards": ["clip"],
            }
        ]
    }

    with TestClient(app) as client:
        assert client.get("/health").status_code == 401
        assert client.get("/rewards").status_code == 401
        assert client.post("/score", json=payload).status_code == 401
        assert client.post("/lifecycle/shutdown").status_code == 401

        bad_headers = {"Authorization": "Bearer wrong-token"}
        assert client.get("/health", headers=bad_headers).status_code == 401
        assert client.post("/score", json=payload, headers=bad_headers).status_code == 401

        headers = {"Authorization": "Bearer direct-secret-token"}
        assert client.get("/health", headers=headers).status_code == 200
        assert client.get("/rewards", headers=headers).status_code == 200

        resp = client.post("/score", json=payload, headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["errors"] == [{"clip": "scorer execution failed"}]
        assert "/internal/secret/weights.pt" not in resp.text

        offload_resp = client.post("/lifecycle/offload", headers=headers)
        assert offload_resp.status_code == 500
        assert offload_resp.json()["detail"] == "lifecycle action failed"
        assert "/dev/nvidia0" not in offload_resp.text


def test_gateway_server_requires_bearer_auth_and_sanitizes_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "reward_service.workers.pool" not in sys.modules:
        fake_workers = types.ModuleType("reward_service.workers")
        fake_workers.__path__ = []
        fake_pool_mod = types.ModuleType("reward_service.workers.pool")

        class _StubPool:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def health(self) -> dict:
                return {"clip": ["ready"]}

            def reward_names(self) -> list[str]:
                return ["clip"]

            def dispatch(self, *_args, **_kwargs):
                raise NotImplementedError

            def shutdown(self) -> None:
                pass

        fake_pool_mod.WorkerPool = _StubPool
        fake_workers.pool = fake_pool_mod
        monkeypatch.setitem(sys.modules, "reward_service.workers", fake_workers)
        monkeypatch.setitem(sys.modules, "reward_service.workers.pool", fake_pool_mod)

    import reward_service.server as server_mod

    class _FailingPool:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def has_reward(self, name: str) -> bool:
            return name == "clip"

        def health(self) -> dict:
            return {"clip": ["ready"]}

        def reward_names(self) -> list[str]:
            return ["clip"]

        def dispatch(self, *_args, **_kwargs):
            return "fake-ref"

        def shutdown(self) -> None:
            pass

    async def _failing_await_ref(_pool, name: str, _ref, _timeout_s: float):
        return name, RuntimeError("worker crashed at /mnt/private/ckpt.safetensors")

    monkeypatch.setattr(server_mod, "WorkerPool", _FailingPool)
    monkeypatch.setattr(server_mod, "_await_ref", _failing_await_ref)

    cfg = ServiceCfg(
        server=ServerCfg(host="127.0.0.1", port=8080, api_token="gateway-secret"),
        rewards=[],
    )
    app = server_mod.create_app(cfg)
    payload = {
        "requests": [
            {
                "history": [{"text": "a cat", "image_b64": _tiny_image_b64()}],
                "required_rewards": ["clip"],
            }
        ]
    }

    with TestClient(app) as client:
        assert client.get("/health").status_code == 401
        assert client.get("/rewards").status_code == 401
        assert client.post("/score", json=payload).status_code == 401

        headers = {"Authorization": "Bearer gateway-secret"}
        assert client.get("/health", headers=headers).status_code == 200
        assert client.get("/rewards", headers=headers).status_code == 200

        resp = client.post("/score", json=payload, headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["errors"] == [{"clip": "scorer execution failed"}]
        assert "/mnt/private/ckpt.safetensors" not in resp.text


def test_wire_sanitizes_decode_errors_and_blocks_video_path_probing(tmp_path: Path) -> None:
    with pytest.raises(HTTPException) as img_exc:
        decode_image("not-valid-base64!!!")
    assert img_exc.value.status_code == 400
    assert img_exc.value.detail == "invalid image_b64"

    with pytest.raises(HTTPException) as vid_b64_exc:
        resolve_video(HistoryTurn(text="clip", video_b64="!!!"))
    assert vid_b64_exc.value.status_code == 400
    assert vid_b64_exc.value.detail == "invalid video_b64"

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    secret_dir = tmp_path / "secret"
    secret_dir.mkdir()
    allowed_video = allowed_dir / "sample.mp4"
    allowed_video.write_bytes(b"mp4")
    secret_file = secret_dir / "private.txt"
    secret_file.write_text("top-secret", encoding="utf-8")
    escape_link = allowed_dir / "escape.mp4"
    escape_link.symlink_to(secret_file)

    # Empty allowlist blocks all video_path values with uniform error.
    existing_turn = HistoryTurn(text="t", video_path=str(secret_file))
    missing_turn = HistoryTurn(text="t", video_path=str(tmp_path / "does-not-exist.mp4"))
    with pytest.raises(HTTPException) as exc1:
        resolve_video(existing_turn, allowed_video_dirs=())
    with pytest.raises(HTTPException) as exc2:
        resolve_video(missing_turn, allowed_video_dirs=())
    assert exc1.value.detail == exc2.value.detail == "invalid video_path"

    allowed_roots = resolve_allowed_video_dirs([str(allowed_dir)])
    assert resolve_video(HistoryTurn(text="t", video_path=str(allowed_video)), allowed_video_dirs=allowed_roots) == str(
        allowed_video.resolve()
    )

    for bad_path in (
        str(secret_file),
        str(escape_link),
        str(allowed_dir / "missing.mp4"),
        "relative/video.mp4",
        str(allowed_dir),
    ):
        with pytest.raises(HTTPException) as bad_exc:
            resolve_video(HistoryTurn(text="t", video_path=bad_path), allowed_video_dirs=allowed_roots)
        assert bad_exc.value.status_code == 400
        assert bad_exc.value.detail == "invalid video_path"

    with pytest.raises(HTTPException) as no_video_exc:
        request_to_item(
            RewardRequest(history=[HistoryTurn(text="t", video_path=str(allowed_video))], required_rewards=["clip"]),
            allow_video=False,
            allowed_video_dirs=allowed_roots,
        )
    assert no_video_exc.value.status_code == 400


def test_reward_client_sets_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    client = RewardClient("http://127.0.0.1:8080", api_token="explicit-tok")
    assert client.session.headers["Authorization"] == "Bearer explicit-tok"

    monkeypatch.setenv("UNIRL_REWARD_API_TOKEN", "env-tok")
    client_env = RewardClient("http://127.0.0.1:8080")
    assert client_env.session.headers["Authorization"] == "Bearer env-tok"
