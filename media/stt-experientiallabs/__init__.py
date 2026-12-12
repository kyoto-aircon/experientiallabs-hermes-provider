"""Experiential Labs speech-to-text backend (OpenAI Audio API shape).

``POST /v1/audio/transcriptions`` (multipart ``file``) on the gateway; the JSON
response's ``text`` field becomes the transcript. Registered through Hermes' real
STT plugin seam (``PluginContext.register_transcription_provider`` /
``agent.transcription_provider.TranscriptionProvider``); selected with
``stt.provider: experientiallabs``. Uses the same ``EXPLABS_API_KEY`` as the
``experientiallabs-hermes-provider`` chat provider.

Self-contained: stdlib + the transcription provider contract at module load;
``httpx`` and Hermes config/secret helpers import lazily inside call paths.
``transcribe`` never raises — every failure becomes the standard error envelope.
"""

from __future__ import annotations

import logging
import mimetypes
import os
from pathlib import Path
from typing import Any, Optional

from agent.transcription_provider import TranscriptionProvider

logger = logging.getLogger(__name__)

PROVIDER_ID = "experientiallabs"
DISPLAY_NAME = "Experiential Labs"
DEFAULT_BASE_URL = "https://api.experientiallabs.ai/v1"
API_KEY_ENV = "EXPLABS_API_KEY"
API_KEY_FALLBACK_ENV = "EXPERIENTIALLABS_API_KEY"
BASE_URL_ENV = "EXPLABS_BASE_URL"

# Catalog-attested audio-input models (GET /api/models, input_modalities includes
# "audio"). whisper-1 is the active, routable default (per-second billing);
# the gpt-4o transcribe lanes are the higher-accuracy alternatives.
DEFAULT_MODEL = "whisper-1"
_REQUEST_TIMEOUT = 120.0
_CONNECT_TIMEOUT = 20.0

_MODELS: dict[str, dict[str, Any]] = {
    "whisper-1": {"display": "Whisper 1", "strengths": "Default; per-second billing; prompt + language hints"},
    "gpt-4o-mini-transcribe": {"display": "GPT-4o Mini Transcribe", "strengths": "Fast, accurate transcription"},
    "gpt-4o-transcribe": {"display": "GPT-4o Transcribe", "strengths": "Highest-accuracy transcription lane"},
}


def _scoped_env(name: str) -> str:
    """Read *name* through Hermes' profile secret scope (fail-closed).

    One gateway can serve several profiles and ``os.environ`` holds the launch
    profile's values, so the scope is authoritative. An unscoped read while
    multiplexing (``UnscopedSecretError``) returns ``""``. Cores predating
    ``agent.secret_scope`` run one profile per process, so ``os.environ`` is
    that profile's own env there.
    """
    try:
        from agent.secret_scope import get_secret
    except Exception:  # noqa: BLE001
        return (os.environ.get(name) or "").strip()
    try:
        return str(get_secret(name) or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _secret_from_hermes() -> str:
    try:
        from tools.tool_backend_helpers import resolve_provider_secret
        return str(resolve_provider_secret(API_KEY_ENV, PROVIDER_ID) or "").strip()
    except Exception:
        return ""


def _api_key() -> str:
    key = _scoped_env(API_KEY_ENV) or _scoped_env(API_KEY_FALLBACK_ENV)
    if key:
        return key
    return _secret_from_hermes()


def _base_url() -> str:
    return (_scoped_env(BASE_URL_ENV) or DEFAULT_BASE_URL).strip().rstrip("/")


def _config_section(name: str) -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        section = cfg.get(name) if isinstance(cfg, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _scoped_config() -> dict[str, Any]:
    section = _config_section("stt").get(PROVIDER_ID)
    return section if isinstance(section, dict) else {}


def _error(error: str, **extra: Any) -> dict[str, Any]:
    return {"success": False, "transcript": "", "error": error, "provider": PROVIDER_ID, **extra}


def _extract_error_message(resp: Any) -> str:
    try:
        body = resp.json()
    except Exception:
        return (getattr(resp, "text", "") or "")[:300]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str) and error["message"].strip():
            return error["message"].strip()[:300]
        if isinstance(error, str) and error.strip():
            return error.strip()[:300]
    return str(body)[:300]


class ExperientialLabsTranscriptionProvider(TranscriptionProvider):
    """One Experiential Labs key beyond chat: OpenAI-shaped transcription."""

    @property
    def name(self) -> str:
        return PROVIDER_ID

    @property
    def display_name(self) -> str:
        return DISPLAY_NAME

    def is_available(self) -> bool:
        try:
            return bool(_api_key())
        except Exception:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": model_id, **meta} for model_id, meta in _MODELS.items()]

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def transcribe(
        self, file_path: str, *, model: Optional[str] = None, language: Optional[str] = None, **extra: Any,
    ) -> dict[str, Any]:
        try:
            return self._transcribe(file_path, model=model, language=language, **extra)
        except Exception as exc:  # contract: never raise into the dispatcher
            logger.warning("%s STT unexpected failure: %s", PROVIDER_ID, exc, exc_info=True)
            return _error(f"{DISPLAY_NAME} transcription failed: {exc}")

    def _transcribe(
        self, file_path: str, *, model: Optional[str], language: Optional[str], **extra: Any,
    ) -> dict[str, Any]:
        api_key = _api_key()
        if not api_key:
            return _error(
                f"{API_KEY_ENV} not set. Add it to ~/.hermes/.env (the same key as the "
                f"experientiallabs chat provider) to use Experiential Labs STT.")
        path = Path(file_path)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            return _error(f"Could not read audio file {file_path}: {exc}")
        if not raw:
            return _error(f"Audio file {file_path} is empty")
        resolved_model = next(
            (c.strip() for c in (model, _scoped_config().get("model")) if isinstance(c, str) and c.strip()),
            DEFAULT_MODEL)

        import httpx

        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data: dict[str, Any] = {"model": resolved_model, "response_format": "json"}
        if isinstance(language, str) and language.strip():
            data["language"] = language.strip()
        prompt = extra.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            data["prompt"] = prompt.strip()
        url = f"{_base_url()}/audio/transcriptions"
        try:
            with httpx.Client(timeout=httpx.Timeout(_REQUEST_TIMEOUT, connect=_CONNECT_TIMEOUT)) as client:
                resp = client.post(
                    url, data=data, files={"file": (path.name, raw, mime)},
                    headers={"Authorization": f"Bearer {api_key}"})
        except Exception as exc:
            timeout_cls = getattr(httpx, "TimeoutException", None)
            if timeout_cls is not None and isinstance(exc, timeout_cls):
                return _error(f"{DISPLAY_NAME} transcription timed out ({int(_REQUEST_TIMEOUT)}s)")
            return _error(f"{DISPLAY_NAME} transcription connection error: {exc}")
        if resp.status_code >= 400:
            message = _extract_error_message(resp)
            if resp.status_code in (401, 403):
                return _error(f"{DISPLAY_NAME} rejected the API key ({resp.status_code}): {message}")
            return _error(f"{DISPLAY_NAME} transcription failed ({resp.status_code}): {message}")
        try:
            body = resp.json()
        except Exception as exc:
            return _error(f"{DISPLAY_NAME} returned invalid JSON: {exc}")
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            return _error(f"{DISPLAY_NAME} response carried no 'text' field")
        return {"success": True, "transcript": text.strip(), "provider": PROVIDER_ID}


def register(ctx: Any) -> None:
    """Register the Experiential Labs STT provider (``stt.provider: experientiallabs``)."""
    ctx.register_transcription_provider(ExperientialLabsTranscriptionProvider())