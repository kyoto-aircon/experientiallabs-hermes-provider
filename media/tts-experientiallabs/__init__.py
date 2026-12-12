"""Experiential Labs text-to-speech backend (OpenAI Audio API shape).

``POST /v1/audio/speech`` on the gateway returns audio bytes; this plugin writes
them to the tool's ``output_path``. Registered through Hermes' real TTS plugin
seam (``PluginContext.register_tts_provider`` / ``agent.tts_provider.TTSProvider``);
selected with ``tts.provider: experientiallabs``. Uses the same ``EXPLABS_API_KEY``
as the ``experientiallabs-hermes-provider`` chat provider.

Self-contained: stdlib + the TTS provider contract at module load; ``httpx`` and
Hermes config/secret helpers import lazily inside call paths. ``synthesize``
raises on failure — the core dispatcher builds the error envelope.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from agent.tts_provider import DEFAULT_OUTPUT_FORMAT, TTSProvider, resolve_output_format

logger = logging.getLogger(__name__)

PROVIDER_ID = "experientiallabs"
DISPLAY_NAME = "Experiential Labs"
DEFAULT_BASE_URL = "https://api.experientiallabs.ai/v1"
API_KEY_ENV = "EXPLABS_API_KEY"
API_KEY_FALLBACK_ENV = "EXPERIENTIALLABS_API_KEY"
BASE_URL_ENV = "EXPLABS_BASE_URL"

# Catalog-attested audio-output models (GET /api/models, output_modalities includes
# "audio"). gpt-4o-mini-tts matches Hermes' built-in OpenAI default and accepts the
# full voice set plus ``instructions``; tts-1/tts-1-hd take the classic six voices.
DEFAULT_MODEL = "gpt-4o-mini-tts"
DEFAULT_VOICE = "alloy"
_REQUEST_TIMEOUT = 120.0
_CONNECT_TIMEOUT = 20.0

_MODELS: dict[str, dict[str, Any]] = {
    "gpt-4o-mini-tts": {
        "display": "GPT-4o Mini TTS", "strengths": "Default; 11 voices; style instructions",
    },
    "tts-1": {"display": "TTS-1", "strengths": "Fast, low latency; classic six voices"},
    "tts-1-hd": {"display": "TTS-1 HD", "strengths": "Higher fidelity; classic six voices"},
    "eleven_v3": {"display": "ElevenLabs v3", "strengths": "Expressive; ElevenLabs voice ids"},
    "eleven_multilingual_v2": {"display": "ElevenLabs Multilingual v2", "strengths": "Multilingual; ElevenLabs voice ids"},
    "eleven_flash_v2_5": {"display": "ElevenLabs Flash v2.5", "strengths": "Low latency; ElevenLabs voice ids"},
    "eleven_turbo_v2_5": {"display": "ElevenLabs Turbo v2.5", "strengths": "Fast multilingual; ElevenLabs voice ids"},
    "gemini-2.5-flash-preview-tts": {"display": "Gemini 2.5 Flash TTS", "strengths": "Gemini TTS lane"},
    "gemini-2.5-pro-preview-tts": {"display": "Gemini 2.5 Pro TTS", "strengths": "Higher-fidelity Gemini TTS lane"},
}

# OpenAI voice set (gpt-4o-mini-tts). tts-1/tts-1-hd accept the classic six
# (alloy, echo, fable, onyx, nova, shimmer); eleven_* lanes take ElevenLabs
# voice ids — any explicit voice string is passed through verbatim.
_VOICES = (
    ("alloy", "Alloy", "neutral"),
    ("ash", "Ash", "male"),
    ("ballad", "Ballad", "male"),
    ("coral", "Coral", "female"),
    ("echo", "Echo", "male"),
    ("fable", "Fable", "neutral"),
    ("onyx", "Onyx", "male"),
    ("nova", "Nova", "female"),
    ("sage", "Sage", "female"),
    ("shimmer", "Shimmer", "female"),
    ("verse", "Verse", "male"),
)

# Hermes output format -> OpenAI speech ``response_format``. ``ogg`` requests
# ``opus`` (OpenAI's opus is Ogg/Opus) and keeps the .ogg path, exactly like the
# built-in OpenAI TTS path (_tts_response_format_from_path maps .ogg -> opus).
_FORMAT_MAP = {"mp3": "mp3", "wav": "wav", "flac": "flac", "opus": "opus", "ogg": "opus"}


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
    section = _config_section("tts").get(PROVIDER_ID)
    return section if isinstance(section, dict) else {}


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


class ExperientialLabsTTSProvider(TTSProvider):
    """One Experiential Labs key beyond chat: OpenAI-shaped speech synthesis."""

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

    def list_voices(self) -> list[dict[str, Any]]:
        return [{"id": vid, "display": display, "gender": gender} for vid, display, gender in _VOICES]

    def default_voice(self) -> Optional[str]:
        return DEFAULT_VOICE

    @property
    def voice_compatible(self) -> bool:
        # mp3/opus output suits voice-bubble delivery; the gateway converts via
        # ffmpeg when a platform needs a different container.
        return True

    def synthesize(
        self, text: str, output_path: str, *, voice: Optional[str] = None, model: Optional[str] = None,
        speed: Optional[float] = None, format: str = DEFAULT_OUTPUT_FORMAT, **extra: Any,
    ) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("TTS input text is empty")
        api_key = _api_key()
        if not api_key:
            raise ValueError(
                f"{API_KEY_ENV} not set. Add it to ~/.hermes/.env (the same key as the "
                f"experientiallabs chat provider) to use Experiential Labs TTS.")
        scoped = _scoped_config()
        resolved_model = next(
            (c.strip() for c in (model, scoped.get("model")) if isinstance(c, str) and c.strip()),
            DEFAULT_MODEL)
        resolved_voice = next(
            (c.strip() for c in (voice, scoped.get("voice")) if isinstance(c, str) and c.strip()),
            DEFAULT_VOICE)
        fmt = resolve_output_format(format)
        response_format = _FORMAT_MAP.get(fmt, "mp3")

        import httpx

        payload: dict[str, Any] = {
            "model": resolved_model,
            "input": text,
            "voice": resolved_voice,
            "response_format": response_format,
        }
        if speed is not None:
            try:
                rate = float(speed)
            except (TypeError, ValueError):
                rate = 1.0
            if rate != 1.0:
                payload["speed"] = max(0.25, min(4.0, rate))
        instructions = extra.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            payload["instructions"] = instructions.strip()

        url = f"{_base_url()}/audio/speech"
        try:
            with httpx.Client(timeout=httpx.Timeout(_REQUEST_TIMEOUT, connect=_CONNECT_TIMEOUT)) as client:
                resp = client.post(url, json=payload, headers={"Authorization": f"Bearer {api_key}"})
        except Exception as exc:
            timeout_cls = getattr(httpx, "TimeoutException", None)
            if timeout_cls is not None and isinstance(exc, timeout_cls):
                raise RuntimeError(f"{DISPLAY_NAME} TTS timed out ({int(_REQUEST_TIMEOUT)}s)") from exc
            raise RuntimeError(f"{DISPLAY_NAME} TTS connection error: {exc}") from exc
        if resp.status_code >= 400:
            message = _extract_error_message(resp)
            if resp.status_code in (401, 403):
                raise RuntimeError(f"{DISPLAY_NAME} rejected the API key ({resp.status_code}): {message}")
            raise RuntimeError(f"{DISPLAY_NAME} TTS failed ({resp.status_code}): {message}")
        audio = resp.content
        if not audio:
            raise RuntimeError(f"{DISPLAY_NAME} TTS returned no audio bytes for '{resolved_model}'")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio)
        return str(path)


def register(ctx: Any) -> None:
    """Register the Experiential Labs TTS provider (``tts.provider: experientiallabs``)."""
    ctx.register_tts_provider(ExperientialLabsTTSProvider())