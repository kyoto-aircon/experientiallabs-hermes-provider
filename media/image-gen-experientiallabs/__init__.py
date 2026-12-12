"""Experiential Labs image generation backend (OpenAI Images API shape).

Serves ``POST /v1/images/generations`` (text-to-image) and ``POST /v1/images/edits``
(multipart ``image``, optional ``mask``) on the Experiential Labs gateway with the
same ``EXPLABS_API_KEY`` the ``experientiallabs-hermes-provider`` chat provider uses. Only
models whose public catalog ``output_modalities`` include ``image`` are offered;
the picker list comes from the keyless ``GET /api/models?limit=1000`` catalog and
fails open to a curated snapshot when the gateway is unreachable.

Self-contained sibling of the chat provider: at module load it imports only
stdlib plus Hermes' image-gen provider contract (``agent.image_gen_provider``,
the same seam the bundled ``plugins/image_gen/openrouter`` backend uses);
``httpx`` and Hermes config/accounting helpers import lazily inside call paths.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    save_b64_image,
    save_url_image,
    success_response,
)

logger = logging.getLogger(__name__)

PROVIDER_ID = "experientiallabs"
DISPLAY_NAME = "Experiential Labs"
DEFAULT_BASE_URL = "https://api.experientiallabs.ai/v1"
API_KEY_ENV = "EXPLABS_API_KEY"
API_KEY_FALLBACK_ENV = "EXPERIENTIALLABS_API_KEY"
BASE_URL_ENV = "EXPLABS_BASE_URL"
MODEL_ENV = "EXPLABS_IMAGE_MODEL"
SIZE_ENV = "EXPLABS_IMAGE_SIZE"

# Catalog-attested default (GET /api/models, output_modalities includes "image"):
# OpenAI Images API native, supports generations AND edits, b64_json output.
DEFAULT_MODEL = "gpt-image-1"

_REQUEST_TIMEOUT = 300.0  # per image call; quality-first rows can run past 3 minutes
_CONNECT_TIMEOUT = 20.0
_CATALOG_TIMEOUT = 10.0
_CATALOG_TTL = 300.0
_MAX_EDIT_IMAGES = 1  # gateway contract: one multipart ``image`` per edit

# Semantic aspect -> OpenAI ``size`` for the gpt-image family (the default lane).
_OPENAI_SIZES = {"landscape": "1536x1024", "square": "1024x1024", "portrait": "1024x1536"}
_DALLE3_SIZES = {"landscape": "1792x1024", "square": "1024x1024", "portrait": "1024x1792"}
_SIZE_RE = re.compile(r"^\d{2,5}x\d{2,5}$")
_GPT_IMAGE_QUALITY = ("auto", "low", "medium", "high")

# Curated metadata for well-known catalog rows. ``sizes`` maps semantic aspects to
# exact ``size`` values; ``quality`` is the accepted enum (empty = knob unsupported);
# ``max_n`` caps batching; ``edits`` False means the model is text-to-image only.
# Unknown ids still work: default size mapping, knobs dropped, edits attempted.
_KNOWN_MODELS: dict[str, dict[str, Any]] = {
    "gpt-image-1": {
        "display": "GPT Image 1", "strengths": "Default; generations + edits; transparent background",
        "sizes": _OPENAI_SIZES, "quality": _GPT_IMAGE_QUALITY, "max_n": 10, "edits": True,
        "background": ("auto", "transparent", "opaque"), "output_format": ("png", "jpeg", "webp"),
    },
    "gpt-image-1-mini": {
        "display": "GPT Image 1 Mini", "strengths": "Cheaper gpt-image lane; generations + edits",
        "sizes": _OPENAI_SIZES, "quality": _GPT_IMAGE_QUALITY, "max_n": 10, "edits": True,
        "background": ("auto", "transparent", "opaque"), "output_format": ("png", "jpeg", "webp"),
    },
    "gpt-image-1.5": {
        "display": "GPT Image 1.5", "strengths": "Newer gpt-image lane; generations + edits",
        "sizes": _OPENAI_SIZES, "quality": _GPT_IMAGE_QUALITY, "max_n": 10, "edits": True,
        "background": ("auto", "transparent", "opaque"), "output_format": ("png", "jpeg", "webp"),
    },
    "gpt-image-2": {
        "display": "GPT Image 2", "strengths": "Highest-fidelity gpt-image lane; generations + edits",
        "sizes": _OPENAI_SIZES, "quality": _GPT_IMAGE_QUALITY, "max_n": 10, "edits": True,
        "background": ("auto", "transparent", "opaque"), "output_format": ("png", "jpeg", "webp"),
    },
    "dall-e-3": {
        "display": "DALL-E 3", "strengths": "Text-to-image only; standard/hd quality",
        "sizes": _DALLE3_SIZES, "quality": ("standard", "hd"), "max_n": 1, "edits": False,
    },
    "dall-e-2": {
        "display": "DALL-E 2", "strengths": "Legacy; edits + variations; square sizes only",
        "sizes": {"landscape": "1024x1024", "square": "1024x1024", "portrait": "1024x1024"},
        "quality": (), "max_n": 10, "edits": True,
    },
    "flux-kontext-pro": {
        "display": "FLUX Kontext Pro", "strengths": "Image-input editing lane (Fireworks)",
        "sizes": _OPENAI_SIZES, "quality": (), "max_n": 1, "edits": True,
    },
    "flux-kontext-max": {
        "display": "FLUX Kontext Max", "strengths": "Highest-fidelity Kontext editing lane",
        "sizes": _OPENAI_SIZES, "quality": (), "max_n": 1, "edits": True,
    },
    "gemini-3-pro-image": {
        "display": "Nano Banana Pro (Gemini 3 Pro Image)", "strengths": "Image-input lane; strong layout adherence",
        "sizes": _OPENAI_SIZES, "quality": (), "max_n": 1, "edits": True,
    },
}

# Offline picker snapshot (catalog-attested slugs) when the keyless catalog is unreachable.
_FALLBACK_IDS = (
    DEFAULT_MODEL, "gpt-image-1-mini", "gpt-image-2", "dall-e-3",
    "flux-kontext-pro", "gemini-3-pro-image",
)

_MEDIA_TYPE_EXTENSIONS = {
    "image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg",
    "image/webp": "webp", "image/gif": "gif",
}

# (base_url) -> (fetched_at, rows). Empty results are cached too so an unreachable
# gateway is not re-probed on every picker paint within the TTL.
_CATALOG_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


# ---------------------------------------------------------------------------
# Credentials / config (fail open; secrets stay in env/.env, never in settings)
# ---------------------------------------------------------------------------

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
    """Hermes' shared secret resolver (profile scope, ``.env``, credential pool)."""
    try:
        from tools.tool_backend_helpers import resolve_provider_secret
        return str(resolve_provider_secret(API_KEY_ENV, PROVIDER_ID) or "").strip()
    except Exception:
        return ""


def _api_key() -> str:
    """``EXPLABS_API_KEY`` (primary) / ``EXPERIENTIALLABS_API_KEY`` (fallback), then
    Hermes' shared secret resolver (profile scope, ``.env``, credential pool)."""
    key = _scoped_env(API_KEY_ENV) or _scoped_env(API_KEY_FALLBACK_ENV)
    if key:
        return key
    return _secret_from_hermes()


def _base_url() -> str:
    """Serving base (includes ``/v1``); ``EXPLABS_BASE_URL`` overrides, same as chat."""
    return (_scoped_env(BASE_URL_ENV) or DEFAULT_BASE_URL).strip().rstrip("/")


def _config_section(name: str) -> dict[str, Any]:
    """One top-level config.yaml section; ``{}`` on any failure (never raises)."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        section = cfg.get(name) if isinstance(cfg, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _scoped_config() -> dict[str, Any]:
    section = _config_section("image_gen").get(PROVIDER_ID)
    return section if isinstance(section, dict) else {}


def _error_factory(aspect: str, *, model: str = "", prompt: str = ""):
    def fail(error: str, error_type: str, **override: Any) -> dict[str, Any]:
        kwargs = dict(provider=PROVIDER_ID, model=model, prompt=prompt, aspect_ratio=aspect)
        kwargs.update(override)
        return error_response(error=error, error_type=error_type, **kwargs)
    return fail


# ---------------------------------------------------------------------------
# Keyless catalog (picker only — never on the generate hot path)
# ---------------------------------------------------------------------------

def _catalog_root(base_url: str) -> str:
    return base_url[:-3] if base_url.endswith("/v1") else base_url


def _fetch_image_rows(base_url: str) -> list[dict[str, Any]]:
    """Image-output rows from the public catalog; raises on HTTP/parse failure."""
    import httpx

    resp = httpx.get(f"{_catalog_root(base_url)}/api/models?limit=1000", timeout=_CATALOG_TIMEOUT)
    if resp.status_code >= 400:
        raise RuntimeError(f"catalog HTTP {resp.status_code}")
    body = resp.json()
    rows: list[dict[str, Any]] = []
    for entry in (body.get("models") if isinstance(body, dict) else None) or []:
        model = entry.get("model") if isinstance(entry, dict) else None
        if not isinstance(model, dict):
            continue
        slug = model.get("slug")
        if not isinstance(slug, str) or not slug.strip():
            continue
        if "image" not in (model.get("output_modalities") or []):
            continue
        if model.get("status") not in (None, "active"):
            continue
        rows.append({
            "id": slug.strip(),
            "display": model.get("display_name") or slug.strip(),
            "input_modalities": model.get("input_modalities") or [],
        })
    return rows


def _live_rows(base_url: str) -> list[dict[str, Any]]:
    cached = _CATALOG_CACHE.get(base_url)
    if cached is not None and time.monotonic() - cached[0] < _CATALOG_TTL:
        return cached[1]
    try:
        rows = _fetch_image_rows(base_url)
    except Exception as exc:
        logger.debug("%s image catalog unavailable: %s", PROVIDER_ID, exc)
        rows = []
    _CATALOG_CACHE[base_url] = (time.monotonic(), rows)
    return rows


# ---------------------------------------------------------------------------
# Request shaping (pure builders — unit-testable without I/O)
# ---------------------------------------------------------------------------

def _model_meta(model_id: str) -> dict[str, Any]:
    return _KNOWN_MODELS.get(model_id, {})


def _resolve_size(model_id: str, aspect: str, explicit: Any, notes: list[str]) -> str:
    """Exact ``size``: explicit kwarg/env/scoped config wins (validated), else the
    per-model semantic mapping (default OpenAI sizes for unknown models)."""
    meta = _model_meta(model_id)
    sizes = meta.get("sizes") or _OPENAI_SIZES
    for candidate in (explicit, os.environ.get(SIZE_ENV), _scoped_config().get("size")):
        if isinstance(candidate, str) and candidate.strip():
            value = candidate.strip()
            if _SIZE_RE.match(value):
                return value
            notes.append(f"size '{value}' is not WxH; used the '{aspect}' mapping instead")
            break
    return sizes.get(aspect, _OPENAI_SIZES["square"])


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _resolve_n(model_id: str, explicit: Any, notes: list[str]) -> Optional[int]:
    count = _coerce_int(explicit if explicit is not None else _scoped_config().get("n"))
    if count is None or count <= 1:
        return None
    max_n = int(_model_meta(model_id).get("max_n") or 1)
    if count > max_n:
        notes.append(f"n={count} exceeds this model's cap of {max_n}; clamped")
    return max(1, min(count, max_n))


def _resolve_enum(
    name: str, model_id: str, explicit: Any, notes: list[str], allowed: tuple[str, ...],
) -> Optional[str]:
    value = explicit if explicit is not None else _scoped_config().get(name)
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    if not allowed:
        notes.append(f"'{name}' is not supported by this model; dropped")
        return None
    if value not in allowed:
        notes.append(f"'{name}={value}' is not valid for this model (accepts {', '.join(allowed)}); dropped")
        return None
    return value


def _build_generations_payload(
    *, model_id: str, prompt: str, aspect: str, kwargs: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """``/images/generations`` JSON body + notes. Optional knobs are sent only when
    explicitly requested AND the curated model metadata accepts them."""
    meta = _model_meta(model_id)
    notes: list[str] = []
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "size": _resolve_size(model_id, aspect, kwargs.get("size"), notes),
    }
    count = _resolve_n(model_id, kwargs.get("n"), notes)
    if count:
        payload["n"] = count
    quality = _resolve_enum("quality", model_id, kwargs.get("quality"), notes, tuple(meta.get("quality") or ()))
    if quality:
        payload["quality"] = quality
    background = _resolve_enum(
        "background", model_id, kwargs.get("background"), notes, tuple(meta.get("background") or ()))
    if background:
        payload["background"] = background
    output_format = _resolve_enum(
        "output_format", model_id, kwargs.get("output_format"), notes, tuple(meta.get("output_format") or ()))
    if output_format:
        payload["output_format"] = output_format
    compression = _coerce_int(kwargs.get("output_compression"))
    if compression is not None:
        if meta.get("output_format"):  # gpt-image family only
            payload["output_compression"] = max(0, min(100, compression))
        else:
            notes.append("'output_compression' is not supported by this model; dropped")
    return payload, notes


def _extension_for(media_type: Any, fallback: str = "png") -> str:
    if isinstance(media_type, str):
        return _MEDIA_TYPE_EXTENSIONS.get(media_type.split(";", 1)[0].strip().lower(), fallback)
    return fallback


def _model_slug(model_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in model_id)


def _read_source_bytes(ref: str) -> Optional[tuple[bytes, str, str]]:
    """``(bytes, filename, mime)`` for a local path / http(s) URL / data URI; None
    when unreadable. Local reads go through Hermes' credential-read guard."""
    ref = str(ref or "").strip()
    if not ref:
        return None
    if ref.startswith("data:"):
        header, _, data = ref.partition(",")
        mime = header[5:].split(";", 1)[0] or "image/png"
        try:
            return base64.b64decode(data), f"source.{_extension_for(mime)}", mime
        except Exception:
            return None
    if ref.startswith(("http://", "https://")):
        import httpx
        try:
            resp = httpx.get(ref, timeout=60.0, follow_redirects=True)
            if resp.status_code >= 400 or not resp.content:
                return None
            mime = (resp.headers.get("content-type") or "image/png").split(";", 1)[0].strip()
            name = ref.rsplit("/", 1)[-1].split("?", 1)[0] or f"source.{_extension_for(mime)}"
            return resp.content, name, mime
        except Exception:
            return None
    from agent.file_safety import raise_if_read_blocked
    raise_if_read_blocked(ref)
    path = Path(ref)
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return raw, path.name, mime


def _extract_error_message(resp: Any) -> str:
    """OpenAI-shape ``{"error": {"message"}}`` else the first 300 chars of the body."""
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


def _record_usage(usage: Any, model: str, base_url: str) -> None:
    """Token-metered image calls bill like chat completions; record against the
    ambient session exactly like the bundled backends. Best-effort, never raises."""
    if not usage:
        return
    try:
        from types import SimpleNamespace
        from agent.aux_accounting import record_aux_usage
        record_aux_usage(
            SimpleNamespace(model=model, usage=usage), "image_generation",
            provider=PROVIDER_ID, base_url=base_url)
    except Exception as exc:
        logger.debug("%s image usage recording skipped: %s", PROVIDER_ID, exc)


def _transport_failure(exc: Exception, httpx: Any, label: str) -> dict[str, str]:
    timeout_cls = getattr(httpx, "TimeoutException", None)
    if timeout_cls is not None and isinstance(exc, timeout_cls):
        return {"error": f"{label} image generation timed out ({int(_REQUEST_TIMEOUT)}s)", "error_type": "timeout"}
    return {"error": f"{label} connection error: {exc}", "error_type": "connection_error"}


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

class ExperientialLabsImageProvider(ImageGenProvider):
    """One Experiential Labs key beyond chat: OpenAI Images API on the gateway."""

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

    def capabilities(self) -> dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": _MAX_EDIT_IMAGES}

    def default_model(self) -> Optional[str]:
        return DEFAULT_MODEL

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "Experiential Labs (image)",
            "badge": "paid",
            "tag": "gpt-image-1, DALL-E, FLUX Kontext, Nano Banana & more via the gateway; uses EXPLABS_API_KEY",
            "env_vars": [{
                "key": API_KEY_ENV,
                "prompt": "Experiential Labs API key",
                "url": "https://platform.experientiallabs.ai",
            }],
        }

    def list_models(self) -> list[dict[str, Any]]:
        rows = _live_rows(_base_url())
        if not rows:
            rows = [{"id": slug, "display": _model_meta(slug).get("display", slug)} for slug in _FALLBACK_IDS]
        out: list[dict[str, Any]] = []
        for row in rows:
            meta = _model_meta(row["id"])
            out.append({
                "id": row["id"],
                "display": meta.get("display") or row.get("display") or row["id"],
                "strengths": meta.get("strengths", "Image-output model (Experiential Labs catalog)"),
            })
        out.sort(key=lambda m: (m["id"] != DEFAULT_MODEL, m["id"] not in _KNOWN_MODELS, m["id"]))
        return out

    def _resolve_model(self, explicit: Any) -> str:
        """kwarg → ``EXPLABS_IMAGE_MODEL`` → ``image_gen.experientiallabs.model`` →
        ``image_gen.model`` → catalog default. Explicit picks are exact (no fallback chain)."""
        scoped = _scoped_config()
        top_model = _config_section("image_gen").get("model")
        for candidate in (explicit, os.environ.get(MODEL_ENV), scoped.get("model"), top_model):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return DEFAULT_MODEL

    def _save_entry(self, entry: dict[str, Any], prefix: str) -> Optional[str]:
        b64 = entry.get("b64_json")
        if isinstance(b64, str) and b64.strip():
            return str(save_b64_image(b64, prefix=prefix, extension=_extension_for(entry.get("media_type"))))
        url = entry.get("url")
        if isinstance(url, str) and url.strip():
            try:
                return str(save_url_image(url.strip(), prefix=prefix))
            except Exception as exc:
                logger.warning("%s image URL could not be cached (%s); using bare URL", PROVIDER_ID, exc)
                return url.strip()
        return None

    def _finish(
        self, resp: Any, *, model_id: str, prompt: str, aspect: str, modality: str,
        endpoint: str, payload: dict[str, Any], notes: list[str], base_url: str,
    ) -> dict[str, Any]:
        fail = _error_factory(aspect, model=model_id, prompt=prompt)
        if resp.status_code >= 400:
            message = _extract_error_message(resp)
            status = resp.status_code
            logger.error("%s image %s failed (%s) on %s: %s", PROVIDER_ID, endpoint, status, model_id, message)
            if status in (401, 403):
                return fail(f"{DISPLAY_NAME} rejected the API key ({status}): {message}", "auth_error")
            if status == 404:
                return fail(
                    f"Model '{model_id}' was not found on the gateway's Images API ({status}): {message}. "
                    f"Pick a catalog image-output model (GET {_catalog_root(base_url)}/api/models).",
                    "model_access")
            return fail(f"{DISPLAY_NAME} image generation failed ({status}): {message}", "api_error")
        try:
            body = resp.json()
        except Exception as exc:
            return fail(f"{DISPLAY_NAME} returned invalid JSON: {exc}", "invalid_response")
        if not isinstance(body, dict):
            return fail(f"{DISPLAY_NAME} returned an unexpected response shape.", "invalid_response")
        # The gateway billed this call on HTTP 200 whether or not an image came back.
        _record_usage(body.get("usage"), model_id, base_url)
        entries = [e for e in (body.get("data") or []) if isinstance(e, dict)]
        if not entries:
            return fail(f"{DISPLAY_NAME} returned no image data for '{model_id}'.", "empty_response")
        prefix = f"{PROVIDER_ID}_{_model_slug(model_id)}"
        try:
            saved = [p for p in (self._save_entry(e, prefix) for e in entries) if p]
        except Exception as exc:
            return fail(f"Could not save generated image: {exc}", "io_error")
        if not saved:
            return fail(f"{DISPLAY_NAME} response carried neither b64_json nor url.", "empty_response")
        extra: dict[str, Any] = {"endpoint": endpoint, "size": payload.get("size")}
        if payload.get("n"):
            extra["n"] = payload["n"]
        if len(saved) > 1:
            extra["additional_images"] = saved[1:]
        if notes:
            extra["notes"] = notes
        usage_raw = body.get("usage")
        usage = usage_raw if isinstance(usage_raw, dict) else {}
        if isinstance(usage.get("cost"), (int, float)):
            extra["cost_usd"] = usage["cost"]
        if isinstance(usage.get("total_tokens"), int):
            extra["total_tokens"] = usage["total_tokens"]
        return success_response(
            image=saved[0], model=model_id, prompt=prompt, aspect_ratio=aspect,
            provider=PROVIDER_ID, modality=modality, extra=extra)

    def generate(
        self, prompt: str, aspect_ratio: str = DEFAULT_ASPECT_RATIO, *,
        image_url: Optional[str] = None, reference_image_urls: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        aspect = resolve_aspect_ratio(aspect_ratio)
        fail = _error_factory(aspect)
        if not isinstance(prompt, str) or not prompt.strip():
            return fail("Prompt is required and must be a non-empty string", "invalid_argument")
        prompt = prompt.strip()
        api_key = _api_key()
        if not api_key:
            return fail(
                f"No {DISPLAY_NAME} credentials found. Set {API_KEY_ENV} in ~/.hermes/.env "
                f"(the same key as the experientiallabs chat provider).",
                "missing_api_key")
        base_url = _base_url()
        model_id = self._resolve_model(kwargs.get("model"))
        fail = _error_factory(aspect, model=model_id, prompt=prompt)

        sources: list[str] = []
        if isinstance(image_url, str) and image_url.strip():
            sources.append(image_url.strip())
        for ref in (kwargs.get("reference_images") or []):
            sources.append(str(ref))
        for ref in (reference_image_urls or []):
            if isinstance(ref, str) and ref.strip():
                sources.append(ref.strip())

        headers = {"Authorization": f"Bearer {api_key}"}
        import httpx

        if sources:
            meta = _model_meta(model_id)
            if meta.get("edits") is False:
                return fail(
                    f"Model '{model_id}' is text-to-image only on this gateway; "
                    f"pick an edit-capable model (e.g. {DEFAULT_MODEL}) for image input.",
                    "invalid_argument")
            readable: list[tuple[bytes, str, str]] = []
            unreadable: list[str] = []
            try:
                for ref in sources[:_MAX_EDIT_IMAGES]:
                    part = _read_source_bytes(ref)
                    if part:
                        readable.append(part)
                    else:
                        unreadable.append(str(ref))
            except Exception as exc:
                return fail(f"Could not load the source image: {exc}", "io_error")
            if not readable:
                # An edit with no readable source must not silently bill a text-to-image picture.
                return fail(
                    "Could not read the source image(s) requested for editing: "
                    + ", ".join(unreadable) + ". Refusing to silently fall back to text-to-image.",
                    "io_error")
            notes: list[str] = []
            if len(sources) > _MAX_EDIT_IMAGES:
                notes.append(
                    f"{len(sources)} source images supplied; the gateway edit endpoint takes "
                    f"{_MAX_EDIT_IMAGES}; extras dropped")
            if unreadable:
                notes.append(f"dropped unreadable source image(s): {', '.join(unreadable)}")
            raw, filename, mime = readable[0]
            data: dict[str, Any] = {
                "model": model_id,
                "prompt": prompt,
                "size": _resolve_size(model_id, aspect, kwargs.get("size"), notes),
            }
            count = _resolve_n(model_id, kwargs.get("n"), notes)
            if count:
                data["n"] = str(count)
            files: dict[str, Any] = {"image": (filename, raw, mime)}
            mask_ref = kwargs.get("mask")
            if isinstance(mask_ref, str) and mask_ref.strip():
                try:
                    mask = _read_source_bytes(mask_ref.strip())
                except Exception:
                    mask = None
                if mask:
                    files["mask"] = mask
                else:
                    notes.append("mask could not be read; sent the edit without it")
            try:
                with httpx.Client(timeout=httpx.Timeout(_REQUEST_TIMEOUT, connect=_CONNECT_TIMEOUT)) as client:
                    resp = client.post(f"{base_url}/images/edits", data=data, files=files, headers=headers)
            except Exception as exc:
                verdict = _transport_failure(exc, httpx, DISPLAY_NAME)
                return fail(verdict["error"], verdict["error_type"])
            return self._finish(
                resp, model_id=model_id, prompt=prompt, aspect=aspect, modality="image",
                endpoint="images/edits", payload=data, notes=notes, base_url=base_url)

        payload, notes = _build_generations_payload(
            model_id=model_id, prompt=prompt, aspect=aspect, kwargs=kwargs)
        try:
            with httpx.Client(timeout=httpx.Timeout(_REQUEST_TIMEOUT, connect=_CONNECT_TIMEOUT)) as client:
                resp = client.post(f"{base_url}/images/generations", json=payload, headers=headers)
        except Exception as exc:
            verdict = _transport_failure(exc, httpx, DISPLAY_NAME)
            return fail(verdict["error"], verdict["error_type"])
        return self._finish(
            resp, model_id=model_id, prompt=prompt, aspect=aspect, modality="text",
            endpoint="images/generations", payload=payload, notes=notes, base_url=base_url)


def register(ctx: Any) -> None:
    """Register the Experiential Labs image gen provider (``image_gen.provider: experientiallabs``)."""
    ctx.register_image_gen_provider(ExperientialLabsImageProvider())