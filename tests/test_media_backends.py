"""Smoke tests for the sibling media backends under ``media/``.

These are separate Hermes plugins that ship in this repo but are not part of
the chat provider's package, so the root suite would otherwise never import
them. Each module is loaded straight from its directory and driven through a
stub ``PluginContext`` — the same registrations ``hermes plugins doctor``
exercises.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

MEDIA = pathlib.Path(__file__).resolve().parents[1] / "media"
BACKENDS = ("image-gen-experientiallabs", "tts-experientiallabs", "stt-experientiallabs")


_LOADED: dict[str, Any] = {}


def _load(dirname: str):
    cached = _LOADED.get(dirname)
    if cached is not None:
        return cached
    path = MEDIA / dirname / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        f"explabs_media_{dirname.replace('-', '_')}", path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _LOADED[dirname] = module
    return module


class _Ctx:
    """Captures registrations; mirrors the PluginContext surface used here."""

    def __init__(self) -> None:
        self.image_gen = []
        self.tts = []
        self.transcription = []

    def register_image_gen_provider(self, provider) -> None:
        self.image_gen.append(provider)

    def register_tts_provider(self, provider) -> None:
        self.tts.append(provider)

    def register_transcription_provider(self, provider) -> None:
        self.transcription.append(provider)


@pytest.fixture(autouse=True)
def _no_ambient_key(monkeypatch):
    """Availability must be decided by the key alone, not this machine's env."""
    for backend in BACKENDS:
        module = _load(backend)
        monkeypatch.setattr(module, "_secret_from_hermes", lambda: "")
        monkeypatch.delenv(module.API_KEY_ENV, raising=False)
        monkeypatch.delenv(module.API_KEY_FALLBACK_ENV, raising=False)


def test_env_names_are_not_redacted():
    """Guards the literal env names — a scrubbed constant here fails closed."""
    for backend in BACKENDS:
        module = _load(backend)
        assert module.API_KEY_ENV == "EXPLABS_API_KEY"
        assert module.API_KEY_FALLBACK_ENV == "EXPERIENTIALLABS_API_KEY"


@pytest.mark.parametrize(
    "backend,attr",
    [
        ("image-gen-experientiallabs", "image_gen"),
        ("tts-experientiallabs", "tts"),
        ("stt-experientiallabs", "transcription"),
    ],
)
def test_registers_one_provider(backend, attr):
    module = _load(backend)
    ctx = _Ctx()
    module.register(ctx)
    registered = getattr(ctx, attr)
    assert len(registered) == 1
    provider = registered[0]
    assert provider.name == "experientiallabs"
    assert provider.display_name == "Experiential Labs"


def test_unavailable_without_a_key():
    for backend in BACKENDS:
        module = _load(backend)
        ctx = _Ctx()
        module.register(ctx)
        provider = next(v for v in vars(ctx).values() if isinstance(v, list) and v)[0]
        assert provider.is_available() is False


def test_tts_catalog_and_voice_defaults():
    module = _load("tts-experientiallabs")
    ctx = _Ctx()
    module.register(ctx)
    provider = ctx.tts[0]
    models = provider.list_models()
    assert models and all(isinstance(m.get("id"), str) for m in models)
    assert provider.default_model() == module.DEFAULT_MODEL
    voices = provider.list_voices()
    assert voices and any(v["id"] == provider.default_voice() for v in voices)


def test_image_catalog_falls_back_offline(monkeypatch):
    module = _load("image-gen-experientiallabs")
    monkeypatch.setattr(module, "_live_rows", lambda base_url: [])
    ctx = _Ctx()
    module.register(ctx)
    provider = ctx.image_gen[0]
    ids = [m["id"] for m in provider.list_models()]
    assert ids and provider.default_model() == module.DEFAULT_MODEL
    assert provider.capabilities()["max_reference_images"] >= 1


def test_stt_catalog_non_empty():
    module = _load("stt-experientiallabs")
    ctx = _Ctx()
    module.register(ctx)
    provider = ctx.transcription[0]
    assert provider.list_models()
    assert provider.default_model() in {m["id"] for m in provider.list_models()}
