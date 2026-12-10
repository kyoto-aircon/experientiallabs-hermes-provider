"""Offline contract tests for the opt-in Responses wire (plan-v0.8 W5).

Default OFF: ``api_mode_for_model`` answers None for every model, so the
chat wire is unchanged. Knob ON: only OpenAI-family chat slugs ride
``codex_responses``; everything else stays None. Malformed settings fail
open to OFF. The settings reader is monkeypatched exactly like
``test_account_usage.py`` — no test reads the real config or network.

Floor-safe (CI runs v0.21.6): the hook override is never called on old
cores, ``responses_*`` dataclass fields are asserted only when present,
and post-floor core seams are ``importorskip``-guarded.
"""

from __future__ import annotations

import sys

import pytest

# OpenAI-family chat slugs sampled from the live serving catalog
# (GET /v1/models, 2026-11-20) plus the curated fallbacks' OpenAI entries.
OPENAI_CHAT_SLUGS = [
    "gpt-6-luna",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-5.6-sol",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.3-codex",
    "gpt-5.2",
    "gpt-5.1-codex-max",
    "gpt-5",
    "gpt-5-mini",
    "gpt-5-nano",
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-3.5-turbo-16k",
    "gpt-chat-latest",
    "gpt-latest",
    "gpt-mini-latest",
    "gpt-oss-120b",
    "gpt-oss-20b",
]

# Non-OpenAI slugs (fallbacks, aux ladder, other gateway families) — these
# must NEVER ride the Responses wire, knob on or off.
NON_OPENAI_SLUGS = [
    "deepseek-v4-flash",
    "deepseek-r1-0528",
    "claude-haiku-4.5",
    "claude-sonnet-4.5",
    "gemma-4-26b-a4b-it",
    "gemini-4-neon",
    "glm-5.3-flash",
    "qwen3.8-27b",
    "hy4",
    "o3",
    "o4-mini",
    "o1",
]

# Non-chat OpenAI families sharing the prefix (live catalog 2026-11-20):
# image generation, realtime/audio, transcription/TTS, instruct completions.
NON_CHAT_OPENAI_SLUGS = [
    "gpt-image-1",
    "gpt-image-1-mini",
    "gpt-image-2.5-flare",
    "gpt-5-image",
    "chatgpt-image-latest",
    "gpt-4o-transcribe",
    "gpt-4o-transcribe-diarize",
    "gpt-4o-mini-transcribe",
    "gpt-4o-mini-tts",
    "gpt-4o-audio-preview",
    "gpt-audio-1.5",
    "gpt-realtime-2.1",
    "gpt-4o-realtime-preview",
    "gpt-transcribe",
    "gpt-live-transcribe",
    "gpt-offline-whisper-1",
    "gpt-3.5-turbo-instruct",
    "gpt-35-turbo-instruct-0914",
]

ALL_SLUGS = OPENAI_CHAT_SLUGS + NON_OPENAI_SLUGS + NON_CHAT_OPENAI_SLUGS


def _settings_config(value):
    """A config dict whose plugin settings block carries ``responses_wire``."""
    return {
        "plugins": {
            "entries": {
                "experientiallabs-hermes-provider": {"settings": {"responses_wire": value}}
            }
        }
    }


@pytest.fixture(scope="module")
def profile(plugin):
    """The WORKTREE profile instance, not the registry-resolved one.

    Overrides conftest's ``profile`` fixture for this module: on dev machines
    Hermes' provider discovery also loads the live ~/.hermes install of this
    same plugin, and the registry may resolve to that older copy — which
    would make these tests exercise code this branch does not ship. The
    worktree module's own instance is exactly what this branch registers.
    """
    return plugin.experientiallabs


@pytest.fixture
def knob(monkeypatch):
    """Set the ``responses_wire`` setting the lazy reader will see."""
    import hermes_cli.config as config_mod

    def _set(value):
        monkeypatch.setattr(
            config_mod, "load_config_readonly", lambda: _settings_config(value)
        )

    return _set


@pytest.fixture
def config_loader(monkeypatch):
    """Replace the whole readonly config document (arbitrary shapes)."""
    import hermes_cli.config as config_mod

    def _set(config):
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: config)

    return _set


class TestFamilyRule:
    """The pure id-only family decision (no settings, no I/O)."""

    @pytest.mark.parametrize("slug", OPENAI_CHAT_SLUGS)
    def test_openai_chat_slugs_match(self, plugin, slug):
        assert plugin.responses_wire.is_responses_family_slug(slug) is True

    @pytest.mark.parametrize("slug", NON_OPENAI_SLUGS)
    def test_non_openai_slugs_do_not_match(self, plugin, slug):
        assert plugin.responses_wire.is_responses_family_slug(slug) is False

    @pytest.mark.parametrize("slug", NON_CHAT_OPENAI_SLUGS)
    def test_non_chat_openai_families_do_not_match(self, plugin, slug):
        assert plugin.responses_wire.is_responses_family_slug(slug) is False

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("openai/gpt-6-luna", True),  # vendor prefix stripped
            ("GPT-6-Luna", True),  # case-insensitive
            ("  gpt-6-luna  ", True),  # whitespace trimmed
            ("gpt-6-luna:free", True),  # promo variant rides the base wire
            ("gpt-6-luna:fast", True),
            ("gpt-5.6-sol:online", True),
            ("gpt-6-astra-900k", True),  # Hermes picker context alias
            ("openai/gpt-4o-mini:free", True),
            ("gpt", False),  # no family dash
            ("chatgpt", False),
            ("gpt6-luna", False),
            ("agpt-6-luna", False),  # prefix must be at the start
            ("", False),
            (None, False),
            (123, False),  # non-str fails open
        ],
    )
    def test_normalization(self, plugin, raw, expected):
        assert plugin.responses_wire.is_responses_family_slug(raw) is expected

    def test_chatgpt_chat_prefix_matches(self, plugin):
        # chatgpt-* chat slugs (e.g. chatgpt-4o-latest) are in scope; the only
        # chatgpt-* row in the live catalog today is the image model, excluded.
        assert plugin.responses_wire.is_responses_family_slug("chatgpt-4o-latest") is True


class TestKnobOff:
    """Default OFF: the hook answers None for EVERY model (chat wire unchanged)."""

    @pytest.mark.parametrize("slug", ALL_SLUGS)
    def test_none_for_every_model_without_settings(self, profile, config_loader, slug):
        config_loader({})
        assert profile.api_mode_for_model(slug) is None

    @pytest.mark.parametrize("slug", ALL_SLUGS)
    def test_none_for_every_model_with_knob_false(self, profile, knob, slug):
        knob(False)
        assert profile.api_mode_for_model(slug) is None

    def test_none_with_resolution_time_api_key(self, profile, knob):
        # A string api_key (resolution-time caller) must not change the answer.
        knob(False)
        assert profile.api_mode_for_model("gpt-6-luna", api_key="test-key") is None

    def test_static_api_mode_stays_chat(self, profile, knob):
        knob(False)
        assert profile.api_mode == "chat_completions"

    def test_enabled_reader_is_false_without_settings(self, plugin, config_loader):
        config_loader({})
        assert plugin.responses_wire.responses_wire_enabled() is False


class TestKnobOn:
    """Knob ON: OpenAI chat slugs get codex_responses; everything else None."""

    @pytest.mark.parametrize("slug", OPENAI_CHAT_SLUGS)
    def test_openai_slugs_get_responses(self, profile, knob, slug):
        knob(True)
        assert profile.api_mode_for_model(slug) == "codex_responses"

    @pytest.mark.parametrize("slug", NON_OPENAI_SLUGS + NON_CHAT_OPENAI_SLUGS)
    def test_other_slugs_stay_none(self, profile, knob, slug):
        knob(True)
        assert profile.api_mode_for_model(slug) is None

    def test_variants_and_vendor_prefixes_ride_responses(self, profile, knob):
        knob(True)
        for slug in ("gpt-6-luna:free", "gpt-5.6-sol:fast", "openai/gpt-6-astra"):
            assert profile.api_mode_for_model(slug) == "codex_responses"

    def test_api_key_is_ignored_id_alone_decides(self, profile, knob):
        knob(True)
        assert profile.api_mode_for_model("gpt-6-luna", api_key="test-key") == "codex_responses"
        assert profile.api_mode_for_model("deepseek-v4-flash", api_key="test-key") is None

    def test_static_api_mode_stays_chat(self, profile, knob):
        # The knob routes per model; the declared static wire is unchanged.
        knob(True)
        assert profile.api_mode == "chat_completions"

    def test_core_model_api_mode_seam(self, profile, knob):
        # The ONE guard core consults (resolution, /model, resume, agent init).
        hooks = pytest.importorskip("agent.provider_route_hooks")
        knob(True)
        assert hooks.model_api_mode(profile, "gpt-6-luna") == "codex_responses"
        assert hooks.model_api_mode(profile, "claude-haiku-4.5") is None
        knob(False)
        assert hooks.model_api_mode(profile, "gpt-6-luna") is None


class TestFailOpen:
    """Malformed settings / loader failures keep the chat wire (OFF)."""

    @pytest.mark.parametrize("value", ["true", "yes", "on", 1, 0, None, [], {}])
    def test_non_bool_values_fail_open(self, profile, knob, value):
        # Only a literal True enables the wire; anything else is OFF.
        knob(value)
        assert profile.api_mode_for_model("gpt-6-luna") is None

    @pytest.mark.parametrize(
        "config",
        [
            None,
            [],
            "not-a-mapping",
            {"plugins": None},
            {"plugins": "not-a-mapping"},
            {"plugins": {"entries": None}},
            {"plugins": {"entries": {"experientiallabs-hermes-provider": None}}},
            {"plugins": {"entries": {"experientiallabs-hermes-provider": {}}}},
            {"plugins": {"entries": {"experientiallabs-hermes-provider": {"settings": None}}}},
            {"plugins": {"entries": {"experientiallabs-hermes-provider": {"settings": []}}}},
            {"plugins": {"entries": {"other-plugin": {"settings": {"responses_wire": True}}}}},
        ],
    )
    def test_malformed_config_shapes_fail_open(self, profile, config_loader, config):
        config_loader(config)
        assert profile.api_mode_for_model("gpt-6-luna") is None

    def test_loader_raising_fails_open(self, profile, monkeypatch):
        import hermes_cli.config as config_mod

        def boom():
            raise RuntimeError("config unavailable")

        monkeypatch.setattr(config_mod, "load_config_readonly", boom)
        assert profile.api_mode_for_model("gpt-6-luna") is None

    def test_missing_config_module_fails_open(self, profile, monkeypatch):
        # Floor simulation: a core without the readonly loader (import error).
        monkeypatch.setitem(sys.modules, "hermes_cli.config", None)
        assert profile.api_mode_for_model("gpt-6-luna") is None


class TestHotPathPurity:
    """The hook is pure: id alone, no catalog consult, no network."""

    def test_no_catalog_io(self, profile, plugin, knob, monkeypatch):
        knob(True)
        import importlib

        catalog = importlib.import_module(f"{plugin.__name__}.catalog")

        def forbidden(*args, **kwargs):
            raise AssertionError("api_mode_for_model must not touch the catalog")

        for name in (
            "get_model_entry",
            "get_cached_entries",
            "fetch_v1_catalog",
            "fetch_model_context_live",
            "_load_disk_cache",
        ):
            monkeypatch.setattr(catalog, name, forbidden)
        assert profile.api_mode_for_model("gpt-6-luna") == "codex_responses"
        assert profile.api_mode_for_model("deepseek-v4-flash") is None

    def test_non_openai_never_reads_config(self, profile, monkeypatch):
        # The family check runs first: non-OpenAI ids never touch the loader.
        import hermes_cli.config as config_mod

        def forbidden():
            raise AssertionError("non-OpenAI slug must not read the config")

        monkeypatch.setattr(config_mod, "load_config_readonly", forbidden)
        assert profile.api_mode_for_model("deepseek-v4-flash") is None
        assert profile.api_mode_for_model("claude-haiku-4.5") is None


class TestGuardedProfileFields:
    """Post-floor responses_* fields go through the _OPTIONAL_PROFILE_FIELDS guard."""

    def test_native_compaction_disabled_when_supported(self, profile):
        from providers.base import ProviderProfile

        if "responses_native_compaction" in getattr(
            ProviderProfile, "__dataclass_fields__", {}
        ):
            assert profile.responses_native_compaction is False

    def test_guard_filters_unsupported_fields(self, plugin):
        from providers.base import ProviderProfile

        supported = getattr(ProviderProfile, "__dataclass_fields__", {})
        assert "responses_native_compaction" in plugin._OPTIONAL_PROFILE_FIELDS
        if "responses_native_compaction" not in supported:
            # Floor core: the field must be filtered out of the constructor
            # kwargs (the profile fixture already constructed without raising).
            assert "responses_native_compaction" not in plugin._EXTRA_PROFILE_KWARGS
        else:
            assert plugin._EXTRA_PROFILE_KWARGS["responses_native_compaction"] is False

    def test_other_responses_defaults_match_gateway_contract(self, profile):
        # The verified gateway contract needs NO deviation from these core
        # defaults (see responses_wire.py / plan-w5.md); pin them so a future
        # core default change is a conscious decision, not a silent drift.
        from providers.base import ProviderProfile

        fields = getattr(ProviderProfile, "__dataclass_fields__", {})
        expectations = {
            "responses_replay_item_ids": True,
            "responses_prompt_cache_key": True,
            "responses_issuer_kind": "",
            "responses_trusts_completed_status": True,
            "responses_profile_reasoning": False,
        }
        for name, expected in expectations.items():
            if name in fields:
                assert getattr(profile, name) == expected, name

    def test_hook_override_exists_on_any_core(self, profile):
        from providers.base import ProviderProfile

        base_hook = getattr(ProviderProfile, "api_mode_for_model", None)
        assert type(profile).api_mode_for_model is not base_hook
