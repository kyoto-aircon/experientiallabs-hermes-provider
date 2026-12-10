"""Opt-in OpenAI Responses wire (``/v1/responses``) for Experiential Labs.

Workstream W5 of plan-v0.8: a default-OFF ``responses_wire`` plugin setting
routes OpenAI-family slugs (``gpt-*``, ``chatgpt-*``) onto Hermes'
``codex_responses`` transport so native OpenAI lanes carry encrypted
reasoning end to end (``include=["reasoning.encrypted_content"]`` capture and
replay). Every other model keeps the static ``chat_completions`` wire.

Gateway contract decisions (platform.experientiallabs.ai/llms.txt, verified
2026-11-20; see plan-w5.md for the full research notes):

- The transport always sends ``store: false`` and replays the full ``input``;
  it never sends ``previous_response_id``. The gateway's 30-day continuation
  retention (capture-on only) and its ``zdr_continuation_disabled`` /
  ``previous_response_not_found`` 400s therefore cannot be hit from Hermes.
- ``prompt_cache_key`` stays enabled (the core default): the gateway treats
  it as an affinity hint, which helps keep a conversation on the upstream
  account that sealed its encrypted reasoning items. With the org's
  ``prompt_caching`` policy off the gateway drops it with disclosure — never
  a 400. (AGENTS.md's "not advertised" quirk is about the *chat* wire, where
  it would be an unknown top-level field; on Responses it is standard.)
- Encrypted items are bound to the issuing provider account. A foreign
  replay gets ``invalid_encrypted_content`` and the gateway re-dials once
  with the refused reasoning stripped (``x-gateway-replay-repair`` header).
  Core's URL-derived issuer stamp (``responses_issuer_kind=""``) plus
  exact-model replay matching already drops foreign-*model* blobs before
  sending; account switches are the gateway's repair path. No custom issuer
  kind is needed.
- ``responses_native_compaction=False`` (the one guarded constructor
  override): the gateway documents no ``context_management`` support, so
  never send it. Core additionally gates native compaction to direct OpenAI
  routes / trusted proxies, so this is belt-and-braces.
- ``responses_profile_reasoning`` stays False (default): the generic
  transport branch sends ``reasoning={"effort": ..., "summary": "auto"}``
  plus the encrypted-content ``include`` — exactly what the gateway honors.
  The catalog-backed ``supported_reasoning_efforts`` hook drives the clamp
  (the gateway host is not api.openai.com, so the transport consults the
  profile declaration).

Only stdlib at module load. The settings read imports Hermes' readonly
config loader lazily and fails open (OFF) on any error, mirroring
``account_usage.resolve_usage_settings``. Core caches that load in-process
(mtime-validated, ~24us cache hit, home-scoped), so no plugin-side cache is
needed and a settings-page flip applies on the next call.
"""

from __future__ import annotations

# Hermes imports the plugin as a package; some tooling imports this file
# without package context (same fallback as __init__.py).
if __package__:
    from .account_usage import _PLUGIN_ID
    from .catalog import base_model_slug
else:  # pragma: no cover - only when imported without package context
    from account_usage import _PLUGIN_ID
    from catalog import base_model_slug

#: ``config_schema`` key in plugin.yaml; lives under
#: ``plugins.entries.experientiallabs-hermes-provider.settings`` in config.yaml.
RESPONSES_WIRE_SETTING = "responses_wire"
#: Fail-open default: the chat wire. Must match plugin.yaml's default.
_DEFAULT_RESPONSES_WIRE = False

#: OpenAI chat families served on the gateway's native Responses route.
#: The o-series (o1/o3/o4) is deliberately out of W5 scope and stays on chat.
_RESPONSES_FAMILY_PREFIXES = ("gpt-", "chatgpt-")

#: Non-chat OpenAI families sharing the gpt-/chatgpt- prefix (live catalog
#: 2026-11-20: gpt-image-*, chatgpt-image-latest, gpt-4o-transcribe/-tts/
#: -audio/-realtime variants, gpt-realtime-*, gpt-audio-*, gpt-*-instruct,
#: gpt-offline-whisper-*, gpt-live-transcribe, ...). The serving picker
#: already filters non-chat rows (catalog.is_chat_tool_model); this is
#: defense in depth so a hand-configured image/audio slug never rides the
#: Responses wire. Token-boundary matched, never substring.
_NON_CHAT_TOKENS = frozenset(
    {"image", "realtime", "audio", "transcribe", "tts", "whisper", "instruct"}
)


def is_responses_family_slug(model: str | None) -> bool:
    """Pure family rule: OpenAI chat slugs (``gpt-*``, ``chatgpt-*``).

    Normalizes case, strips the routing suffix (``:free``/``:fast``/
    ``:online`` — variants ride the same wire as their base slug) and a
    ``vendor/`` prefix, then excludes the non-chat families above. No I/O.
    """
    if not isinstance(model, str):
        return False
    bare = base_model_slug(model).strip().lower().rsplit("/", 1)[-1]
    if not bare.startswith(_RESPONSES_FAMILY_PREFIXES):
        return False
    return not (_NON_CHAT_TOKENS & set(bare.split("-")))


def responses_wire_enabled() -> bool:
    """The ``responses_wire`` knob, read lazily and fail-open (default OFF).

    Reads ``plugins.entries.experientiallabs-hermes-provider.settings`` through
    Hermes' readonly config loader — the same pattern as
    ``account_usage.resolve_usage_settings``. Only a literal ``True``
    enables the wire; a missing config, a malformed settings block, or a
    non-bool value all fail open to OFF (the chat wire).
    """
    try:
        from hermes_cli.config import load_config_readonly

        settings = (
            load_config_readonly()
            .get("plugins", {})
            .get("entries", {})
            .get(_PLUGIN_ID, {})
            .get("settings")
        )
    except Exception:  # noqa: BLE001 - optional knob must fail open
        return _DEFAULT_RESPONSES_WIRE
    if not isinstance(settings, dict):
        return _DEFAULT_RESPONSES_WIRE
    return settings.get(RESPONSES_WIRE_SETTING) is True


def api_mode_for_responses_wire(model: str | None) -> str | None:
    """``"codex_responses"`` for OpenAI-family slugs when the knob is on.

    ``None`` keeps the profile's static ``chat_completions`` wire. The pure
    family check runs first so non-OpenAI models (the common case) never
    touch the config loader at all.
    """
    if not is_responses_family_slug(model):
        return None
    return "codex_responses" if responses_wire_enabled() else None
