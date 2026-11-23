"""Reasoning carriers for Experiential Labs preserved-thinking lanes (W2).

Gateway contract (platform.experientiallabs.ai/llms.txt, verified): plaintext
``reasoning_content`` is returned only on lanes whose operator declared the
model exposes reasoning (``reasoning_content_native`` in ``GET /v1/models``).
On a TOOL turn of such a lane the field is an opaque gateway carrier:
replaying it verbatim on that same assistant turn keeps the model's thinking
across the tool call; stripping is always safe; an edited turn drops it with
disclosure, never a 400.

Core mechanics (``agent/reasoning_carriers.py``): a profile declaring
``message_carrier_text`` makes the key a GLOBAL declared carrier. Capture
stores it top-level on the assistant dict AND as one private
``reasoning_details`` record of type ``hermes.native_assistant`` (persisted,
survives resume). ``shape_wire_carriers`` then strips the key from EVERY
route's wire copy and lifts it back only with the endpoint profile's
``replay_message_carriers`` answer.

Two consequences this module handles:

1. Core profiles (DeepSeek, Kimi, ... registered built-ins) do NOT override
   ``replay_message_carriers``, so a bare declaration would strip
   ``reasoning_content`` off their wires too — DeepSeek's must-echo tier 400s
   on a tool turn without it (verified against the full request pipeline).
   ``install_generic_carrier_fallback`` keeps non-declaring routes
   byte-identical to the generic reasoning-replay table
   (``agent/message_sanitization.route_reasoning_carriers``): standard
   reasoning keys are restored exactly where that table says the route reads
   them. Profiles that DO override the hook (this plugin) own their decision
   untouched.

2. Under ``plugins.isolation: host`` the plugin runs in a separate host
   process; profile FIELDS cross into the agent as proxy data but plugin code
   cannot protect other providers' wires there. So the declaration is made
   only in-process (``reasoning_carrier_declaration`` returns ``""`` inside
   the plugin host, detected via the stdlib-only ``HERMES_PLUGIN_HOST_PROCESS``
   marker); hosted installs keep the pre-carrier generic behaviour.

Replay decision (``replay_decision``): replay ONLY when the cached
``/v1/models`` entry attests ``reasoning_content_native is True``.

- Attested non-native -> ``{}`` (stable; core memoizes it per key set).
- Cold cache / unknown model / flag absent -> ``None``: nothing is sent
  (prefer not sending what we cannot attest; stripping is always safe), and
  the non-dict answer keeps core asking per message instead of memoizing the
  empty plan, so the decision recovers as soon as the background warmer
  attests the lane. A memoized ``{}`` would stay cold for the process.

Only stdlib at module load; Hermes internals import lazily inside the
install/decision paths.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

# The wire key the gateway uses for both readable reasoning and the opaque
# tool-turn carrier on preserved-thinking lanes.
REASONING_CARRIER_KEY = "reasoning_content"

# Core's generic reasoning carriers (agent/message_sanitization.REASONING_CARRIERS);
# the fallback restores only these, never private keys of other plugins.
_STANDARD_CARRIER_KEYS = frozenset({"reasoning_content", "reasoning", "reasoning_details"})

# Set by Hermes inside the plugin host / profile-extraction child processes
# (hermes_cli/plugin_isolation.py::HOST_PROCESS_ENV). Stdlib-only detection.
_HOST_PROCESS_ENV = "HERMES_PLUGIN_HOST_PROCESS"


def in_plugin_host_process() -> bool:
    """True when this code runs inside Hermes' plugin host (isolation: host)."""
    return os.environ.get(_HOST_PROCESS_ENV) == "1"


def reasoning_carrier_declaration() -> str:
    """Value for the guarded ``message_carrier_text`` profile field.

    Declared in-process only: inside the plugin host the field would cross
    into the agent process as proxy data (activating the global strip) while
    the generic-replay fallback below could not run there, breaking other
    providers' reasoning replay. Hosted installs keep generic behaviour.
    """
    return "" if in_plugin_host_process() else REASONING_CARRIER_KEY


def replay_decision(values: dict[str, Any], *, entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Pure replay decision for one carrier key set on an Experiential Labs lane.

    ``values`` are the captured carriers core asks about (decide from which
    keys are present, not their content — providers/base.py). ``entry`` is the
    cached ``/v1/models`` entry for the route's model, or None when cold.

    - native attested + non-empty text carrier -> ``{key: value}`` (a copy of
      the input value, so core memoizes one plan per key set);
    - attested non-native -> ``{}`` (stable omission, memoized);
    - cold/unknown -> ``None`` (omit, but stay ask-per-message so a warmed
      cache is picked up; see module docstring).
    """
    if not isinstance(values, dict):
        return None
    if not isinstance(entry, dict):
        return None
    native = entry.get("reasoning_content_native")
    if native is not True:
        # Attested False (or a non-bool the parser would have dropped): the
        # lane does not read the carrier. Absent flag on a KNOWN entry is
        # treated the same safe way — only an explicit True attests.
        return {} if "reasoning_content_native" in entry else None
    text = values.get(REASONING_CARRIER_KEY)
    if isinstance(text, str) and text:
        return {REASONING_CARRIER_KEY: text}
    return {}


def install_generic_carrier_fallback() -> bool:
    """Keep non-declaring routes byte-identical to the generic replay table.

    Wraps ``agent.reasoning_carriers._shape`` so that on routes whose profile
    does NOT override ``replay_message_carriers`` (or no profile claims the
    host), standard reasoning keys stripped by the global carrier declaration
    are restored exactly where ``route_reasoning_carriers`` says the route
    reads them — must-echo DeepSeek/Kimi keep their required
    ``reasoning_content``, strict schemas (Mistral/Groq/...) still get none,
    default and local routes keep the pre-declaration bytes. Overriding
    profiles (this plugin's catalog-gated hook) are never second-guessed.

    Idempotent, fail-open (any error leaves core's unpatched shaping result),
    and a no-op when the declaration is inactive (plugin host / floor Hermes
    without the carrier machinery). Returns True when the fallback is active.
    """
    if not reasoning_carrier_declaration():
        return False
    try:
        from agent import reasoning_carriers as rc
        from agent.message_sanitization import route_reasoning_carriers
        from providers.base import ProviderProfile
    except Exception:  # noqa: BLE001 - floor Hermes without the machinery
        return False
    if getattr(rc, "_explabs_generic_carrier_fallback", False):
        return True
    orig_shape = getattr(rc, "_shape", None)
    carrier_type = getattr(rc, "CARRIER_TYPE", None)
    if not callable(orig_shape) or not carrier_type:
        return False
    base_hook = ProviderProfile.replay_message_carriers

    @lru_cache(maxsize=256)
    def _route_carriers(provider_name: str, base_url: str) -> frozenset:
        try:
            return frozenset(route_reasoning_carriers(provider_name, base_url))
        except Exception:  # noqa: BLE001 - never worse than unpatched core
            return frozenset()

    def _shape_with_generic_fallback(msg: Any, route: Any) -> Any:
        out = orig_shape(msg, route)
        try:
            if out is msg or not isinstance(msg, dict) or msg.get("role") != "assistant":
                return out
            profile = route.profile
            if profile is not None and getattr(type(profile), "replay_message_carriers", None) is not base_hook:
                return out  # an overriding profile owns its replay decision
            # Recompute the captured values exactly as core's _shape does:
            # the persisted private record plus any live top-level keys.
            details = msg.get("reasoning_details")
            record: dict[str, Any] | None = None
            if isinstance(details, list):
                record = next(
                    (d for d in details if isinstance(d, dict) and d.get("type") == carrier_type),
                    None,
                )
            values = {**(record or {}), **{k: msg[k] for k in route.keys if k in msg}}
            name = (getattr(profile, "name", "") or "") if profile is not None else ""
            carriers = _route_carriers(name, route.base_url)
            restore = {
                k: v
                for k, v in values.items()
                if k in _STANDARD_CARRIER_KEYS and k in carriers and isinstance(v, str) and v
            }
            if restore and any(k not in out for k in restore):
                out = {**out, **restore}
        except Exception:  # noqa: BLE001 - fail open to core's shaping
            return out
        return out

    rc._shape = _shape_with_generic_fallback
    setattr(rc, "_explabs_generic_carrier_fallback", True)
    return True
