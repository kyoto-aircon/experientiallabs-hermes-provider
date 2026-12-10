"""Reasoning carriers for Experiential Labs preserved-thinking lanes (W2).

Gateway contract (platform.experientiallabs.ai/llms.txt, verified): plaintext
``reasoning_content`` is returned only on lanes whose operator declared the
model exposes reasoning (``reasoning_content_native`` in ``GET /v1/models``).
On a TOOL turn of such a lane the field is an opaque gateway carrier:
replaying it verbatim on that same assistant turn keeps the model's thinking
across the tool call; stripping is always safe; an edited turn drops it with
disclosure, never a 400.

How it rides the wire (no core patching):

- The plugin does NOT declare ``message_carrier_text``. Core treats that
  field as a GLOBAL carrier key (``agent/reasoning_carriers.declared_carrier_keys``
  reads every registered profile) and would strip ``reasoning_content`` off
  every provider's wire, including must-echo DeepSeek/Kimi. Core has no
  per-profile scoping for the declaration, and restoring other routes would
  mean replacing a core function, which plugins may not do.
- Fresh turns therefore use core's generic reasoning replay
  (``agent/message_sanitization.route_reasoning_carriers``): Experiential Labs
  is an unlisted remote host, so it reads ``reasoning_content`` and gets the
  stored reasoning text back verbatim, exactly like any other provider.
- ``replay_decision`` (via ``ProviderProfile.replay_message_carriers``) still
  gates rows persisted by 0.8.x, which carry a private ``hermes.native_assistant``
  record with a ``reasoning_content`` key: core strips those keys on every
  route and asks only the endpoint profile whether to lift them back.

Replay decision (``replay_decision``): replay ONLY when the cached
``/v1/models`` entry attests ``reasoning_content_native is True``.

- Attested non-native -> ``{}`` (stable; core memoizes it per key set).
- Cold cache / unknown model / flag absent -> ``None``: nothing is sent
  (prefer not sending what we cannot attest; stripping is always safe), and
  the non-dict answer keeps core asking per message instead of memoizing the
  empty plan, so the decision recovers as soon as the background warmer
  attests the lane. A memoized ``{}`` would stay cold for the process.

Stdlib only.
"""

from __future__ import annotations

from typing import Any

# The wire key the gateway uses for both readable reasoning and the opaque
# tool-turn carrier on preserved-thinking lanes.
REASONING_CARRIER_KEY = "reasoning_content"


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
