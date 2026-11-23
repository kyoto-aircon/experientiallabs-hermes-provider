# W2 — reasoning-carrier declaration and gated replay

## What shipped

- `carriers.py`: capture/decide/shape helpers for the gateway's plaintext
  `reasoning_content` channel, plus `install_generic_carrier_fallback()`.
- `__init__.py`: `message_carrier_text` declaration (guarded, post-floor),
  `replay_message_carriers` hook reading the catalog cache only.
- `catalog.py`: `reasoning_content_native` parsed from `/v1/models` rows.

## Contract

- A lane that attests `reasoning_content_native` replays the blob verbatim on
  the same assistant turn (safe: it is the gateway's own wire dialect).
- A lane without attestation strips the key before send — always safe.
- An edited turn drops the blob and discloses it in the tool result; it never
  produces a 400.
- Cold catalog cache fails open to `None` so core re-asks per message and
  recovers once the warmer attests a lane (never memoized as `{}`).

## Why the declaration needed a fallback patcher

Core treats `message_carrier_text` as a **global** carrier declaration. A bare
declaration would make core strip `reasoning_content` from every provider,
including DeepSeek/Kimi wires that must echo it. `install_generic_carrier_fallback()`
patches `agent.reasoning_carriers._shape` to leave non-Experiential-Labs routes
on their previous behaviour, and the declaration is suppressed inside the
plugin host process (`HERMES_PLUGIN_HOST_PROCESS`).

## Test-harness notes

- `tests/test_carriers.py` overrides the shared `profile` fixture with
  `plugin.experientiallabs`: conftest resolves through `providers`, which
  layers the live `~/.hermes/plugins` install over this repo.
- An autouse fixture points `providers.{get_provider_profile,list_providers,
  profile_for_host}` at the worktree profile so core's real
  `shape_wire_carriers` runs against the code under test.
- No `AIAgent` construction in tests: `run_agent` runs an interpreter-relaunch
  guard that re-execs under the hermes venv (no pytest) and kills the runner.
  The wire contract is asserted through `shape_wire_carriers` instead.
