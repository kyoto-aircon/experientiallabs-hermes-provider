# W2 — reasoning-carrier declaration and gated replay

## What shipped

- `carriers.py`: the catalog-gated replay decision for the gateway's
  `reasoning_content` channel (0.8.x also had `install_generic_carrier_fallback()`).
- `__init__.py`: `replay_message_carriers` hook reading the catalog cache only
  (0.8.x also declared `message_carrier_text`).
- `catalog.py`: `reasoning_content_native` parsed from `/v1/models` rows.

## Contract

- A lane that attests `reasoning_content_native` replays the blob verbatim on
  the same assistant turn (safe: it is the gateway's own wire dialect).
- A lane without attestation strips the key before send — always safe.
- An edited turn drops the blob and discloses it in the tool result; it never
  produces a 400.
- Cold catalog cache fails open to `None` so core re-asks per message and
  recovers once the warmer attests a lane (never memoized as `{}`).

## Superseded in 0.9.0: no declaration, no patcher

Core treats `message_carrier_text` as a **global** carrier declaration. A bare
declaration made core strip `reasoning_content` from every provider,
including DeepSeek/Kimi wires that must echo it, so 0.8.x wrapped
`agent.reasoning_carriers._shape` to restore other routes. Replacing a core
function breaks plugin-catalog rule 9 (`hermes plugins validate`), and core
has no per-profile scope for the declaration, so 0.9.0 drops both:

- fresh turns ride core's generic replay (`route_reasoning_carriers`: an
  unlisted remote host reads `reasoning_content`), byte-identical to any
  other provider;
- `replay_message_carriers` still gates 0.8.x rows that carry the private
  `hermes.native_assistant` record.

Lost: the catalog gate on fresh turns. A lane that does not attest
`reasoning_content_native` now gets the stored reasoning text back as
`reasoning_content` like any default route (the gateway only emits the field
on native lanes, so this matters only after a mid-session model switch).
A public `llm_request` middleware could restore the gate later if needed.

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
