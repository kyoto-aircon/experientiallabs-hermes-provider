# W5 — Responses wire opt-in (feat/responses-wire)

Status: implemented, offline suite green, committed on this branch.
**Default OFF regardless of any live result.** Live verification: PENDING
(skipped this run per parent instruction; procedure + budget below).

## What shipped

- `plugin.yaml`: non-secret `config_schema` knob `responses_wire`
  (`type: bool`, `default: false`, label + description). No version bump
  (parent owns the 0.8.0 bump). `tests/test_manifest.py` key-set / type /
  default / module-constant assertions updated (this workstream owns the
  manifest schema change), plus a bool type-warning test.
- `responses_wire.py` (new module, stdlib-only at load):
  - `is_responses_family_slug(model)` — pure family rule (below).
  - `responses_wire_enabled()` — lazy fail-open settings read of
    `plugins.entries.experientiallabs-hermes-provider.settings.responses_wire`
    through `hermes_cli.config.load_config_readonly`, exactly the
    `account_usage.resolve_usage_settings` pattern. Only a literal `True`
    enables; missing config / malformed shapes / non-bool values / loader
    or import errors all fail open to OFF.
  - `api_mode_for_responses_wire(model)` — family check FIRST (non-OpenAI
    ids never touch the config loader), then the knob.
- `__init__.py` (surgical, distinct regions): `api_mode_for_model` override
  on `ExperientialLabsProfile` delegating to the module; one guarded
  optional field `responses_native_compaction: False` in
  `_OPTIONAL_PROFILE_FIELDS`; two import lines (package + flat fallback).
- `tests/test_responses_wire.py` — 290 offline tests: knob off → `None`
  for every sampled slug (chat wire unchanged); knob on → OpenAI chat
  slugs get `codex_responses`, non-OpenAI and non-chat OpenAI families
  stay `None`; malformed settings fail open; hot-path purity (no catalog
  I/O, non-OpenAI ids never read config, `api_key` ignored); guarded-field
  floor behavior; core `model_api_mode` seam. A module-scoped `profile`
  fixture override binds tests to the WORKTREE instance — on dev machines
  the registry can resolve to the live `~/.hermes` install of the same
  plugin (older code), which would silently test the wrong class.

Suite: main baseline 273 passed + 1 deselected → branch 564 passed +
1 deselected (+291 new tests, zero regressions).

## Family rule (decided from the live catalog + core helpers)

`gpt-*` / `chatgpt-*` after: strip → lowercase → routing-suffix strip
(`:free`/`:fast`/`:online` via `catalog.base_model_slug`, so variants ride
their base slug's wire) → `vendor/` prefix strip (core's normalization,
`run_agent.py::_model_requires_responses_api`). Then exclude non-chat
families by TOKEN (never substring): `image`, `realtime`, `audio`,
`transcribe`, `tts`, `whisper`, `instruct`.

Live catalog evidence (keyless `GET /api/models?limit=1000` + keyed
`GET /v1/models`, 2026-11-20, free reads): 154 public-catalog gpt-*/o*
rows, 53 serving OpenAI-family slugs. The serving list still contains
non-chat rows (`gpt-image-*`, `chatgpt-image-latest`, `gpt-4o-transcribe`,
`gpt-4o-mini-tts`, ...); the picker filters them
(`catalog.is_chat_tool_model`), the token denylist is defense in depth for
hand-configured ids. `chatgpt-*` today is only `chatgpt-image-latest`
(excluded); chat slugs like `chatgpt-4o-latest` match by design.

Deliberately OUT of scope (stay on chat): o-series (`o1`/`o3`/`o4-mini`) —
the task scopes W5 to gpt-*/chatgpt-*; core's codex effort helpers do cover
them, so a future extension is cheap. `gpt-oss-*` IS in scope (chat-capable;
the gateway's /v1/responses is a translating surface for non-native lanes,
llms.txt "On any other route..." clauses) — encrypted reasoning only
round-trips on NATIVE OpenAI lanes; elsewhere the gateway discloses
translation in `x-experiential-ignored-parameters`, never a silent rewrite.

Core's own helpers consulted: `run_agent.py::_model_requires_responses_api`
(gpt-5* prefix, vendor-strip normalization), `agent/reasoning_effort.py`
(`codex_supported_efforts`, Astra/GPT-6 tier tables — effort vocabulary is
already catalog-driven via the plugin's `supported_reasoning_efforts`, no
W5 change needed), `agent/provider_route_hooks.py::model_api_mode` (the ONE
guard core consults; a raising hook falls back to the declared api_mode).

## responses_* field decisions (research: agent/transports/codex.py,
## agent/codex_responses_adapter.py, agent/native_compaction.py)

| field | decision | why |
|---|---|---|
| `responses_replay_item_ids` | keep default `True` | standard OpenAI stateless replay; gateway carries id-only reasoning items verbatim (llms.txt). |
| `responses_prompt_cache_key` | keep default `True` | gateway treats it as an AFFINITY HINT (llms.txt): helps keep a conversation on the upstream account that sealed its encrypted items. Org `prompt_caching: false` → gateway drops it with disclosure, never 400. AGENTS.md's "not advertised" quirk is about the CHAT wire (unknown top-level field there); on Responses it is standard. |
| `responses_issuer_kind` | keep default `""` (URL-derived) | core stamps items `other:<canonical gateway URL>` + exact model; foreign-MODEL blobs are dropped before sending (`strip_unverified_reasoning_items`), foreign-ACCOUNT blobs are the gateway's repair path (`invalid_encrypted_content` → one re-dial with reasoning stripped, `x-gateway-replay-repair: encrypted_reasoning_stripped`). A custom kind buys nothing (it only matters combined with `trusts_completed_status=False`). |
| `responses_trusts_completed_status` | keep default `True` | gateway serves standard OpenAI status semantics; `completed` is final. The False quirk is for Codex/xAI "still thinking" backends. |
| `responses_native_compaction` | **override `False`** (guarded) | gateway documents NO `context_management` support. Core already gates native compaction to direct-OpenAI routes / trusted proxies (`native_compaction.py`) and config `codex_responses_native` defaults False — this is belt-and-braces so the field can never go out. |
| `responses_profile_reasoning` | keep default `False` | generic transport branch sends `reasoning={"effort":…, "summary":"auto"}` + `include=["reasoning.encrypted_content"]` — exactly the honored gateway shape. The True branch would send the profile payload verbatim WITHOUT include (no encrypted carrier). |

Transport facts that make the wire safe by construction
(`agent/transports/codex.py::build_kwargs`):
- ALWAYS `store: false` → gateway skips retention; nothing stored upstream.
- NEVER sends `previous_response_id` (full `input` replay every turn) → the
  30-day capture-on continuation window, `previous_response_not_found` and
  `zdr_continuation_disabled` 400s are unreachable from Hermes. ZDR
  (`build_extra_body` `provider.zdr`) therefore coexists with the wire.
- `reasoning.context: "all_turns"` only goes to api.openai.com
  (`_sends_all_turns`) → never sent to the gateway.
- Effort clamp: gateway host ≠ api.openai.com → transport consults the
  profile's `supported_reasoning_efforts` (catalog-backed, already shipped).
- WebSocket: the SDK path is HTTP POST; the gateway's 426
  `upgrade_required` → POST fallback applies to WS-native clients (Codex
  CLI), not to this transport.
- Idempotency-Key: honored by the gateway but NOT injected here (W3 owns
  the retry-safety research; no double-bill risk introduced by W5).

## Floor verification (v0.21.6)

- Fetched `raw.githubusercontent.com/NousResearch/hermes-agent/v0.21.6/providers/base.py`:
  ZERO occurrences of `api_mode_for_model` and of every `responses_*` /
  post-floor field. The method override is safe on old cores (never
  called); `responses_native_compaction` goes through the existing
  `_OPTIONAL_PROFILE_FIELDS` guard (asserted both ways in tests).
- Floor `hermes_cli/plugins_manifest.py` supports `bool` in
  `_CONFIG_SCHEMA_TYPES` and the same `validate_config_schema` warning
  shape; floor `hermes_cli/config.py` has `load_config_readonly`
  (existing `test_account_usage.py` already monkeypatches it on CI's floor).
- CI clones v0.21.6 (`.github/workflows/ci.yml`) — the floor run is the
  real proof; local tests are floor-safe by construction (importorskip on
  post-floor seams, conditional dataclass-field assertions).

## Core ladder notes (knob semantics)

- Runtime resolution (`hermes_cli/runtime_provider.py::_profile_runtime_api_mode`):
  hook answer wins over the static mode; `None` keeps the persisted /
  static `chat_completions`. A stale persisted `codex_responses` is only
  downgraded when the hook answers `"chat_completions"` — W5 answers
  `None` for non-OpenAI per contract, so stale-mode cleanup stays core's
  configured-mode territory (residual below).
- With the knob OFF the hook is behaviorally identical to the base hook
  (`None`): whatever core's own ladder does today (including its gpt-5*
  auto-upgrade heuristic in `agent_init.py` where it applies) is unchanged
  by this branch.

## Live verification — PENDING

Skipped this run (parent instruction). Budget when run: ≤15 tiny
completions on `gpt-6-luna` (native OpenAI lane per `data_policy.providers`)
or `deepseek-v4-flash`, `live`-marked tests only, key read in-process from
`~/.hermes/.env`, never printed. Planned procedure (2–4 completions):

1. Turn 1: `ResponsesApiTransport.build_kwargs` (model `gpt-6-luna`,
   `reasoning_config={"effort":"low"}`, small `max_tokens`, session id,
   provider/base_url = experientiallabs) → POST `/v1/responses`. Assert a
   `reasoning` item with `encrypted_content` comes back
   (`include=["reasoning.encrypted_content"]` honored), `store:false`
   accepted, `prompt_cache_key` not 400'd.
2. Turn 2: normalize turn 1 (`normalize_response` stamps issuer kind +
   model), replay `codex_reasoning_items` in a follow-up asking for a
   codeword planted in turn 1. Assert 200, codeword recalled, and NO
   `x-gateway-replay-repair` header (native replay accepted).
3. Optional: replay the same blob after a model switch to confirm core
   strips foreign-model items client-side; observe the gateway repair
   header only if a foreign-account replay is forced.

Record results here; **the default stays OFF regardless.**

## Residual risks

- Non-native OpenAI lanes (e.g. `gpt-oss-*`, Azure-routed gpt-6.x): the
  Responses surface translates; encrypted reasoning may not round-trip
  (disclosed, not silent). Knob-on users get the wire, not a guarantee of
  carrier continuity on every lane.
- Gateway account re-dials lose hidden reasoning for the refused items
  (gateway repair strips them) — inherent to the gateway contract, not
  fixable plugin-side; affinity hint mitigates.
- A stale persisted `model.api_mode: codex_responses` on a non-OpenAI
  model is not downgraded by the hook (answers `None` per contract);
  core's configured-mode handling owns that.
- `EXPLABS_BASE_URL` mirror hosts: `responses_endpoint_quirks` claims
  hosts via `hostnames` (api.experientiallabs.ai); a mirror host falls
  back to generic quirks (same values except native_compaction, which
  core gates off for non-OpenAI routes anyway).
- Live round-trip unverified (pending above); offline tests pin the
  contract shape, not the gateway's current behavior.
