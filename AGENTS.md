# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this is

A Hermes Agent **model-provider plugin** (`kind: model-provider`) that
registers Experiential Labs (experientiallabs.ai, an OpenAI-compatible
gateway) as a first-class provider. Hermes loads it via plugin discovery
(`plugin.yaml` + `__init__.py`) — it is never installed as a Python package.

`media/` holds three sibling plugins (image gen, TTS, STT) that ride the same
key but are installed separately.

## Layout

- `plugin.yaml` — manifest: `name: experientiallabs-hermes-provider`, `kind:
  model-provider`, `version` (bump for releases), and the `config_schema`
  that renders the Desktop settings page — the two `/usage` knobs plus the
  `responses_wire` opt-in.
- `__init__.py` — the provider profile (`ExperientialLabsProfile`): env vars,
  base URL, fallback models, dynamic `model_capabilities` view, per-model
  `get_max_tokens`, dynamic aux/vision resolution, reasoning effort clamping
  and mandatory-reasoning disable omission (`build_api_kwargs_extras`,
  `supported_reasoning_efforts`, `setup_reasoning_efforts`, `reasoning_payload`),
  per-request ZDR (`build_extra_body`), `X-Explabs-Session-Id` / `X-Explabs-Tags`
  headers, live context lengths, `max_tokens_param`, `get_usage_cost`,
  `fetch_account_usage`, `invalidate_catalog_cache`,
  `classify_experientiallabs_api_error`, the picker hooks (`picker_catalog`,
  `static_models`, `picker_after`/`registry_after`), per-model wire selection
  (`api_mode_for_model`), carrier replay for 0.8.x-persisted records
  (`replay_message_carriers`), and the guarded post-floor field
  (`responses_native_compaction`) applied through `_OPTIONAL_PROFILE_FIELDS`.
- `catalog.py` — live `/v1/models` + keyless `/api/models` metadata layer:
  filters non-chat/non-tool models, parses context windows (`max_input_tokens`
  preferred over raw `context_window`), `max_output_tokens`, `supports_tools`,
  `supports_vision`/`input_modalities`, `model_family`, `chat_max_tokens_field`,
  temperature bounds (`minimum_temperature`/`maximum_temperature`,
  `supports_temperature`, `sampling_requires_reasoning_none`), carrier
  attestation (`reasoning_content_native`, `reasoning_output_exposed`),
  reasoning effort vocabularies, `service_tier_pricing_enabled` /
  `pricing.priority` (`:fast` attestation), and nano-USD pricing (including
  cache read/write, 1h cache writes, long-context tiers, and `:fast` 2x),
  exposes `CatalogCapabilitiesView` on `ProviderProfile.model_capabilities` for
  Hermes' `models_dev` seam, maintains a per-home memory + disk mirror cache
  with background async warming (never blocks hot paths), and computes
  inline/BYOK/rate-card `CostResult` values.
- `account_usage.py` — the `/usage` snapshot: wallet balance from
  `GET /api/v1/credits`, key cap with cadence-aware UTC resets
  (`daily`/`weekly`/`monthly`/`yearly`) and spend rollups from `GET /api/v1/key`,
  depleted-credit warning, plus the optional settings reader for the usage fetch.
- `free_models.py` — dynamic `:free` discovery: pure builders
  (`free_suffix_slugs`, `merge_free_slugs`) plus the fail-open keyless probe
  (`fetch_free_suffix_slugs`) of the public catalog's `promotions` array.
- `picker.py` — picker UX: catalog-attested `:fast` variants
  (`fast_suffix_slugs`, `merge_fast_slugs`) and the cache-first
  `picker_catalog(force_refresh)` hook Hermes' `/model` picker consults.
- `sampling.py` — `resolve_temperature_override(entry, caller_temperature,
  *, reasoning_disabled)`: pinned routes get their pin, ranged routes a clamped
  value, `supports_temperature: false` routes the field omitted entirely.
- `carriers.py` — pure `replay_decision` for reasoning records persisted by
  0.8.x sessions. The plugin declares no global carrier (see Rules).
- `retry_hints.py` — turns gateway rate-limit headers/bodies into the reset
  hint Hermes shows on a 429 verdict.
- `responses_wire.py` — `api_mode_for_responses_wire`: routes OpenAI-family
  models to `/v1/responses` when the `responses_wire` setting is on.
- `media/` — sibling plugins `image-gen-experientiallabs`,
  `tts-experientiallabs`, `stt-experientiallabs` (each its own `plugin.yaml`,
  `kind: backend`), plus `media/README.md`. They share `EXPLABS_API_KEY` but
  import nothing from the chat provider.
- `conftest.py` — pytest bootstrap: finds a real `hermes-agent` checkout,
  bridges its venv deps, and loads the plugin as a package the way Hermes'
  provider discovery does.
- `tests/` — `test_profile.py`, `test_account_usage.py`, `test_manifest.py`,
  `test_classify.py`, `test_free_models.py`, `test_catalog.py`,
  `test_sampling.py`, `test_carriers.py`, `test_retry_safety.py`,
  `test_picker.py`, `test_responses_wire.py`, `test_media_backends.py`,
  `test_reasoning_routes.py`, `test_conftest_bridge.py`, `test_credential_scope.py`.
  The credential tests cover profile isolation. If the active profile cannot
  resolve credentials, skip authenticated catalog requests. Never substitute
  the launch profile's environment key or base URL.
- `pyproject.toml` — pytest config plus a minimal `[project]` table. There is
  intentionally no build backend; the `[project]` version only exists because
  Hermes' plugin manager copies this file into a uv workspace and `uv lock`
  rejects a version-less `[project]`.
- `.github/workflows/ci.yml` — pytest on push/PR: clones `hermes-agent`, syncs
  its locked deps with uv (Python 3.14, `dev` group), runs the offline suite.

## Commands

```bash
py -3.14 -m pytest            # offline suite (integration/live deselected)
py -3.14 -m pytest -m live    # live gateway tests (needs EXPLABS_API_KEY)
hermes plugins validate .     # catalog admission checks (must pass)
hermes plugins doctor .       # manifest + profile sanity check
```

Hermes' bundled `python` (often first on PATH on Windows) has no pytest, so
run pytest from a separate interpreter of the same Python version
(`py -3.14 -m pip install pytest` once). `conftest.py` finds Hermes via
`HERMES_AGENT_ROOT`, then `<hermes home>/hermes-agent`, then the plugin
manager's `installs/<key>/environments/<id>/workspace` recorded in
`installs/<key>/facts.json`, and bridges that env's site-packages.

## Rules

- **Fail open.** `fetch_account_usage` must never raise into Hermes; it
  returns `None` on any failure, exactly like the dispatch boundary expects.
  The same rule holds for every catalog-reading hook (`replay_message_carriers`,
  `api_mode_for_model`, `picker_catalog`, sampling resolution): return the
  neutral answer, never raise into a turn.
- **Post-floor fields are guarded.** `requires_hermes` pins the CI floor at
  `v0.21.6`, so any newer `ProviderProfile` field goes into
  `_OPTIONAL_PROFILE_FIELDS` and is only passed when
  `ProviderProfile.__dataclass_fields__` accepts it. Tests that need a newer
  core module `pytest.importorskip` it rather than importing at module scope.
- **Money is `Decimal`, never `float`** — the Cost API returns decimal
  strings. Keep present-but-zero distinct from absent (`_pick` exists for
  that; a hard `$0` cap is not "no cap").
- **Pure builders.** The response→window builders in `account_usage.py` do no
  I/O and stay unit-testable; only the fetch path talks to the network. Same
  split in `free_models.py`, `picker.py` and `carriers.py`: builders pure, one
  I/O function per module.
- **Lazy imports.** Only stdlib at module load; `httpx` and Hermes internals
  import inside the fetch path.
- **Budget.** Two sequential GETs with 4s timeouts each — Hermes' hook
  deadline is 10s. The optional `usage_timeout_s` setting clamps at 4.5s so
  two worst-case GETs still fit.
- **Credentials are not settings.** Hermes' native Settings → Providers →
  API keys tab (and the wizard / `hermes auth add` / `/model` in the TUI) edits
  `EXPLABS_API_KEY` and the `EXPLABS_BASE_URL` override straight from the
  profile's `env_vars` — the trailing `*_BASE_URL` entry renders as the
  advanced base-URL field. Do not add secret `config_schema` fields: they are
  a second, unsynced editor of the same `.env` lines (Desktop-only anyway —
  the TUI plugins hub does not render `config_schema`).
- **Optional settings.** `plugin.yaml` declares a `config_schema` for the
  knobs with no native home (`cost_api_base`, `usage_timeout_s`,
  `responses_wire`). They live under
  `plugins.entries.experientiallabs-hermes-provider.settings` in `config.yaml`, read
  lazily and fail-open by `resolve_usage_settings` in `account_usage.py` (the
  usage timeout clamps to 4.5s so 2 GETs fit the 10s deadline). Settings apply
  per `/usage` call. Do NOT expose `aux_model` or `fallback_models` as
  settings — Hermes consumes them from the profile as provider metadata (aux
  ladder, curated picker floor); there is no Hermes-side user override by
  design.
- **Free models are two kinds, credited differently.** "Free" models are
  stable $0 catalog routes (wallet-billed at $0); `:free` variants are
  promotional routes drawn from a separate free allowance (hourly/daily token
  quotas or USD caps), NOT wallet credits. Never hardcode `:free` slugs —
  promotions expire, so they enter the picker only via the live promotions
  probe (`free_models.py`), `get_usage_cost` reports them as $0 "free
  allowance", and a 404 on a `:free` slug classifies as `model_not_found`
  with fallback (retired route, dead for every credential — same rule as the
  built-in Nous provider's retired free routes).
- **`:fast` is attested, never assumed.** A `<slug>:fast` variant exists only
  where the catalog attests it (`service_tier_pricing_enabled` or a non-null
  `pricing.priority`); it bills at 2x the standard rate, and a model without
  a fast path answers 400 `model_has_no_fast_path` (classified as
  `model_not_found` with fallback). A cold catalog cache therefore derives no
  `:fast` variants at all.
- **Reasoning efforts are route-safe.** `/v1/models` publishes the UNION of
  effort levels across a model's provider routes; individual routes reject
  levels they lack with 400 `unsupported_parameter` ("Supported values: ...").
  `catalog.py` narrows `supported_reasoning_efforts` to the intersection of
  the reasoning routes' lists from the public `/api/models` catalog
  (`route_reasoning_efforts`), re-applied on every `/v1/models` refresh. So
  "thinking off" is omitted where any route lacks `none`, and `xhigh`/`minimal`
  clamp. Empty intersection or cold public catalog: keep the union. Hermes'
  `/reasoning` menu does not consult the plugin, so users can still pick a
  level; the plugin clamps what is sent.
- **No global carrier declaration, no core patches.** Core reads
  `message_carrier_text` from every registered profile and strips that key
  from ALL providers' messages, so declaring it broke other routes and needed
  a `_shape` monkeypatch, which catalog rule 9 forbids. Fresh turns use core's
  default replay; `replay_message_carriers` only catalog-gates 0.8.x-persisted
  records. `hermes plugins validate .` must pass (`no core override`).
- **Version sync.** Bump `plugin.yaml` `version` and `pyproject.toml`
  `[project]` version together; `test_manifest.py` cross-checks both (and
  that manifest defaults match the module constants).
- **Tests are offline by default.** Anything touching the real gateway gets
  `@pytest.mark.integration` or `@pytest.mark.live` (both deselected by
  `addopts`).
- Env vars, in priority order: `EXPLABS_API_KEY` (primary),
  `EXPERIENTIALLABS_API_KEY` (fallback), `EXPLABS_BASE_URL` (base-URL
  override; the trailing `*_BASE_URL` entry in the profile's `env_vars` is
  what makes Hermes honour it).
- API surface: serving `https://api.experientiallabs.ai/v1` (Chat
  Completions, `GET /v1/models`); Cost API
  `https://api.experientiallabs.ai/api/v1` (`/credits`, `/key`); public
  catalog `GET /api/models?limit=1000` (keyless; default limit is 500).
  `GET /api/models?limit=1` still returns the FULL `promotions` array
  (~12 KB vs ~4 MB) — that is the cheap probe `free_models.py` uses.
- Commits: short, lowercase, imperative ("add x", "fix y").

## Known gateway quirks (do not "fix" these in the plugin)

- The `promotions` array is the only advertisement of `:free` variants (they
  are not catalog rows) and can lag reality: an expired label ("free until
  Nov 14") was still listed days later. The gateway is authoritative — a dead
  `:free` route 404s, and the classify hook turns that into fallback. Do not
  try to parse expiry dates out of promo labels.
- Some routes pin sampling parameters (the Claude 5 family pins
  `temperature` to `1.0`), others publish an accepted range, and 73 routes
  reject the field outright. `sampling.py` resolves the caller's temperature
  against the cached entry (pin → clamp → omit). Do not widen this into a
  gateway "fix": the bounds come from `/v1/models`.
- `prompt_cache_key` is deliberately not advertised: the gateway treats it as
  an affinity hint, so there is nothing to gain and it avoids sending an
  unknown top-level field.
- The hosted gateway's content-inspection / guardrail service intermittently
  fails closed with HTTP 400 before the request reaches a model: code
  `unsupported_capability` ("Content inspection does not support this complete
  request. Use a supported context or modality.") or code `content_filter`
  ("A gateway guardrail could not complete this request."). Identical requests
  pass in other windows (verified in agent.log 2026-10-24: ~32 consecutive
  successes then every turn failing). `classify_experientiallabs_api_error`
  marks exactly those two signatures retryable so Hermes backs off and retries;
  other 400s keep the built-in classification. Report sustained outages to
  Experiential Labs (Discord: `discord.gg/B6sM8xTVwU`) — do not retry-loop or
  rewrite requests in the plugin.

## Environment

Windows + git-bash here. Use `py -3.14 -m pytest` (not bare `pytest` or
Hermes' bundled `python`) so an interpreter with pytest resolves. Never print API keys; read `EXPLABS_API_KEY` from
the environment in-process only.

## Related

`kyoto-aircon/experientiallabs-opencode-provider` integrates the same gateway into
OpenCode (TypeScript); the gateway API shapes and quirks documented there
apply here too. `rarf/hermes-quota-plugin` has a quota-widget provider for
Experiential Labs (see its `docs/add-provider.md`).
