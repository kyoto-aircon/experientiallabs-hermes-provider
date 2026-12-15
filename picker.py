"""Picker UX for the Experiential Labs gateway: ``:fast`` variants and a
cache-first ``picker_catalog`` hook.

The gateway runs ``<slug>:fast`` on a priority service tier at 2x standard
rates. A fast path exists only where the catalog attests it
(``service_tier_pricing_enabled`` or a non-null ``pricing.priority`` tier on
the ``/v1/models`` row); a model without one answers 400
``model_has_no_fast_path`` (already classified as ``model_not_found`` +
fallback by the profile). Variants are therefore derived from cached catalog
entries, never hardcoded, and a cold cache derives nothing.

``picker_catalog(force_refresh)`` is Hermes' provider-owned picker source
(``hermes_cli/models.py::_catalog_fetcher`` calls it as ``hook(force_refresh)``
and uses a returned list as-is; ``None`` falls through to the generic
``fetch_models`` + curated merge). Cache-first it answers from the memory/disk
catalog cache plus the keyless ``:free`` promo probe — no keyed HTTP;
``force_refresh=True`` runs the live fetch path. Every failure fails open to
``None`` so the picker degrades to Hermes' generic path, never an error.

The builders (``entry_has_fast_path``, ``entry_is_chat_tool``,
``fast_suffix_slugs``, ``merge_fast_slugs``) are pure and unit-testable; only
the hook touches I/O (via ``catalog`` / ``free_models``). Only stdlib and
sibling plugin modules are imported at module load.
"""

from __future__ import annotations

import os
from typing import Any

# Hermes imports the plugin as a package; some tooling imports flat (same
# dual path as __init__.py).
if __package__:
    from .catalog import (
        _FAIL_COOLDOWN_S,
        _ROUTING_SUFFIXES,
        _hermes_home_dir,
        _resolve_credentials,
        _save_disk_cache,
        _state,
        base_model_slug,
        fetch_v1_catalog,
        get_cached_entries,
        parse_v1_catalog,
        seed_catalog_from_v1_items,
    )
    from .free_models import (
        _FREE_PROBE_TIMEOUT_S,
        fetch_free_suffix_slugs,
        merge_free_slugs,
    )
else:  # pragma: no cover - only when imported without package context
    from catalog import (
        _FAIL_COOLDOWN_S,
        _ROUTING_SUFFIXES,
        _hermes_home_dir,
        _resolve_credentials,
        _save_disk_cache,
        _state,
        base_model_slug,
        fetch_v1_catalog,
        get_cached_entries,
        parse_v1_catalog,
        seed_catalog_from_v1_items,
    )
    from free_models import (
        _FREE_PROBE_TIMEOUT_S,
        fetch_free_suffix_slugs,
        merge_free_slugs,
    )

# Matches fetch_models' picker budget: one keyed /v1/models GET plus the
# clamped keyless promo probe.
_PICKER_FETCH_TIMEOUT_S = 8.0

# Core's per-provider model-list disk cache (hermes_cli/models.py writes
# $HERMES_HOME/provider_models_cache.json on every refresh with a 1h fresh
# TTL + 7d stale-while-revalidate). After one refresh the full ~900-model
# list sits in that row; we mirror it into the plugin catalog cache so a
# later /model open serves every model instantly, no refresh click needed.
_PROVIDER_SLUG = "experientiallabs"
_CORE_CACHE_FILENAME = "provider_models_cache.json"
# How long a mirrored core row is trusted before the normal open re-seeds
# from a live fetch: keep it short (1h, matching core's fresh TTL) so the
# picker tracks catalog changes without anyone clicking refresh.
_SEED_SERVE_TTL_S = 3600


def entry_has_fast_path(entry: Any) -> bool:
    """True when a cached catalog entry attests a ``:fast`` priority tier.

    Attestation is ``service_tier_pricing_enabled is True`` OR a non-null
    ``pricing.priority`` dict (the gateway publishes the tier only for models
    with a fast path). Missing/false fields mean no fast path.
    """
    if not isinstance(entry, dict):
        return False
    if entry.get("service_tier_pricing_enabled") is True:
        return True
    pricing = entry.get("pricing")
    return isinstance(pricing, dict) and isinstance(pricing.get("priority"), dict)


def entry_is_chat_tool(entry: Any) -> bool:
    """True when a cached entry is usable for Hermes chat/tool calling.

    Mirrors ``catalog.is_chat_tool_model`` on parsed entries: missing
    capability booleans fail open (True), explicit ``False`` filters the row.
    """
    if not isinstance(entry, dict):
        return False
    mid = entry.get("id")
    if not isinstance(mid, str) or not mid.strip():
        return False
    if entry.get("supports_completions") is False:
        return False
    if entry.get("supports_tools") is False:
        return False
    return True


def fast_suffix_slugs(entries: Any, *, listed: Any = None) -> tuple[str, ...]:
    """``<slug>:fast`` variants attested by cached catalog entries.

    Pure: tolerant of malformed entries, order-preserving (catalog order),
    case-insensitively deduplicated; ids already carrying a routing suffix
    are never double-suffixed. When *listed* is a model list (possibly
    carrying ``:free``/``:fast`` suffixes), only base slugs present in it
    derive variants — the picker never advertises a fast path for a model it
    does not list, and a cold/empty cache derives nothing. ``listed=None``
    means no restriction.
    """
    if not isinstance(entries, dict):
        return ()
    allowed: set[str] | None = None
    if listed is not None:
        allowed = set()
        if isinstance(listed, (list, tuple)):
            for model in listed:
                if isinstance(model, str):
                    base = base_model_slug(model)
                    if base:
                        allowed.add(base.lower())
    slugs: list[str] = []
    seen: set[str] = set()
    for mid, entry in entries.items():
        if not isinstance(mid, str):
            continue
        mid = mid.strip()
        if not mid or mid.lower().endswith(_ROUTING_SUFFIXES):
            continue
        if allowed is not None and mid.lower() not in allowed:
            continue
        if not entry_has_fast_path(entry):
            continue
        variant = mid + ":fast"
        if variant.lower() not in seen:
            seen.add(variant.lower())
            slugs.append(variant)
    return tuple(slugs)


def merge_fast_slugs(
    live: list[str] | None, fast: tuple[str, ...]
) -> list[str] | None:
    """Append attested ``:fast`` variants to a model list, deduplicated.

    Same picker semantics as ``merge_free_slugs``: no variants → the list
    unchanged (including ``None``); variants with no list → the variants
    alone; neither → ``None`` so Hermes falls back to ``fallback_models``.
    """
    return merge_free_slugs(live, fast)


def read_core_disk_models() -> tuple[list[str], float] | None:
    """``(model_ids, age_seconds)`` from core's ``provider_models_cache.json`` row.

    Reads the row Hermes' ``cached_provider_model_ids`` wrote on the last
    refresh/switch. Returns ``None`` when there is no usable row: missing
    file, corrupt JSON, a foreign credential fingerprint (key rotated
    since), a curated-fallback placeholder row, or an empty model list.
    Never raises, never touches the network.
    """
    home = _hermes_home_dir()
    if home is None:
        return None
    path = home / _CORE_CACHE_FILENAME
    if not path.exists():
        return None
    try:
        import json

        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict):
        return None
    entry = payload.get(_PROVIDER_SLUG)
    if not isinstance(entry, dict) or entry.get("fallback"):
        return None
    models = entry.get("models")
    at = entry.get("at")
    if (
        not isinstance(models, list)
        or not models
        or not isinstance(at, (int, float))
        or isinstance(at, bool)
    ):
        return None
    fp = _core_credential_fingerprint()
    # Fail closed like core's _cache_entry_valid: an unknown fingerprint must
    # not accept any row, and a row without fp is only trusted when core
    # itself could not compute one either.
    if fp:
        if entry.get("fp") != fp:
            return None
    elif entry.get("fp") is not None:
        return None
    import time as _time

    age = max(0.0, _time.time() - float(at))
    return [str(m) for m in models if m], age


def _core_credential_fingerprint() -> str:
    """Core's fingerprint for this provider's cache row, lazily; "" if unknown."""
    try:
        from hermes_cli.models import _credential_fingerprint

        return str(_credential_fingerprint(_PROVIDER_SLUG))
    except Exception:  # noqa: BLE001
        return ""


def seed_from_core_disk_cache() -> list[str] | None:
    """Mirror core's cached ``/v1/models`` row into the plugin catalog cache.

    Returns the seeded base-id list, or ``None`` when there was nothing usable
    (cold/foreign/stale core row). The mirrored entries are metadata-light
    (id + chat/tool defaults); rich metadata is re-derived on the next live
    fetch. Routing-suffixed ids (``:free``/``:fast``/``:online``) are NOT
    mirrored as entries — ``:free`` promos come only from the live promo
    probe (an ended promo must not keep listing), and a mirrored ``X:fast``
    re-attests ``X``'s fast path via ``service_tier_pricing_enabled``.
    The disk mirror is written with the core row's own timestamp plus a
    ``seeded_from_core`` marker, so readers treat it as a seed, not a fresh
    rich catalog (see catalog.get_cached_entries). Never raises, never
    blocks on HTTP.
    """
    seeded = read_core_disk_models()
    if seeded is None:
        return None
    ids, age = seeded
    if age >= _SEED_SERVE_TTL_S:
        return None  # too old to serve without a refresh
    try:
        bases: list[str] = []
        fast_bases: set[str] = set()
        for mid in ids:
            mid = str(mid)
            if not mid:
                continue
            lowered = mid.lower()
            if lowered.endswith(_ROUTING_SUFFIXES):
                base = base_model_slug(mid)
                if base and lowered.endswith(":fast"):
                    fast_bases.add(base)
                continue  # suffixed variants are re-derived, never mirrored
            bases.append(mid)
        if not bases:
            return None
        items = [{"id": mid, "object": "model"} for mid in bases]
        _, entries = parse_v1_catalog(items)
        for base in fast_bases:
            entry = entries.get(base)
            if isinstance(entry, dict):
                entry["service_tier_pricing_enabled"] = True
        if not entries:
            return None
        st = _state()
        st.entries = entries
        st.failed_at = None
        st.disk_checked = True
        st.public_meta_loaded = False
        import time as _time

        _save_disk_cache(
            entries, ts=_time.time() - age, seeded_from_core=True
        )
        return bases
    except Exception:  # noqa: BLE001 - seeding is best-effort
        return None


def warm_model_list_async() -> None:
    """Fire-and-forget background warm of the keyed ``/v1/models`` catalog.

    Fail-cooled (``_FAIL_COOLDOWN_S``), at most one warm per process,
    skipped under pytest. Never raises. Called after a cache hit so a
    cold start self-heals without any user action.
    """
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    st = _state()
    if st.warm_started:
        return
    import time as _time

    if st.failed_at is not None and (_time.monotonic() - st.failed_at) < _FAIL_COOLDOWN_S:
        return
    st.warm_started = True
    try:
        import contextvars
        import threading

        def _warm() -> None:
            api_key, base_url = _resolve_credentials()
            if api_key:
                fetch_v1_catalog(api_key=api_key, base_url=base_url, timeout=6.0)

        ctx = contextvars.copy_context()
        threading.Thread(
            target=ctx.run, args=(_warm,), name="explabs-model-list-warm", daemon=True
        ).start()
    except Exception:  # noqa: BLE001
        st.warm_started = False


def picker_catalog(force_refresh: bool = False) -> list[str] | None:
    """Provider-owned model picker catalog (``ProviderProfile.picker_catalog``).

    Contract (``hermes_cli/models.py::_catalog_fetcher``): called as
    ``hook(force_refresh)``; a returned list is used as-is, ``None`` falls
    through to the generic profile fetch (``fetch_models`` + curated merge).

    - Cache-first (``force_refresh=False``): chat/tool ids from the
      memory/disk catalog cache, plus current ``:free`` promo variants
      (keyless probe) and attested ``:fast`` variants. Never blocks on a
      keyed HTTP fetch. When the plugin cache is cold, the row Hermes wrote
      on the last refresh (``provider_models_cache.json``) is mirrored in
      first, so after one refresh every later open — even a cold plugin
      cache, even with the gateway down — lists every model instantly. A
      fully cold start returns ``None`` (the generic path then does one
      live fetch and core persists it for next time).
    - ``force_refresh=True``: the live fetch path (keyed ``/v1/models`` +
      promo probe), seeding the cache — used by ``/model --refresh``.

    Fails open: any error returns ``None`` so Hermes' generic path takes over.
    """
    try:
        if force_refresh:
            api_key, base_url = _resolve_credentials()
            live = fetch_v1_catalog(
                api_key=api_key, base_url=base_url, timeout=_PICKER_FETCH_TIMEOUT_S
            )
            free = fetch_free_suffix_slugs(
                timeout=min(_FREE_PROBE_TIMEOUT_S, _PICKER_FETCH_TIMEOUT_S)
            )
            merged = merge_free_slugs(live, free)
            entries = get_cached_entries(warm=False)
        else:
            entries = get_cached_entries(warm=False)
            if not entries:
                # Cold plugin cache: serve the list core persisted on the
                # last refresh (mirrored into the plugin cache) before
                # falling through to a blocking live fetch.
                seeded = seed_from_core_disk_cache()
                if seeded is None:
                    return None
                entries = get_cached_entries(warm=False)
            if entries:
                warm_model_list_async()
            if not entries:
                return None
            ids = [mid for mid, entry in entries.items() if entry_is_chat_tool(entry)]
            if not ids:
                return None
            free = fetch_free_suffix_slugs(timeout=_FREE_PROBE_TIMEOUT_S)
            merged = merge_free_slugs(ids, free)
        # Suffixed ids mirrored from core's row are re-attested here: a
        # mirrored ``X:fast`` marks base ``X``'s fast path, so the variant is
        # re-derived below instead of being served as a stale entry.
        fast = fast_suffix_slugs(entries, listed=merged or ())
        return merge_fast_slugs(merged, fast)
    except Exception:  # noqa: BLE001 - a picker hook must never raise into Hermes
        return None
