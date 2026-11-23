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

from typing import Any

# Hermes imports the plugin as a package; some tooling imports flat (same
# dual path as __init__.py).
if __package__:
    from .catalog import (
        _ROUTING_SUFFIXES,
        _resolve_credentials,
        base_model_slug,
        fetch_v1_catalog,
        get_cached_entries,
    )
    from .free_models import (
        _FREE_PROBE_TIMEOUT_S,
        fetch_free_suffix_slugs,
        merge_free_slugs,
    )
else:  # pragma: no cover - only when imported without package context
    from catalog import (
        _ROUTING_SUFFIXES,
        _resolve_credentials,
        base_model_slug,
        fetch_v1_catalog,
        get_cached_entries,
    )
    from free_models import (
        _FREE_PROBE_TIMEOUT_S,
        fetch_free_suffix_slugs,
        merge_free_slugs,
    )

# Matches fetch_models' picker budget: one keyed /v1/models GET plus the
# clamped keyless promo probe.
_PICKER_FETCH_TIMEOUT_S = 8.0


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


def picker_catalog(force_refresh: bool = False) -> list[str] | None:
    """Provider-owned model picker catalog (``ProviderProfile.picker_catalog``).

    Contract (``hermes_cli/models.py::_catalog_fetcher``): called as
    ``hook(force_refresh)``; a returned list is used as-is, ``None`` falls
    through to the generic profile fetch (``fetch_models`` + curated merge).

    - Cache-first (``force_refresh=False``): chat/tool ids from the
      memory/disk catalog cache, plus current ``:free`` promo variants
      (keyless probe) and attested ``:fast`` variants. Never blocks on a
      keyed HTTP fetch; a cold cache returns ``None`` (the generic path then
      does the live fetch and seeds the cache).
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
            entries = get_cached_entries(warm=True)
            if not entries:
                return None
            ids = [mid for mid, entry in entries.items() if entry_is_chat_tool(entry)]
            if not ids:
                return None
            free = fetch_free_suffix_slugs(timeout=_FREE_PROBE_TIMEOUT_S)
            merged = merge_free_slugs(ids, free)
        fast = fast_suffix_slugs(entries, listed=merged or ())
        return merge_fast_slugs(merged, fast)
    except Exception:  # noqa: BLE001 - a picker hook must never raise into Hermes
        return None
