"""Tests for picker UX: ``:fast`` attestation parsing, the pure fast-variant
builders, the ``fetch_models`` merge ordering, and the cache-first
``picker_catalog`` hook (cold / warm / force_refresh).

The gateway runs ``<slug>:fast`` on a priority tier at 2x standard rates and
attests it via ``service_tier_pricing_enabled`` / ``pricing.priority`` on
``/v1/models`` rows (live today: ``deepseek-v4.1-flash-uncensored``,
``gpt-5.6-sol``). Everything here is offline; rows are live-shaped captures.
Tests touching post-v0.21.6 core seams skip on the floor (CI runs v0.21.6).
"""

from __future__ import annotations

import importlib
import sys

import pytest

# Live-shaped /v1/models rows: one model attested by both fields, one by
# pricing.priority alone (flag False), one with no fast path (flag False,
# priority null), and a non-chat TTS row the picker must filter out.
FAST_ROWS = [
    {
        "id": "deepseek-v4.1-flash-uncensored",
        "object": "model",
        "supports_completions": True,
        "supports_tools": True,
        "service_tier_pricing_enabled": True,
        "pricing": {
            "input_nano_usd_per_million_tokens": 190000000,
            "output_nano_usd_per_million_tokens": 510000000,
            "priority": {
                "input_nano_usd_per_million_tokens": 380000000,
                "output_nano_usd_per_million_tokens": 1020000000,
            },
        },
    },
    {
        "id": "gpt-5.6-sol",
        "object": "model",
        "supports_completions": True,
        "supports_tools": True,
        "service_tier_pricing_enabled": False,
        "pricing": {
            "input_nano_usd_per_million_tokens": 1000000000,
            "output_nano_usd_per_million_tokens": 5000000000,
            "priority": {
                "input_nano_usd_per_million_tokens": 2000000000,
                "output_nano_usd_per_million_tokens": 10000000000,
            },
        },
    },
    {
        "id": "deepseek-v4-flash",
        "object": "model",
        "supports_completions": True,
        "supports_tools": True,
        "service_tier_pricing_enabled": False,
        "pricing": {
            "input_nano_usd_per_million_tokens": 190000000,
            "output_nano_usd_per_million_tokens": 510000000,
            "priority": None,
        },
    },
    {
        "id": "eleven_flash_v2_5",
        "object": "model",
        "supports_completions": False,
        "supports_tools": False,
    },
]

CHAT_IDS = [
    "deepseek-v4.1-flash-uncensored",
    "gpt-5.6-sol",
    "deepseek-v4-flash",
]
FAST_VARIANTS = (
    "deepseek-v4.1-flash-uncensored:fast",
    "gpt-5.6-sol:fast",
)


def _field_supported(name: str) -> bool:
    """True when the installed ProviderProfile dataclass declares *name*."""
    try:
        from providers.base import ProviderProfile
    except Exception:  # noqa: BLE001 - Hermes absent → floor-safe skip
        return False
    return name in getattr(ProviderProfile, "__dataclass_fields__", {})


@pytest.fixture(scope="module")
def picker(plugin):
    return importlib.import_module(f"{plugin.__name__}.picker")


@pytest.fixture(scope="module")
def catalog(plugin):
    return importlib.import_module(f"{plugin.__name__}.catalog")


@pytest.fixture(autouse=True)
def _clean_catalog_cache(catalog, monkeypatch, tmp_path):
    """Isolate every test's in-memory + disk catalog cache (same as test_catalog).

    ``picker`` imports ``_hermes_home_dir`` by name, so its copy must be
    patched too — otherwise the core-disk mirror reads the real
    $HERMES_HOME/provider_models_cache.json and tests depend on the machine.
    """
    import importlib as _il

    monkeypatch.setattr(catalog, "_hermes_home_dir", lambda: tmp_path)
    picker_mod = _il.import_module(f"{catalog.__package__}.picker")
    monkeypatch.setattr(picker_mod, "_hermes_home_dir", lambda: tmp_path)
    monkeypatch.setattr(picker_mod, "_core_credential_fingerprint", lambda: "")
    catalog.invalidate_catalog_cache()
    yield
    catalog.invalidate_catalog_cache()


class TestFastPathParsing:
    def test_parses_flag_and_priority_tier(self, catalog):
        _, entries = catalog.parse_v1_catalog(FAST_ROWS)
        ds = entries["deepseek-v4.1-flash-uncensored"]
        assert ds["service_tier_pricing_enabled"] is True
        # Priority tier kept verbatim: presence is the attestation.
        assert ds["pricing"]["priority"]["input_nano_usd_per_million_tokens"] == 380000000
        assert ds["pricing"]["input"] == "190000000"  # standard tier still normalized

    def test_priority_alone_attests(self, catalog):
        _, entries = catalog.parse_v1_catalog(FAST_ROWS)
        sol = entries["gpt-5.6-sol"]
        assert sol["service_tier_pricing_enabled"] is False
        assert isinstance(sol["pricing"]["priority"], dict)

    def test_no_fast_path_parses_flag_false_and_no_priority(self, catalog):
        _, entries = catalog.parse_v1_catalog(FAST_ROWS)
        flash = entries["deepseek-v4-flash"]
        assert flash["service_tier_pricing_enabled"] is False
        assert "priority" not in flash["pricing"]

    def test_absent_fields_stay_absent(self, catalog):
        # Old-shape rows (pre-attestation caches) parse unchanged.
        _, entries = catalog.parse_v1_catalog(
            [{"id": "x", "pricing": {"input_nano_usd_per_million_tokens": 1}}]
        )
        assert "service_tier_pricing_enabled" not in entries["x"]
        assert "priority" not in entries["x"]["pricing"]

    def test_priority_survives_without_standard_rates(self, catalog):
        _, entries = catalog.parse_v1_catalog(
            [{"id": "y", "pricing": {"priority": {"input_nano_usd_per_million_tokens": 5}}}]
        )
        assert entries["y"]["pricing"]["priority"] == {"input_nano_usd_per_million_tokens": 5}

    @pytest.mark.parametrize("priority", [None, "yes", 5, []])
    def test_non_dict_priority_is_dropped(self, catalog, priority):
        _, entries = catalog.parse_v1_catalog(
            [{"id": "z", "pricing": {"input_nano_usd_per_million_tokens": 1, "priority": priority}}]
        )
        assert "priority" not in entries["z"]["pricing"]

    def test_non_bool_flag_is_dropped(self, catalog):
        _, entries = catalog.parse_v1_catalog(
            [{"id": "w", "service_tier_pricing_enabled": "true"}]
        )
        assert "service_tier_pricing_enabled" not in entries["w"]


class TestEntryHasFastPath:
    @pytest.mark.parametrize(
        "entry",
        [
            {"service_tier_pricing_enabled": True},
            {"pricing": {"priority": {"input_nano_usd_per_million_tokens": 1}}},
            {"pricing": {"priority": {}}},  # non-null dict attests per gateway shape
            {"service_tier_pricing_enabled": True, "pricing": {"priority": None}},
        ],
    )
    def test_attested(self, picker, entry):
        assert picker.entry_has_fast_path(entry) is True

    @pytest.mark.parametrize(
        "entry",
        [
            None,
            {},
            "x",
            {"service_tier_pricing_enabled": False},
            {"service_tier_pricing_enabled": "true"},
            {"pricing": None},
            {"pricing": {"priority": None}},
            {"pricing": {"priority": "yes"}},
            {"pricing": {}},
        ],
    )
    def test_not_attested(self, picker, entry):
        assert picker.entry_has_fast_path(entry) is False


class TestFastSuffixSlugs:
    def test_live_shape_yields_both_fast_variants(self, picker, catalog):
        _, entries = catalog.parse_v1_catalog(FAST_ROWS)
        assert picker.fast_suffix_slugs(entries) == FAST_VARIANTS

    def test_no_attestation_yields_nothing(self, picker):
        entries = {
            "a": {"service_tier_pricing_enabled": False, "pricing": {"priority": None}},
            "b": {"pricing": {"input": "1"}},
        }
        assert picker.fast_suffix_slugs(entries) == ()

    @pytest.mark.parametrize(
        "entries",
        [None, [], "x", 42, {"a": None}, {7: {"service_tier_pricing_enabled": True}}],
    )
    def test_malformed_entries_are_tolerated(self, picker, entries):
        assert picker.fast_suffix_slugs(entries) == ()

    def test_dedupes_case_insensitively(self, picker):
        entries = {
            "Dup": {"service_tier_pricing_enabled": True},
            "dup": {"service_tier_pricing_enabled": True},
        }
        assert picker.fast_suffix_slugs(entries) == ("Dup:fast",)

    def test_suffixed_ids_are_not_double_suffixed(self, picker):
        attested = {"service_tier_pricing_enabled": True}
        entries = {"x:fast": attested, "y:free": attested, "z:online": attested, "ok": attested}
        assert picker.fast_suffix_slugs(entries) == ("ok:fast",)

    def test_blank_and_non_string_ids_are_skipped(self, picker):
        attested = {"service_tier_pricing_enabled": True}
        entries = {"": attested, "   ": attested, "ok": attested}
        assert picker.fast_suffix_slugs(entries) == ("ok:fast",)

    def test_listed_restricts_to_listed_bases(self, picker):
        attested = {"service_tier_pricing_enabled": True}
        entries = {"a": attested, "b": attested, "c": attested}
        assert picker.fast_suffix_slugs(entries, listed=["a", "b:free", "unknown"]) == (
            "a:fast",
            "b:fast",
        )

    def test_listed_case_insensitive(self, picker):
        entries = {"Model-X": {"service_tier_pricing_enabled": True}}
        assert picker.fast_suffix_slugs(entries, listed=["model-x:free"]) == ("Model-X:fast",)

    def test_empty_listed_yields_nothing(self, picker):
        entries = {"a": {"service_tier_pricing_enabled": True}}
        assert picker.fast_suffix_slugs(entries, listed=[]) == ()
        assert picker.fast_suffix_slugs(entries, listed=()) == ()

    def test_listed_none_means_unrestricted(self, picker):
        entries = {"a": {"service_tier_pricing_enabled": True}}
        assert picker.fast_suffix_slugs(entries, listed=None) == ("a:fast",)

    @pytest.mark.parametrize("listed", ["not-a-list", 42, [None, 7]])
    def test_malformed_listed_yields_nothing(self, picker, listed):
        entries = {"a": {"service_tier_pricing_enabled": True}}
        assert picker.fast_suffix_slugs(entries, listed=listed) == ()


class TestMergeFastSlugs:
    def test_no_variants_keeps_live_unchanged(self, picker):
        live = ["a", "b"]
        assert picker.merge_fast_slugs(live, ()) is live
        assert picker.merge_fast_slugs(None, ()) is None

    def test_appends_variants_after_live(self, picker):
        assert picker.merge_fast_slugs(["a", "b"], ("a:fast",)) == ["a", "b", "a:fast"]

    def test_deduplicates_case_insensitively(self, picker):
        assert picker.merge_fast_slugs(["a", "B:fast"], ("b:fast", "c:fast")) == [
            "a",
            "B:fast",
            "c:fast",
        ]

    def test_variants_alone_when_live_failed(self, picker):
        assert picker.merge_fast_slugs(None, ("c:fast",)) == ["c:fast"]
        assert picker.merge_fast_slugs([], ("c:fast",)) == ["c:fast"]

    def test_neither_source_yields_none(self, picker):
        assert picker.merge_fast_slugs([], ()) is None


class TestFetchModelsFastMerge:
    """fetch_models merges :fast AFTER :free, scoped to listed models."""

    def _patch(self, monkeypatch, plugin, *, live, free):
        owner = sys.modules[type(plugin.experientiallabs).__module__]
        captured = {}

        def fake_catalog(**kwargs):
            captured.update(kwargs)
            return live

        def fake_probe(*, timeout=4.0):
            captured["probe_timeout"] = timeout
            return free

        monkeypatch.setattr(owner, "fetch_v1_catalog", fake_catalog)
        monkeypatch.setattr(owner, "fetch_free_suffix_slugs", fake_probe)
        return captured

    def test_fast_variants_merge_after_free(self, plugin, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._patch(
            monkeypatch,
            plugin,
            live=list(CHAT_IDS),
            free=("gpt-5.6-sol:free",),
        )
        assert plugin.experientiallabs.fetch_models() == (
            CHAT_IDS + ["gpt-5.6-sol:free"] + list(FAST_VARIANTS)
        )

    def test_cold_cache_adds_nothing(self, plugin, monkeypatch):
        # Exact-list contract shared with test_free_models.py: no cache, no
        # :fast rows, regardless of what a warm disk cache might attest.
        self._patch(monkeypatch, plugin, live=["a", "b"], free=("b:free", "c:free"))
        assert plugin.experientiallabs.fetch_models() == ["a", "b", "b:free", "c:free"]

    def test_attested_but_unlisted_model_gets_no_variant(self, plugin, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._patch(monkeypatch, plugin, live=["deepseek-v4-flash"], free=())
        assert plugin.experientiallabs.fetch_models() == ["deepseek-v4-flash"]

    def test_both_probes_failed_with_warm_cache_yields_none(self, plugin, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._patch(monkeypatch, plugin, live=None, free=())
        assert plugin.experientiallabs.fetch_models() is None

    def test_free_variant_base_derives_fast_once(self, plugin, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._patch(monkeypatch, plugin, live=["gpt-5.6-sol"], free=("gpt-5.6-sol:free",))
        assert plugin.experientiallabs.fetch_models() == [
            "gpt-5.6-sol",
            "gpt-5.6-sol:free",
            "gpt-5.6-sol:fast",
        ]

    def test_live_failure_free_only_list_derives_attested_fast(self, plugin, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._patch(monkeypatch, plugin, live=None, free=("gpt-5.6-sol:free",))
        assert plugin.experientiallabs.fetch_models() == [
            "gpt-5.6-sol:free",
            "gpt-5.6-sol:fast",
        ]


class TestPickerCatalogHook:
    def _no_keyed_fetch(self, monkeypatch, picker):
        def forbid(**kwargs):
            raise AssertionError("cache-first picker must not do a keyed fetch")

        monkeypatch.setattr(picker, "fetch_v1_catalog", forbid)

    def _no_core_cache(self, monkeypatch, picker):
        monkeypatch.setattr(picker, "read_core_disk_models", lambda: None)

    def test_cold_cache_returns_none_without_network(self, picker, monkeypatch):
        self._no_keyed_fetch(monkeypatch, picker)
        self._no_core_cache(monkeypatch, picker)

        def forbid_probe(*, timeout=4.0):
            raise AssertionError("cold cache must fall through before the promo probe")

        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", forbid_probe)
        assert picker.picker_catalog(False) is None

    def test_warm_cache_lists_chat_tool_ids_plus_free_plus_fast(self, picker, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
        self._no_keyed_fetch(monkeypatch, picker)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ("gpt-5.6-sol:free",))
        result = picker.picker_catalog(False)
        assert result == CHAT_IDS + ["gpt-5.6-sol:free"] + list(FAST_VARIANTS)
        assert all(isinstance(m, str) for m in result)

    def test_warm_cache_without_chat_rows_returns_none(self, picker, catalog, monkeypatch):
        catalog.seed_catalog_from_v1_items([FAST_ROWS[3]], save_disk=False)  # TTS only
        self._no_keyed_fetch(monkeypatch, picker)

        def forbid_probe(*, timeout=4.0):
            raise AssertionError("no chat rows must fall through before the promo probe")

        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", forbid_probe)
        assert picker.picker_catalog(False) is None

    def test_force_refresh_runs_the_live_fetch(self, picker, catalog, monkeypatch):
        captured = {}

        def fake_resolve():
            return "tok", "https://gw.test/v1"

        def fake_catalog(**kwargs):
            captured.update(kwargs)
            ids, _ = catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
            return ids

        monkeypatch.setattr(picker, "_resolve_credentials", fake_resolve)
        monkeypatch.setattr(picker, "fetch_v1_catalog", fake_catalog)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        result = picker.picker_catalog(True)
        assert result == CHAT_IDS + list(FAST_VARIANTS)
        assert captured["api_key"] == "tok"
        assert captured["base_url"] == "https://gw.test/v1"
        assert captured["timeout"] == picker._PICKER_FETCH_TIMEOUT_S

    def test_force_refresh_seeds_cache_for_the_next_cache_first_call(self, picker, catalog, monkeypatch):
        monkeypatch.setattr(picker, "_resolve_credentials", lambda: ("", ""))

        def fake_catalog(**kwargs):
            ids, _ = catalog.seed_catalog_from_v1_items(FAST_ROWS, save_disk=False)
            return ids

        monkeypatch.setattr(picker, "fetch_v1_catalog", fake_catalog)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        first = picker.picker_catalog(True)
        self._no_keyed_fetch(monkeypatch, picker)
        assert picker.picker_catalog(False) == first

    def test_force_refresh_failure_falls_through(self, picker, monkeypatch):
        monkeypatch.setattr(picker, "_resolve_credentials", lambda: ("", ""))
        monkeypatch.setattr(picker, "fetch_v1_catalog", lambda **kwargs: None)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        assert picker.picker_catalog(True) is None

    def test_force_refresh_live_failure_keeps_free_variants(self, picker, monkeypatch):
        monkeypatch.setattr(picker, "_resolve_credentials", lambda: ("", ""))
        monkeypatch.setattr(picker, "fetch_v1_catalog", lambda **kwargs: None)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ("x:free",))
        assert picker.picker_catalog(True) == ["x:free"]

    @pytest.mark.parametrize("force_refresh", [False, True])
    def test_hook_fails_open_on_internal_error(self, picker, monkeypatch, force_refresh):
        def boom(*args, **kwargs):
            raise RuntimeError("cache exploded")

        monkeypatch.setattr(picker, "get_cached_entries", boom)
        monkeypatch.setattr(picker, "_resolve_credentials", lambda: ("", ""))
        monkeypatch.setattr(picker, "fetch_v1_catalog", boom)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        assert picker.picker_catalog(force_refresh) is None


class TestCoreDiskCacheMirror:
    """The cache-first picker mirrors core's provider_models_cache.json row.

    After one refresh, Hermes persists the full /v1/models list in
    $HERMES_HOME/provider_models_cache.json; a later /model open (even a
    cold plugin cache) must serve every cached model instantly — no
    refresh click, no keyed HTTP.
    """

    def _write_core_row(self, picker, tmp_path, models, *, at=None, fp=None, fallback=False):
        import json
        import time as _time

        row = {"models": list(models), "at": at if at is not None else _time.time()}
        if fp is not None:
            row["fp"] = fp
        if fallback:
            row["fallback"] = True
        path = tmp_path / picker._CORE_CACHE_FILENAME
        path.write_text(json.dumps({picker._PROVIDER_SLUG: row}), encoding="utf-8")
        return path

    def test_read_core_disk_models_returns_ids_and_age(self, picker, tmp_path, monkeypatch):
        import time as _time

        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "fp123")
        self._write_core_row(picker, tmp_path, ["a", "b"], at=_time.time() - 30, fp="fp123")
        ids, age = picker.read_core_disk_models()
        assert ids == ["a", "b"]
        assert 25 <= age <= 35

    def test_read_core_disk_models_rejects_fallback_and_foreign_rows(self, picker, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "fp123")
        self._write_core_row(picker, tmp_path, ["a"], fallback=True)
        assert picker.read_core_disk_models() is None
        self._write_core_row(picker, tmp_path, ["a"], fp="other")
        assert picker.read_core_disk_models() is None

    def test_read_core_disk_models_missing_or_corrupt(self, picker, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        assert picker.read_core_disk_models() is None
        (tmp_path / picker._CORE_CACHE_FILENAME).write_text("{not json", encoding="utf-8")
        assert picker.read_core_disk_models() is None

    def test_seed_mirrors_core_row_into_plugin_cache(self, picker, catalog, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["m1", "m2"])
        seeded = picker.seed_from_core_disk_cache()
        assert seeded == ["m1", "m2"]
        entries = catalog.get_cached_entries(warm=False)
        assert set(entries) == {"m1", "m2"}

    def test_seed_strips_routing_suffixes_and_reatttests_fast(self, picker, catalog, tmp_path, monkeypatch):
        # B1 regression: core's row contains the hook's own suffixed output.
        # Suffixed ids must NOT be mirrored as entries (an ended :free promo
        # must not keep listing), but a mirrored X:fast re-attests X's fast path.
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["a", "a:fast", "expired-promo:free", "b"])
        seeded = picker.seed_from_core_disk_cache()
        assert seeded == ["a", "b"]
        entries = catalog.get_cached_entries(warm=False)
        assert set(entries) == {"a", "b"}
        assert entries["a"].get("service_tier_pricing_enabled") is True
        assert picker.entry_has_fast_path(entries["a"])
        assert not picker.entry_has_fast_path(entries["b"])

    def test_seed_marks_disk_cache_as_seeded_with_core_timestamp(self, picker, catalog, tmp_path, monkeypatch):
        # B2 regression: the disk mirror must carry the core row's own ts and
        # the seeded_from_core marker, so readers never treat the metadata-
        # light seed as a fresh rich catalog.
        import json as _json
        import time as _time

        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        core_at = _time.time() - 3000
        self._write_core_row(picker, tmp_path, ["m1"], at=core_at)
        assert picker.seed_from_core_disk_cache() == ["m1"]
        payload = _json.loads((tmp_path / "cache" / catalog._DISK_CACHE_FILENAME).read_text())
        assert payload.get("seeded_from_core") is True
        assert abs(payload["ts"] - core_at) < 1.0  # core row's age, not "now"
        assert catalog.disk_cache_is_seeded() is True

    def test_get_cached_entries_warms_on_seeded_disk_cache(self, picker, catalog, tmp_path, monkeypatch):
        # A seeded disk row is served but always triggers the background warm.
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["m1"])
        assert picker.seed_from_core_disk_cache() == ["m1"]
        catalog.invalidate_catalog_cache()
        warmed = []
        monkeypatch.setattr(catalog, "warm_catalog_async", lambda: warmed.append(1))
        entries = catalog.get_cached_entries(warm=True)
        assert set(entries) == {"m1"}
        assert warmed == [1]

    def test_seed_fail_open_on_parse_error(self, picker, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["m1"])

        def boom(items):
            raise RuntimeError("parse exploded")

        monkeypatch.setattr(picker, "parse_v1_catalog", boom)
        assert picker.seed_from_core_disk_cache() is None

    def test_seed_all_suffixed_row_yields_none(self, picker, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["only:free"])
        assert picker.seed_from_core_disk_cache() is None

    def test_read_core_disk_models_fails_closed_without_fingerprint(self, picker, tmp_path, monkeypatch):
        # Unknown fingerprint must not accept a row that carries one.
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["a"], fp="someone")
        assert picker.read_core_disk_models() is None

    def test_seed_rejects_stale_row(self, picker, tmp_path, monkeypatch):
        import time as _time

        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["m1"], at=_time.time() - picker._SEED_SERVE_TTL_S - 10)
        assert picker.seed_from_core_disk_cache() is None

    def test_cache_first_open_serves_core_row_without_keyed_fetch(self, picker, catalog, tmp_path, monkeypatch):
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        # Cold plugin cache, but core persisted a refresh earlier:
        self._write_core_row(picker, tmp_path, ["m1", "m2", "m3"])

        def forbid(**kwargs):
            raise AssertionError("cache-first picker must not do a keyed fetch")

        monkeypatch.setattr(picker, "fetch_v1_catalog", forbid)
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        assert picker.picker_catalog(False) == ["m1", "m2", "m3"]

    def test_cache_first_open_redrives_fast_from_mirrored_row(self, picker, catalog, tmp_path, monkeypatch):
        # A mirrored X:fast re-attests X's fast path; the picker output then
        # carries X:fast exactly once (re-derived, not mirrored as an entry).
        monkeypatch.setattr(picker, "_hermes_home_dir", lambda: tmp_path)
        monkeypatch.setattr(picker, "_core_credential_fingerprint", lambda: "")
        self._write_core_row(picker, tmp_path, ["m1", "m1:fast", "m2", "m2:free"])
        monkeypatch.setattr(picker, "fetch_v1_catalog", lambda **kw: (_ for _ in ()).throw(AssertionError("no keyed fetch")))
        monkeypatch.setattr(picker, "fetch_free_suffix_slugs", lambda *, timeout=4.0: ())
        result = picker.picker_catalog(False)
        assert result == ["m1", "m2", "m1:fast"]

    def test_fully_cold_start_still_falls_through(self, picker, monkeypatch):
        monkeypatch.setattr(picker, "read_core_disk_models", lambda: None)

        def forbid(**kwargs):
            raise AssertionError("no cache anywhere must not keyed-fetch")

        monkeypatch.setattr(picker, "fetch_v1_catalog", forbid)
        assert picker.picker_catalog(False) is None


class TestProfilePickerFields:
    NEW_KEYS = {"picker_catalog", "static_models", "picker_after", "registry_after"}

    def test_picker_fields_go_through_the_guard(self, plugin):
        assert self.NEW_KEYS <= set(plugin._OPTIONAL_PROFILE_FIELDS)
        assert plugin._OPTIONAL_PROFILE_FIELDS["static_models"] == plugin._FALLBACK_MODELS
        assert plugin._OPTIONAL_PROFILE_FIELDS["picker_after"] == "openrouter"
        assert plugin._OPTIONAL_PROFILE_FIELDS["registry_after"] == "openrouter"

    def test_guard_drops_them_on_a_simulated_floor(self, plugin):
        from providers.base import ProviderProfile

        fields = getattr(ProviderProfile, "__dataclass_fields__", {})
        floor_fields = {k: v for k, v in fields.items() if k not in self.NEW_KEYS}
        extra = {k: v for k, v in plugin._OPTIONAL_PROFILE_FIELDS.items() if k in floor_fields}
        assert not (self.NEW_KEYS & set(extra))

    def test_installed_profile_carries_the_fields(self, plugin, picker, monkeypatch):
        # The core-disk mirror must not leak the real $HERMES_HOME row into
        # this "cold cache" assertion: isolate it like the catalog cache.
        monkeypatch.setattr(picker, "read_core_disk_models", lambda: None)
        prof = plugin.experientiallabs
        if _field_supported("static_models"):
            assert prof.static_models == plugin._FALLBACK_MODELS
            assert prof.picker_after == "openrouter"
            assert prof.registry_after == "openrouter"
            assert prof.picker_catalog is picker.picker_catalog
            # Contract: single positional bool, list[str] | None; the isolated
            # cache is cold here, so the hook declines (falls through).
            assert prof.picker_catalog(False) is None
        else:  # floor: the guard kept the profile constructible without them
            assert getattr(prof, "static_models", ()) == ()
            assert getattr(prof, "picker_after", "") == ""
            assert getattr(prof, "registry_after", "") == ""
            assert getattr(prof, "picker_catalog", None) is None

    def test_static_catalog_serves_the_curated_row(self, plugin, monkeypatch):
        if not _field_supported("static_models"):
            pytest.skip("pre-floor Hermes: no static_models field")
        try:
            cli_models = importlib.import_module("hermes_cli.models")
        except Exception:  # noqa: BLE001
            cli_models = None
        static_catalog = getattr(cli_models, "static_catalog", None)
        if static_catalog is None:
            pytest.skip("pre-floor Hermes: no static_catalog seam")
        import providers

        monkeypatch.setattr(
            providers,
            "get_provider_profile",
            lambda name: plugin.experientiallabs if name == "experientiallabs" else None,
        )
        assert static_catalog("experientiallabs") == list(plugin._FALLBACK_MODELS)

    def test_catalog_fetcher_wraps_the_hook(self, plugin, picker, monkeypatch):
        if not _field_supported("picker_catalog"):
            pytest.skip("pre-floor Hermes: no picker_catalog field")
        try:
            cli_models = importlib.import_module("hermes_cli.models")
        except Exception:  # noqa: BLE001
            cli_models = None
        catalog_fetcher = getattr(cli_models, "_catalog_fetcher", None)
        if catalog_fetcher is None:
            pytest.skip("pre-floor Hermes: no _catalog_fetcher seam")
        import providers

        # Isolate the core-disk mirror so the "cold cache" assertion below
        # does not depend on the real $HERMES_HOME row.
        monkeypatch.setattr(picker, "read_core_disk_models", lambda: None)
        monkeypatch.setattr(
            providers,
            "get_provider_profile",
            lambda name: plugin.experientiallabs if name == "experientiallabs" else None,
        )
        fetcher = catalog_fetcher("experientiallabs")
        assert fetcher is not None
        # The wrapper calls hook(force_refresh) positionally; cold isolated
        # cache → None → Hermes' generic fetch path takes over.
        assert fetcher("experientiallabs", False) is None
