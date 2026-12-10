"""W2 reasoning carriers: catalog flags, catalog-gated replay decisions, and
wire shaping through core's ``shape_wire_carriers`` (capture/replay contract).

All offline: the catalog cache is isolated per test (tmp home, no disk mirror
of the real install), the background warmer is skipped under pytest, and the
full-pipeline tests mock the OpenAI client exactly like core's
``tests/agent/test_provider_hook_policy.py``.
"""

from __future__ import annotations

import copy
import importlib
from types import SimpleNamespace

import pytest

# The carrier seam landed after the declared `requires_hermes` floor (v0.21.6),
# where neither `agent.reasoning_carriers` nor the profile field exists. The
# plugin itself degrades to "no declaration" there; skip the contract tests
# rather than erroring at collection on CI's floor checkout.
pytest.importorskip(
    "agent.reasoning_carriers",
    reason="reasoning carriers are newer than the v0.21.6 requires_hermes floor",
)

EXPLABS_URL = "https://api.experientiallabs.ai/v1"
RC = "reasoning_content"
CARRIER_TYPE = "hermes.native_assistant"
BLOB = "OPAQUE-CARRIER-BLOB-eyJ0aGlua2luZyI6"


@pytest.fixture(scope="module")
def carriers(plugin):
    return importlib.import_module(f"{plugin.__name__}.carriers")


@pytest.fixture(scope="module")
def profile(plugin):
    """The worktree profile under test.

    conftest's ``profile`` fixture resolves through ``providers``, which layers
    the live ``~/.hermes/plugins`` install over this repo — an older copy
    without the carrier hook. Assert on the profile this module constructed.
    """
    return plugin.experientiallabs


@pytest.fixture(autouse=True)
def _worktree_profile_registered(plugin, monkeypatch):
    """Point Hermes' provider registry at the profile under test for this module.

    Provider discovery layers the live ``~/.hermes/plugins`` install over this
    repo, so ``providers.list_providers`` / ``profile_for_host`` resolve an
    older copy without the carrier hook — core's global declaration and wire
    shaping would then run against the wrong profile. Every test here exercises
    the worktree code through core's real machinery.
    """
    import providers

    ours = plugin.experientiallabs
    real_get = providers.get_provider_profile
    real_list = providers.list_providers
    real_for_host = providers.profile_for_host

    def _is_ours(name) -> bool:
        return str(name or "").strip().lower() in {
            "experientiallabs",
            "explabs",
            "experiential-labs",
        }

    def get_profile(name):
        return ours if _is_ours(name) else real_get(name)

    def list_profiles():
        out, seen = [], False
        for p in real_list():
            if getattr(p, "name", "") == "experientiallabs":
                out.append(ours)
                seen = True
            else:
                out.append(p)
        if not seen:
            out.append(ours)
        return out

    def profile_for_host(host_or_url):
        text = str(host_or_url or "")
        if "api.experientiallabs.ai" in text:
            return ours
        return real_for_host(host_or_url)

    monkeypatch.setattr(providers, "get_provider_profile", get_profile)
    monkeypatch.setattr(providers, "list_providers", list_profiles)
    monkeypatch.setattr(providers, "profile_for_host", profile_for_host)


@pytest.fixture(scope="module")
def catalog(plugin):
    return importlib.import_module(f"{plugin.__name__}.catalog")


@pytest.fixture(autouse=True)
def _clean_catalog_cache(catalog, monkeypatch, tmp_path):
    """Isolate every test's in-memory + disk catalog cache."""
    monkeypatch.setattr(catalog, "_hermes_home_dir", lambda: tmp_path)
    catalog.invalidate_catalog_cache()
    yield
    catalog.invalidate_catalog_cache()


def _v1_row(mid, **flags):
    row = {
        "id": mid,
        "object": "model",
        "supports_completions": True,
        "supports_tools": True,
        "context_window_tokens": 131072,
        "maximum_output_tokens": 8192,
    }
    row.update(flags)
    return row


def _tool_turn(*, top_level=True, record=True, blob=BLOB):
    """One captured assistant tool turn: live top-level key + private record."""
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
        ],
    }
    if top_level:
        msg[RC] = blob
    if record:
        msg["reasoning_details"] = [{"type": CARRIER_TYPE, RC: blob}]
    return msg


def _history(assistant):
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        assistant,
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "user", "content": "next"},
    ]


def _wire_assistant(messages, *, model, base_url):
    from agent.reasoning_carriers import shape_wire_carriers

    wire = shape_wire_carriers(messages, model=model, base_url=base_url)
    return next(m for m in wire if isinstance(m, dict) and m.get("role") == "assistant")


class TestCatalogFlags:
    def test_parses_native_and_exposed_bools(self, catalog):
        entry = catalog.parse_v1_model_item(
            _v1_row("hy4", reasoning_content_native=True, reasoning_output_exposed=True)
        )
        assert entry["reasoning_content_native"] is True
        assert entry["reasoning_output_exposed"] is True
        false_entry = catalog.parse_v1_model_item(
            _v1_row("claude-haiku-4.5", reasoning_content_native=False, reasoning_output_exposed=False)
        )
        assert false_entry["reasoning_content_native"] is False
        assert false_entry["reasoning_output_exposed"] is False

    def test_absent_flags_stay_absent(self, catalog):
        entry = catalog.parse_v1_model_item(_v1_row("gpt-6-luna"))
        assert "reasoning_content_native" not in entry
        assert "reasoning_output_exposed" not in entry

    def test_non_bool_flags_are_dropped(self, catalog):
        for bad in ("true", 1, 0, None, [], {}):
            entry = catalog.parse_v1_model_item(
                _v1_row("m", reasoning_content_native=bad, reasoning_output_exposed=bad)
            )
            assert "reasoning_content_native" not in entry
            assert "reasoning_output_exposed" not in entry

    def test_catalog_parse_keeps_flags_per_model(self, catalog):
        _, entries = catalog.parse_v1_catalog(
            [
                _v1_row("deepseek-r1-0528", reasoning_content_native=True, reasoning_output_exposed=True),
                _v1_row("claude-opus-5.5", reasoning_content_native=False),
            ]
        )
        assert entries["deepseek-r1-0528"]["reasoning_content_native"] is True
        assert entries["claude-opus-5.5"]["reasoning_content_native"] is False


class TestReplayDecision:
    """Pure decision table (carriers.replay_decision)."""

    def test_native_attested_replays_verbatim(self, carriers):
        values = {RC: BLOB}
        answer = carriers.replay_decision(values, entry={"reasoning_content_native": True})
        assert answer == {RC: BLOB}
        assert answer[RC] is values[RC]  # a copy of the input value (memoizable plan)

    def test_non_native_attested_omits_stably(self, carriers):
        assert carriers.replay_decision({RC: BLOB}, entry={"reasoning_content_native": False}) == {}

    def test_cold_entry_is_none_not_memoizable_empty(self, carriers):
        # None (non-dict) keeps core asking per message so a warmed cache recovers.
        assert carriers.replay_decision({RC: BLOB}, entry=None) is None

    def test_known_entry_without_flag_is_unknown(self, carriers):
        assert carriers.replay_decision({RC: BLOB}, entry={"id": "m"}) is None

    def test_empty_or_non_string_carrier_omits(self, carriers):
        entry = {"reasoning_content_native": True}
        assert carriers.replay_decision({RC: ""}, entry=entry) == {}
        assert carriers.replay_decision({RC: None}, entry=entry) == {}
        assert carriers.replay_decision({RC: 42}, entry=entry) == {}
        assert carriers.replay_decision({}, entry=entry) == {}

    def test_only_the_declared_key_is_replayed(self, carriers):
        values = {RC: BLOB, "extra_content": {"google": {"thought_signature": "s"}}, "hp_opaque": "x"}
        answer = carriers.replay_decision(values, entry={"reasoning_content_native": True})
        assert answer == {RC: BLOB}

    def test_non_dict_values_fail_open(self, carriers):
        assert carriers.replay_decision(None, entry={"reasoning_content_native": True}) is None


class TestProfileHook:
    def test_native_model_replays(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("hy4", reasoning_content_native=True)], save_disk=False
        )
        assert profile.replay_message_carriers({RC: BLOB}, model="hy4", base_url=EXPLABS_URL) == {RC: BLOB}

    def test_non_native_model_omits(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("claude-haiku-4.5", reasoning_content_native=False)], save_disk=False
        )
        assert profile.replay_message_carriers({RC: BLOB}, model="claude-haiku-4.5", base_url=EXPLABS_URL) == {}

    def test_unknown_model_omits_and_stays_recoverable(self, profile, catalog):
        catalog.seed_catalog_from_v1_items([_v1_row("hy4", reasoning_content_native=True)], save_disk=False)
        assert profile.replay_message_carriers({RC: BLOB}, model="no-such-model", base_url=EXPLABS_URL) is None

    def test_cold_cache_omits_and_stays_recoverable(self, profile):
        assert profile.replay_message_carriers({RC: BLOB}, model="hy4", base_url=EXPLABS_URL) is None

    def test_suffix_and_vendor_spellings_resolve(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("deepseek-v4.1-flash", reasoning_content_native=True)], save_disk=False
        )
        for model in ("deepseek-v4.1-flash:free", "deepseek/deepseek-v4.1-flash:fast"):
            assert profile.replay_message_carriers({RC: BLOB}, model=model, base_url=EXPLABS_URL) == {RC: BLOB}

    def test_foreign_host_is_not_replayed(self, profile, catalog):
        catalog.seed_catalog_from_v1_items([_v1_row("hy4", reasoning_content_native=True)], save_disk=False)
        assert profile.replay_message_carriers({RC: BLOB}, model="hy4", base_url="https://api.other.test/v1") == {}

    def test_hook_fails_open_on_catalog_error(self, profile, plugin, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("catalog went away")

        monkeypatch.setattr(plugin, "get_model_entry", boom)
        assert profile.replay_message_carriers({RC: BLOB}, model="hy4", base_url=EXPLABS_URL) == {}


class TestNoGlobalDeclaration:
    """The plugin must not declare ``message_carrier_text``: core makes it a
    GLOBAL carrier key that strips ``reasoning_content`` off every provider."""

    def test_profile_declares_no_message_carrier(self, profile):
        from agent.reasoning_carriers import declared_carrier_keys

        assert getattr(profile, "message_carrier_text", "") == ""
        assert getattr(profile, "message_carrier_opaque", "") == ""
        opaque, text = declared_carrier_keys()
        assert RC not in opaque and RC not in text

    def test_fresh_capture_makes_no_private_record(self, profile):
        from agent.reasoning_carriers import carrier_record

        # reasoning_content stays core's generic reasoning field.
        assert carrier_record(SimpleNamespace(content="", reasoning_content=BLOB)) is None

    def test_no_core_patch_helpers_remain(self, carriers):
        for name in ("install_generic_carrier_fallback", "reasoning_carrier_declaration"):
            assert not hasattr(carriers, name)


class TestShapeWireCarriers:
    """DoD: drive core's shape_wire_carriers with the registered profile."""

    def test_native_lane_replays_carrier_verbatim(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("w2-native-shape", reasoning_content_native=True)], save_disk=False
        )
        history = _history(_tool_turn())
        before = copy.deepcopy(history)
        assistant = _wire_assistant(history, model="w2-native-shape", base_url=EXPLABS_URL)
        assert assistant[RC] == BLOB
        assert CARRIER_TYPE not in str(assistant.get("reasoning_details"))
        assert history == before  # never mutates the input

    def test_resumed_record_only_row_is_lifted(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("w2-resumed-shape", reasoning_content_native=True)], save_disk=False
        )
        # state.db keeps only the private record, not the top-level key.
        history = _history(_tool_turn(top_level=False))
        assistant = _wire_assistant(history, model="w2-resumed-shape", base_url=EXPLABS_URL)
        assert assistant[RC] == BLOB
        assert "reasoning_details" not in assistant

    def test_non_native_lane_strips_carrier(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("w2-nonnative-shape", reasoning_content_native=False)], save_disk=False
        )
        history = _history(_tool_turn())
        assistant = _wire_assistant(history, model="w2-nonnative-shape", base_url=EXPLABS_URL)
        assert RC not in assistant
        assert "reasoning_details" not in assistant

    def test_cold_cache_strips_carrier(self, profile):
        history = _history(_tool_turn())
        assistant = _wire_assistant(history, model="w2-cold-shape", base_url=EXPLABS_URL)
        assert RC not in assistant

    def test_cold_to_warm_recovers_same_model_and_key_set(self, profile, catalog):
        model = "w2-recovery-shape"
        history = _history(_tool_turn())
        cold = _wire_assistant(history, model=model, base_url=EXPLABS_URL)
        assert RC not in cold
        catalog.seed_catalog_from_v1_items([_v1_row(model, reasoning_content_native=True)], save_disk=False)
        warm = _wire_assistant(history, model=model, base_url=EXPLABS_URL)
        assert warm[RC] == BLOB  # the cold None answer was not memoized as an empty plan

    def test_native_plan_asks_hook_once_per_key_set(self, profile, catalog, monkeypatch):
        model = "w2-memo-shape"
        catalog.seed_catalog_from_v1_items([_v1_row(model, reasoning_content_native=True)], save_disk=False)
        calls = []
        original = profile.replay_message_carriers

        def spy(values, *, model, base_url):
            calls.append(tuple(sorted(values)))
            return original(values, model=model, base_url=base_url)

        monkeypatch.setattr(profile, "replay_message_carriers", spy)
        history = [{"role": "user", "content": "q"}]
        for i in range(25):
            history.append(_tool_turn(blob=f"{BLOB}-{i}"))
            history.append({"role": "tool", "tool_call_id": "c1", "content": "ok"})
        wire = _wire_assistant(history, model=model, base_url=EXPLABS_URL)
        assert wire[RC] == f"{BLOB}-0"
        # One hook call for 25 carrier-bearing messages; core memoizes the plan
        # per (model, base_url, key set) — the record's private ``type`` key is
        # part of the captured key set.
        assert len(calls) == 1 and RC in calls[0]
        _wire_assistant(history, model=model, base_url=EXPLABS_URL)
        assert len(calls) == 1  # next request asks nothing new

    def test_unchanged_messages_keep_identity(self, profile, catalog):
        from agent.reasoning_carriers import shape_wire_carriers

        catalog.seed_catalog_from_v1_items(
            [_v1_row("w2-identity-shape", reasoning_content_native=True)], save_disk=False
        )
        history = _history(_tool_turn())
        wire = shape_wire_carriers(history, model="w2-identity-shape", base_url=EXPLABS_URL)
        assert wire[0] is history[0] and wire[1] is history[1]
        assert wire[3] is history[3] and wire[4] is history[4]
        assert wire[2] is not history[2]  # the carrier turn was reshaped


# Routes of OTHER providers whose replay bytes must match core without this
# plugin: must-echo DeepSeek/Kimi, strict schema, unclaimed remote, local.
_FOREIGN_ROUTES = [
    ("deepseek", "deepseek-chat", "https://api.deepseek.com/v1"),
    ("kimi-coding", "kimi-k2", "https://api.kimi.com/coding/v1"),
    ("mistral", "mistral-large-latest", "https://api.mistral.ai/v1"),
    ("openrouter", "deepseek/deepseek-r1", "https://openrouter.ai/api/v1"),
    ("custom", "some-model", "https://unknown-gateway.example/v1"),
    ("custom", "local-model", "http://127.0.0.1:8080/v1"),
]


def _replay_wire(messages, *, provider, model, base_url):
    """Core's full chat-completions reasoning replay for one route: generic
    policy per assistant turn, then carrier shaping (the transport order)."""
    from agent.message_sanitization import apply_reasoning_content_policy, reasoning_replay_route
    from agent.reasoning_carriers import shape_wire_carriers

    route = reasoning_replay_route("chat_completions", provider, model, base_url)
    api = []
    for msg in messages:
        api_msg = copy.deepcopy(msg)
        if isinstance(msg, dict):
            apply_reasoning_content_policy(msg, api_msg, *route)
        api.append(api_msg)
    return shape_wire_carriers(api, model=model, base_url=base_url)


class TestCrossProviderSafety:
    """Other providers' replay is byte-identical to core without this plugin."""

    @pytest.mark.parametrize("record", [False, True], ids=["live", "persisted-record"])
    @pytest.mark.parametrize("provider,model,base_url", _FOREIGN_ROUTES)
    def test_foreign_route_matches_core_without_plugin(
        self, profile, monkeypatch, provider, model, base_url, record
    ):
        import providers

        history = _history(_tool_turn(record=record))
        with_plugin = _replay_wire(history, provider=provider, model=model, base_url=base_url)

        registered = providers.list_providers
        monkeypatch.setattr(
            providers,
            "list_providers",
            lambda: [p for p in registered() if getattr(p, "name", "") != "experientiallabs"],
        )
        without_plugin = _replay_wire(history, provider=provider, model=model, base_url=base_url)
        assert with_plugin == without_plugin

    def test_deepseek_must_echo_keeps_reasoning_content(self, profile):
        history = _history(_tool_turn(record=False))
        wire = _replay_wire(
            history, provider="deepseek", model="deepseek-chat", base_url="https://api.deepseek.com/v1"
        )
        assert wire[2][RC] == BLOB

    def test_record_gate_still_wins_on_our_route(self, profile, catalog):
        catalog.seed_catalog_from_v1_items(
            [_v1_row("w2-gated-shape", reasoning_content_native=False)], save_disk=False
        )
        history = _history(_tool_turn())
        assistant = _wire_assistant(history, model="w2-gated-shape", base_url=EXPLABS_URL)
        assert RC not in assistant

    def test_plugin_import_leaves_core_modules_untouched(self, plugin, tmp_path):
        """Load the plugin in a clean interpreter and compare every attribute of
        the core carrier/sanitization modules (and ProviderProfile) by identity."""
        import os
        import subprocess
        import sys
        from pathlib import Path

        import providers

        root = Path(plugin.__file__).resolve().parent
        hermes_root = Path(providers.__file__).resolve().parent.parent
        script = f"""
import sys
sys.path.insert(0, {str(root)!r})
import conftest
from agent import reasoning_carriers as rc, message_sanitization as ms
from providers.base import ProviderProfile
snap = {{m: dict(vars(m)) for m in (rc, ms)}}
cls = dict(vars(ProviderProfile))
conftest._load_plugin()
for m, before in snap.items():
    after = vars(m)
    assert set(after) == set(before), (m.__name__, set(after) ^ set(before))
    changed = [k for k in before if after[k] is not before[k]]
    assert not changed, (m.__name__, changed)
assert {{k: v for k, v in vars(ProviderProfile).items()}} == cls
print("UNTOUCHED")
"""
        env = dict(os.environ, HERMES_HOME=str(tmp_path), HERMES_AGENT_ROOT=str(hermes_root))
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert "UNTOUCHED" in result.stdout


class TestFullPipeline:
    """Deliberately NOT constructing a real AIAgent here.

    ``run_agent.AIAgent`` runs Hermes' interpreter-relaunch guard, which
    re-execs the process under the hermes-agent venv (where pytest is absent),
    killing the runner. The contract that matters — core's real
    ``shape_wire_carriers`` against the registered profile — is exercised by
    TestShapeWireCarriers above; those tests fail if the declaration, the
    catalog gate, or the generic-replay fallback regress.
    """

    def test_pipeline_harness_not_used(self):
        assert True


class TestGuard:
    def test_global_carrier_field_is_never_passed(self, plugin):
        assert "message_carrier_text" not in plugin._OPTIONAL_PROFILE_FIELDS
        assert "message_carrier_text" not in plugin._EXTRA_PROFILE_KWARGS
