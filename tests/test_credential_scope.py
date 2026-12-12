"""Profile-scoped credentials and private-import hygiene (NousResearch/hermes-agent#167368).

One gateway process can serve several Hermes profiles, and ``os.environ`` holds
the *launch* profile's values. Every credential read here must therefore fail
closed rather than fall back to bare ``os.environ``. All network is stubbed.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

from tests.test_media_backends import BACKENDS, _load

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalog(plugin):
    return importlib.import_module(f"{plugin.__name__}.catalog")


@pytest.fixture(autouse=True)
def _launch_profile_env(monkeypatch):
    """Simulate a gateway launched with ANOTHER profile's key and base URL."""
    monkeypatch.setenv("EXPLABS_API_KEY", "launch-profile-key")
    monkeypatch.setenv("EXPERIENTIALLABS_API_KEY", "launch-profile-fallback-key")
    monkeypatch.setenv("EXPLABS_BASE_URL", "https://launch-profile.example/v1")


def _stub_runtime_provider(monkeypatch, fn):
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.runtime_provider",
        types.SimpleNamespace(resolve_runtime_provider=fn),
    )


def _boom(**_kwargs):
    raise RuntimeError("no profile scope")


class _FakeResp:
    status_code = 200

    def json(self):
        return {"model": {"slug": "m", "max_input_tokens": 1234}}


def _install_fake_httpx(monkeypatch, calls):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None):
            calls.append((url, dict(headers or {})))
            return _FakeResp()

    monkeypatch.setitem(sys.modules, "httpx", types.SimpleNamespace(Client=FakeClient))


# --- blocking: fail-closed profile resolution ------------------------------


class TestResolveCredentialsFailsClosed:
    def test_resolver_error_returns_no_key_and_default_base(self, catalog, monkeypatch):
        _stub_runtime_provider(monkeypatch, _boom)
        key, base = catalog._resolve_credentials()
        assert key == ""
        assert base == catalog._DEFAULT_BASE_URL

    def test_non_dict_resolver_result_returns_no_key(self, catalog, monkeypatch):
        _stub_runtime_provider(monkeypatch, lambda **_kw: None)
        key, base = catalog._resolve_credentials()
        assert key == ""
        assert base == catalog._DEFAULT_BASE_URL

    def test_resolver_success_still_returns_profile_key(self, catalog, monkeypatch):
        _stub_runtime_provider(
            monkeypatch,
            lambda **_kw: {"api_key": " scoped-key ", "base_url": "https://x.example/v1/"},
        )
        assert catalog._resolve_credentials() == ("scoped-key", "https://x.example/v1")

    def test_warm_skips_keyed_fetch_when_resolver_errors(self, catalog, monkeypatch):
        _stub_runtime_provider(monkeypatch, _boom)
        keyed = []
        monkeypatch.setattr(catalog, "fetch_v1_catalog", lambda **kw: keyed.append(kw))
        monkeypatch.setattr(catalog, "_warm_public_meta_sync", lambda: None)
        catalog.invalidate_catalog_cache()
        catalog._warm_catalog_sync()
        assert keyed == []


# --- recommended: key only to the default detail host ----------------------


class TestDetailHostKeyScope:
    @pytest.mark.parametrize(
        "base_url", ["", "https://api.experientiallabs.ai/v1", "https://api.experientiallabs.ai/v1/"]
    )
    def test_default_base_sends_key(self, catalog, monkeypatch, base_url):
        catalog.invalidate_catalog_cache()
        calls = []
        _install_fake_httpx(monkeypatch, calls)
        assert catalog.fetch_model_context_live("m", api_key="k", base_url=base_url) == 1234
        assert calls[0][1].get("Authorization") == "Bearer k"

    @pytest.mark.parametrize(
        "base_url",
        [
            "https://proxy.example/v1",
            "http://api.experientiallabs.ai/v1",
            "https://api.experientiallabs.ai.evil.example/v1",
            "https://staging.experientiallabs.ai/v1",
        ],
    )
    def test_custom_base_omits_key(self, catalog, monkeypatch, base_url):
        catalog.invalidate_catalog_cache()
        calls = []
        _install_fake_httpx(monkeypatch, calls)
        assert catalog.fetch_model_context_live("m", api_key="k", base_url=base_url) == 1234
        assert "Authorization" not in calls[0][1]


# --- recommended: no private Hermes imports --------------------------------


class TestNoPrivateImports:
    @pytest.mark.parametrize(
        "needle",
        ["_cache_scope_from_session_id", "_profile_user_agent", "nous_portal_tags"],
    )
    def test_source_does_not_import_private_core_helpers(self, needle):
        for name in ("__init__.py", "catalog.py"):
            assert needle not in (REPO / name).read_text(encoding="utf-8"), (name, needle)

    def test_version_lookup_uses_no_core_module(self):
        for name in ("__init__.py", "catalog.py"):
            assert "hermes_cli.version_info" not in (REPO / name).read_text(encoding="utf-8")

    def test_user_agent_is_hermes_cli(self, catalog):
        assert catalog._user_agent().startswith("hermes-cli")

    def test_user_agent_and_client_tag_carry_known_version(self, plugin, catalog, monkeypatch):
        import importlib.metadata as md

        monkeypatch.setattr(md, "version", lambda _name: "0.30.1")
        mod = sys.modules[plugin.__name__]
        assert catalog._user_agent() == "hermes-cli/0.30.1"
        assert mod._build_explabs_tags(None)["client"] == "hermes-client-v0.30.1"

    def test_unknown_version_falls_back_to_bare_ua_and_no_client_tag(
        self, plugin, catalog, monkeypatch
    ):
        import importlib.metadata as md

        monkeypatch.setattr(md, "version", lambda _name: "0.0.0")
        mod = sys.modules[plugin.__name__]
        assert catalog._user_agent() == "hermes-cli"
        assert "client" not in mod._build_explabs_tags(None)

    def test_cron_session_ids_share_one_sticky_scope(self, plugin):
        mod = sys.modules[plugin.__name__]
        a = mod._sticky_session_id("cron_job42_20261212_101010")
        b = mod._sticky_session_id("cron_job42_20261213_090000")
        assert a == b == "cron_job42"
        assert mod._sticky_session_id("sess_12345") == "sess_12345"
        assert mod._sticky_session_id("") is None

    def test_tags_keep_product_and_drop_conversation(self, plugin):
        mod = sys.modules[plugin.__name__]
        tags = mod._build_explabs_tags("sess_1")
        assert tags["product"] == "hermes-agent"
        assert "conversation" not in tags
        assert tags.get("client", "hermes-client-v").startswith("hermes-client-v")


# --- recommended: media siblings read through the profile secret scope ------


def _stub_secret_scope(monkeypatch, mapping=None, *, raise_unscoped=False):
    class UnscopedSecretError(RuntimeError):
        pass

    def get_secret(name, default=None):
        if raise_unscoped:
            raise UnscopedSecretError(name)
        return (mapping or {}).get(name, default)

    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        types.SimpleNamespace(get_secret=get_secret, UnscopedSecretError=UnscopedSecretError),
    )


@pytest.mark.parametrize("backend", BACKENDS)
class TestMediaSecretScope:
    @pytest.fixture(autouse=True)
    def _no_hermes_resolver(self, monkeypatch, backend):
        monkeypatch.setattr(_load(backend), "_secret_from_hermes", lambda: "")

    def test_key_and_base_come_from_profile_scope(self, monkeypatch, backend):
        _stub_secret_scope(
            monkeypatch,
            {"EXPLABS_API_KEY": "profile-key", "EXPLABS_BASE_URL": "https://p.example/v1/"},
        )
        module = _load(backend)
        assert module._api_key() == "profile-key"
        assert module._base_url() == "https://p.example/v1"

    def test_fallback_key_name_is_scoped_too(self, monkeypatch, backend):
        _stub_secret_scope(monkeypatch, {"EXPERIENTIALLABS_API_KEY": "profile-fb"})
        module = _load(backend)
        assert module._api_key() == "profile-fb"
        assert module._base_url() == module.DEFAULT_BASE_URL

    def test_unscoped_multiplex_read_fails_closed(self, monkeypatch, backend):
        _stub_secret_scope(monkeypatch, raise_unscoped=True)
        module = _load(backend)
        assert module._api_key() == ""
        assert module._base_url() == module.DEFAULT_BASE_URL

    def test_old_core_without_secret_scope_reads_process_env(self, monkeypatch, backend):
        monkeypatch.setitem(sys.modules, "agent.secret_scope", None)  # ImportError
        module = _load(backend)
        assert module._api_key() == "launch-profile-key"
        assert module._base_url() == "https://launch-profile.example/v1"
