"""Reasoning controls must only send levels every serving route accepts.

Bug report: "changing thinking is not supported on all models".

``GET /v1/models`` publishes ``supported_reasoning_efforts`` as the UNION of the
model's provider routes. The keyless ``GET /api/models`` catalog publishes the
per-route vocabulary under ``providers[].capabilities``. On gpt-5-nano the
union is ``none..xhigh`` but the azure_openai route only accepts
``minimal..high``; the gateway routed there and answered (live, 2026-12-10):

    400 {"error": {"message": "The effort parameter value 'none' is not
    supported by this model route. Supported values: 'minimal', 'low',
    'medium', 'high'.", "type": "invalid_request_error",
    "param": "reasoning_effort", "code": "unsupported_parameter"}}

(same for ``'xhigh'``). 31 of the 67 multi-route reasoning models in the live
catalog advertise at least one level some route rejects (``none`` on gpt-5,
claude-opus-4.x; ``xhigh``/``max``/``minimal`` on many others).

The plugin trusts the union, so turning thinking off (or picking xhigh) sends a
level the route 400s on. These tests describe the route-safe behaviour.
"""

from __future__ import annotations

import importlib

import pytest

# Live capture, GET /v1/models (2026-12-10), trimmed to the fields the plugin reads.
V1_GPT5_NANO = {
    "id": "gpt-5-nano",
    "object": "model",
    "supports_completions": True,
    "supports_tools": True,
    "supports_temperature": False,
    "supports_reasoning": True,
    "reasoning_effort": "medium",
    "supported_reasoning_efforts": ["none", "minimal", "low", "medium", "high", "xhigh"],
    "chat_max_tokens_field": "max_completion_tokens",
    "context_window_tokens": 400000,
    "maximum_output_tokens": 128000,
}

# Live capture, GET /api/models?limit=1000 (2026-12-10), trimmed.
PUBLIC_GPT5_NANO = {
    "model": {
        "slug": "gpt-5-nano",
        "input_modalities": ["text", "image", "pdf"],
        "max_input_tokens": 272000,
        "context_window": 400000,
        "max_output_tokens": 128000,
        "supported_params": {"tools": True, "reasoning": True, "structured_outputs": True},
    },
    "providers": [
        {
            "provider": "azure_openai",
            "capabilities": {
                "supports_reasoning": True,
                "supported_reasoning_efforts": ["minimal", "low", "medium", "high"],
                "reasoning_default_effort": "medium",
            },
        },
        {
            "provider": "experiential_cloud",
            "capabilities": {
                "supports_reasoning": True,
                "supported_reasoning_efforts": [
                    "none", "minimal", "low", "medium", "high", "xhigh",
                ],
                "reasoning_default_effort": "medium",
            },
        },
    ],
}

ROUTE_SAFE = ("minimal", "low", "medium", "high")


@pytest.fixture(scope="module")
def catalog(plugin):
    return importlib.import_module(f"{plugin.__name__}.catalog")


@pytest.fixture(autouse=True)
def _seeded(catalog, monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "_hermes_home_dir", lambda: tmp_path)
    catalog.invalidate_catalog_cache()
    catalog.seed_catalog_from_v1_items([V1_GPT5_NANO], save_disk=False)
    catalog.seed_public_catalog_meta({"models": [PUBLIC_GPT5_NANO]}, save_disk=False)
    yield
    catalog.invalidate_catalog_cache()


def _sent_effort(plugin, reasoning_config):
    _, top = plugin.experientiallabs.build_api_kwargs_extras(
        reasoning_config=reasoning_config, model="gpt-5-nano", session_id="s1"
    )
    return top.get("reasoning_effort")


class TestRouteSafeReasoning:
    @pytest.mark.parametrize(
        "reasoning_config",
        [{"enabled": False}, {"enabled": True, "effort": "none"}],
        ids=["enabled_false", "effort_none"],
    )
    def test_disable_not_sent_when_a_route_rejects_none(self, plugin, reasoning_config):
        # azure_openai 400s on reasoning_effort "none": omit (route default)
        # rather than send a level the gateway rejects.
        assert _sent_effort(plugin, reasoning_config) != "none"

    def test_effort_clamped_to_levels_every_route_accepts(self, plugin):
        # xhigh is only on experiential_cloud; azure_openai 400s on it.
        assert _sent_effort(plugin, {"enabled": True, "effort": "xhigh"}) == "high"

    def test_supported_reasoning_efforts_is_route_safe(self, plugin):
        # The tri-state hook feeds the Responses-wire clamp and the setup
        # picker; advertising the union offers levels that 400.
        assert plugin.experientiallabs.supported_reasoning_efforts("gpt-5-nano") == ROUTE_SAFE

    def test_level_every_route_accepts_is_unchanged(self, plugin):
        # Control: a level all routes accept still goes out verbatim.
        assert _sent_effort(plugin, {"enabled": True, "effort": "low"}) == "low"


class TestRouteIntersectionPlumbing:
    def test_v1_refresh_keeps_route_safe_narrowing(self, plugin, catalog):
        # A /v1/models refresh after the public merge brings the union back;
        # the carried route set must narrow it again.
        catalog.seed_catalog_from_v1_items([V1_GPT5_NANO], save_disk=False)
        assert plugin.experientiallabs.supported_reasoning_efforts("gpt-5-nano") == ROUTE_SAFE

    def test_disjoint_routes_keep_v1_vocabulary(self, catalog):
        # Empty intersection: no usable signal, fail open to /v1/models.
        row = {
            "model": {"slug": "x"},
            "providers": [
                {"capabilities": {"supports_reasoning": True,
                                  "supported_reasoning_efforts": ["low"]}},
                {"capabilities": {"supports_reasoning": True,
                                  "supported_reasoning_efforts": ["high"]}},
            ],
        }
        assert "route_reasoning_efforts" not in catalog.parse_public_catalog_meta(
            {"models": [row]}
        ).get("x", {})

    def test_non_reasoning_routes_do_not_constrain(self, catalog):
        row = {
            "model": {"slug": "x"},
            "providers": [
                {"capabilities": {"supports_reasoning": False}},
                {"capabilities": {"supports_reasoning": True,
                                  "supported_reasoning_efforts": ["LOW", "high", "bogus"]}},
            ],
        }
        meta = catalog.parse_public_catalog_meta({"models": [row]})
        assert meta["x"]["route_reasoning_efforts"] == ["low", "high"]
