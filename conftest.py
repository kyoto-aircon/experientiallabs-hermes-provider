"""Pytest bootstrap for the standalone plugin repo.

This repo's root has an ``__init__.py`` (Hermes loads the plugin as a package),
so pytest builds a ``Package`` collector for the root and imports that
``__init__.py`` before running any test. That import needs Hermes' libraries on
``sys.path``, so we add the hermes-agent checkout here — at conftest import
time, which happens before the root package is imported.

Run it with any Python matching Hermes' version that has pytest installed
(Hermes' own venv ships without pytest; on Windows that is e.g. ``py -3.14 -m
pytest`` after ``py -3.14 -m pip install pytest``). The Hermes checkout is
found via ``HERMES_AGENT_ROOT``, then ``<hermes home>/hermes-agent``, then the
plugin manager's ``installs/<key>/environments/<id>/workspace``; Hermes' venv
site-packages are appended so its deps (``ruamel.yaml``, ``httpx``) import.

The fixtures then load the plugin the same way Hermes' provider discovery does:
as a package with submodule search locations so the relative ``.account_usage``
import resolves.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
_PLUGIN_MODULE = "explabs_provider_plugin_under_test"

# Ensure the flat-import fallback in __init__.py resolves during collection.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _hermes_homes():
    hermes_home = os.environ.get("HERMES_HOME")
    if hermes_home:
        yield Path(hermes_home)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "hermes"
    home = Path.home()
    yield home / ".hermes"
    yield home / ".local" / "share" / "hermes"
    yield home / "AppData" / "Local" / "hermes"


def _recorded_pm_venvs(hermes_home: Path):
    """Dependency venvs Hermes' plugin manager recorded under
    ``<hermes home>/installs/<key>/facts.json`` (``packages.venv.environment``).
    Never raises: a malformed record is skipped."""
    for facts in hermes_home.glob("installs/*/facts.json"):
        try:
            data = json.loads(facts.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        try:
            venv = data.get("packages", {}).get("venv", {}).get("environment")
        except AttributeError:
            continue  # valid JSON but not the expected object shape
        if isinstance(venv, str):
            yield Path(venv)


def _candidate_hermes_roots():
    env = os.environ.get("HERMES_AGENT_ROOT")
    if env:
        yield Path(env)
    for hermes_home in _hermes_homes():
        yield hermes_home / "hermes-agent"
    # Plugin-manager layout: the checkout is the ``workspace`` sibling of the
    # recorded venv (installs/<key>/environments/<id>/{workspace,venv}).
    for hermes_home in _hermes_homes():
        for venv in _recorded_pm_venvs(hermes_home):
            yield venv.parent / "workspace"


def _site_packages_of(venv: Path):
    if not venv.is_dir():
        return
    yield from venv.glob("Lib/site-packages")
    yield from venv.glob("lib/python*/site-packages")


def _venv_site_packages(hermes_root: Path):
    # In-tree venvs (pre-PM layouts)...
    for venv in (hermes_root / "venv", hermes_root / ".venv"):
        yield from _site_packages_of(venv)
    # ...the sibling venv when the checkout IS a plugin-manager workspace
    # (installs/<key>/environments/<id>/{workspace,venv})...
    yield from _site_packages_of(hermes_root.parent / "venv")
    # ...and the dependency venv Hermes' plugin manager (pm) commits outside the
    # checkout. PM records it in <hermes home>/installs/<key>/facts.json under
    # ``packages.venv.environment`` (see pm/environments.py: _recorded_venv).
    for venv in _recorded_pm_venvs(hermes_root.parent):
        yield from _site_packages_of(venv)


def _ensure_hermes_importable() -> bool:
    """Put Hermes (and any deps it needs) on ``sys.path``.

    Hermes' own pure-Python dependencies (e.g. ``ruamel.yaml`` via
    ``hermes_yaml``) may live in the Hermes venv rather than the interpreter
    running pytest. We append that venv's site-packages as a fallback so the
    checkout's modules import; appended, so the running interpreter's packages
    and stdlib always win, and version-tagged compiled wheels simply don't load.
    """
    hermes_root: Path | None = None
    try:
        import providers  # noqa: F401
    except ImportError:
        for candidate in _candidate_hermes_roots():
            if (candidate / "providers" / "__init__.py").is_file():
                hermes_root = candidate
                sys.path.insert(0, str(candidate))
                break
        else:
            return False

    if hermes_root is not None and importlib.util.find_spec("ruamel") is None:
        for site in _venv_site_packages(hermes_root):
            sys.path.append(str(site))
    return True


# Done at import time (not in a fixture) so the root package import succeeds.
_HERMES_AVAILABLE = _ensure_hermes_importable()


def _load_plugin():
    if _PLUGIN_MODULE in sys.modules:
        return sys.modules[_PLUGIN_MODULE]
    spec = importlib.util.spec_from_file_location(
        _PLUGIN_MODULE,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_PLUGIN_MODULE] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def plugin():
    if not _HERMES_AVAILABLE:
        pytest.skip(
            "hermes-agent not found; set HERMES_AGENT_ROOT to its checkout "
            "(e.g. C:\\Users\\<you>\\AppData\\Local\\hermes\\hermes-agent, or the "
            "plugin manager's ...\\hermes\\installs\\<key>\\environments\\<id>\\workspace)"
        )
    return _load_plugin()


@pytest.fixture(scope="session")
def profile(plugin):
    import providers

    resolved = providers.get_provider_profile("experientiallabs")
    assert resolved is not None, "experientiallabs profile must be registered"
    return resolved


@pytest.fixture(scope="session")
def account_usage(plugin):
    import importlib

    return importlib.import_module(f"{_PLUGIN_MODULE}.account_usage")
