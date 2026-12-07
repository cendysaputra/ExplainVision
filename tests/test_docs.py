"""The methods guide and the README stay in step with the code."""

from pathlib import Path

import pytest

from explainvision.config import ALL_METHODS
from explainvision.explainers import LABELS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_every_method_has_a_row_in_the_methods_guide(method):
    guide = (ROOT / "docs" / "methods.md").read_text(encoding="utf-8")
    assert f"| `{method}` | {LABELS[method]}" in guide


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_is_named_in_the_readme(path):
    assert path.stem in (ROOT / "README.md").read_text(encoding="utf-8")


def _architecture_modules():
    import re

    guide = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"`(explainvision(?:\.\w+)+)`", guide)))


@pytest.mark.parametrize("module", _architecture_modules())
def test_every_module_in_the_architecture_guide_exists(module):
    import importlib.util

    assert importlib.util.find_spec(module) is not None


def test_every_package_module_is_in_the_architecture_guide():
    guide = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    package = ROOT / "src" / "explainvision"
    skipped = {"__init__", "__main__"}
    missing = []
    for path in sorted(package.glob("*.py")):
        if path.stem not in skipped and f"explainvision.{path.stem}`" not in guide:
            missing.append(path.stem)
    assert missing == []


@pytest.mark.parametrize(
    "label",
    [
        "How much do the methods agree?",
        "Compare the top classes with one method",
        "Download figure (PNG)",
        "Download summary (JSON)",
        "Target layer (CAM methods)",
        "Overlay opacity",
        "Outline the top of each map",
        "Share of pixels to outline",
        "Or type any class by name or index",
    ],
)
def test_the_app_guide_uses_the_labels_on_the_page(label):
    page = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "app.md").read_text(encoding="utf-8")
    assert label in page
    assert label in guide
