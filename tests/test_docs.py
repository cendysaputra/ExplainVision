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
