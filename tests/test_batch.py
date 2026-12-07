import json

import numpy as np
import pytest
from PIL import Image

from explainvision.batch import explain_folder
from explainvision.config import ExplainConfig
from explainvision.datasets import DatasetMissingError
from helpers import tiny_loaded

FAST = ExplainConfig.from_dict({"methods": ["gradcam", "saliency"]})


def _folder(tmp_path, names):
    folder = tmp_path / "images"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name in names:
        Image.fromarray(rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)).save(folder / name)
    return folder


def test_each_image_gets_a_figure_and_a_summary(tmp_path):
    folder = _folder(tmp_path, ["b.png", "a.jpg"])
    result = explain_folder(tiny_loaded(), folder, tmp_path / "out", cfg=FAST, k=2)
    assert list(result.explained) == ["a.jpg", "b.png"]
    assert result.failed == {}
    for stem in ("a", "b"):
        assert (tmp_path / "out" / f"{stem}.png").is_file()
        summary = json.loads((tmp_path / "out" / f"{stem}.json").read_text())
        assert set(summary["methods"]) == {"gradcam", "saliency"}
    index = json.loads((tmp_path / "out" / "index.json").read_text())
    assert [row["image"] for row in index["explained"]] == ["a.jpg", "b.png"]


def test_limit_takes_the_first_files_by_name(tmp_path):
    folder = _folder(tmp_path, ["c.png", "a.png", "b.png"])
    result = explain_folder(tiny_loaded(), folder, tmp_path / "out", cfg=FAST, limit=2)
    assert list(result.explained) == ["a.png", "b.png"]


def test_a_failing_image_is_listed_and_the_rest_go_on(tmp_path, monkeypatch):
    import explainvision.batch as batch

    folder = _folder(tmp_path, ["a.png", "b.png"])
    real = batch.explain_image
    calls = []

    def flaky(loaded, image, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(loaded, image, **kwargs)

    monkeypatch.setattr(batch, "explain_image", flaky)
    result = explain_folder(tiny_loaded(), folder, tmp_path / "out", cfg=FAST)
    assert result.failed == {"a.png": "boom"}
    assert list(result.explained) == ["b.png"]


def test_an_empty_folder_says_so(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetMissingError, match="no PNG"):
        explain_folder(tiny_loaded(), tmp_path / "empty", tmp_path / "out", cfg=FAST)
    assert not (tmp_path / "out").exists()


def test_an_outline_changes_the_saved_figures(tmp_path):
    folder = _folder(tmp_path, ["a.png"])
    explain_folder(tiny_loaded(), folder, tmp_path / "plain", cfg=FAST)
    explain_folder(tiny_loaded(), folder, tmp_path / "outlined", cfg=FAST, outline_top=0.2)
    plain = np.asarray(Image.open(tmp_path / "plain" / "a.png"))
    outlined = np.asarray(Image.open(tmp_path / "outlined" / "a.png"))
    assert plain.shape == outlined.shape
    assert not np.array_equal(plain, outlined)


def test_the_html_index_shows_each_figure_and_escapes_names(tmp_path):
    from pathlib import Path

    from explainvision.batch import BatchResult, html_index

    folder = _folder(tmp_path, ["a.png"])
    explain_folder(tiny_loaded(), folder, tmp_path / "out", cfg=FAST)
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert '<img src="a.png"' in page and '<a href="a.json">' in page
    assert "1 explained, 0 failed" in page

    result = BatchResult(Path("out"), {"<b>.png": "cat & dog"}, {"x.png": "bad <file>"})
    page = html_index(result)
    assert "<b>.png" not in page and "&lt;b&gt;.png" in page
    assert "cat &amp; dog" in page
    assert "bad &lt;file&gt;" in page and "<h2>Failed</h2>" in page
