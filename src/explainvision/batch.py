"""Explain every image in a folder with one model and one set of methods.

Each image gets its own comparison figure and JSON summary, and
``index.json`` lists them all, with the images that failed and why. One bad
file does not stop the others. This is for looking at many pictures, not for
metrics: :mod:`explainvision.runner` is the path that writes a reportable run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any

from explainvision.config import ExplainConfig
from explainvision.datasets import iter_folder
from explainvision.models.base import LoadedModel
from explainvision.pipeline import explain_image


@dataclass
class BatchResult:
    """What a folder run wrote."""

    out_dir: Path
    #: Image file name -> top class label, for the images that were explained.
    explained: dict[str, str] = field(default_factory=dict)
    #: Image file name -> the error message, for the images that were not.
    failed: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "explained": [
                {
                    "image": name,
                    "top_class": label,
                    "figure": f"{Path(name).stem}.png",
                    "summary": f"{Path(name).stem}.json",
                }
                for name, label in self.explained.items()
            ],
            "failed": dict(self.failed),
        }


def explain_folder(
    loaded: LoadedModel,
    image_dir: str | Path,
    out_dir: str | Path,
    *,
    cfg: ExplainConfig,
    k: int = 5,
    limit: int | None = None,
    layer: str | None = None,
    outline_top: float | None = None,
) -> BatchResult:
    """Explain the top class of each image in ``image_dir``, in file-name order.

    ``outline_top`` outlines that fraction of each map on its overlay.
    """
    from explainvision.figures import comparison_figure, save_figure

    items = iter_folder(image_dir, limit)
    # Read the first image before making the output folder, so a missing or
    # empty input folder leaves nothing behind.
    first = next(items)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = BatchResult(out)
    for item in chain([first], items):
        stem = Path(item.image_id).stem
        try:
            report = explain_image(loaded, item.image, cfg=cfg, layer=layer, k=k)
        except (RuntimeError, ValueError) as exc:
            result.failed[item.image_id] = str(exc)
            continue
        fig = comparison_figure(
            report,
            alpha=cfg.alpha,
            colormap=cfg.colormap,
            title=item.image_id,
            outline_top=outline_top,
        )
        save_figure(fig, out / f"{stem}.png")
        summary = {"image": item.image_id, **report.to_dict()}
        (out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        result.explained[item.image_id] = report.class_label
    (out / "index.json").write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return result
