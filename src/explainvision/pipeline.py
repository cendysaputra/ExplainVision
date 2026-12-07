"""The whole pipeline in docs/pipeline.svg, for one image.

input image -> preprocess -> CNN -> top-k; target layer -> method -> heatmap
-> overlay. The CLI, the Streamlit app and the evaluation scripts all call
:func:`explain_image`, so they cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from explainvision.config import ExplainConfig
from explainvision.explainers import Explainer, Explanation, build_explainers
from explainvision.models.base import LoadedModel
from explainvision.predict import Prediction, top_k


@dataclass
class ImageReport:
    """Everything the page or a run needs about one explained image."""

    predictions: list[Prediction]
    #: The tensor the network scored, rendered back to an image.
    model_input: np.ndarray
    batch: torch.Tensor
    class_index: int
    class_label: str
    layer: str
    explanations: dict[str, Explanation] = field(default_factory=dict)
    #: Methods that raised, with the message, so one failure does not hide the rest.
    errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready summary: predictions, the explained class and each method.

        The maps themselves are left out; :func:`save_maps` writes them.
        """
        return {
            "class_index": self.class_index,
            "class_label": self.class_label,
            "layer": self.layer,
            "predictions": [asdict(p) for p in self.predictions],
            "methods": {
                name: {
                    "kind": e.kind,
                    "grid": list(e.grid),
                    "target_layer": e.target_layer,
                    "seconds": round(e.seconds, 4),
                    "notes": {k: _plain(v) for k, v in e.notes.items()},
                }
                for name, e in self.explanations.items()
            },
            "errors": dict(self.errors),
        }


def explain_classes(
    loaded: LoadedModel,
    image: Image.Image,
    explainer: Explainer,
    *,
    top: int = 3,
    layer: str | None = None,
) -> list[ImageReport]:
    """One report per class among the ``top`` predictions, all with the same method.

    A class-discriminative method should move between classes; a map that
    stays put says the method, not the class, decides where it looks.
    """
    first = explain_image(loaded, image, explainers={}, k=top)
    return [
        explain_image(
            loaded,
            image,
            explainers={explainer.name: explainer},
            class_index=p.index,
            layer=layer,
            k=top,
        )
        for p in first.predictions
    ]


def save_maps(report: ImageReport, directory: Path) -> list[Path]:
    """Write each method's heatmap and raw map as ``.npy`` files in ``directory``.

    ``<method>_heatmap.npy`` is the model-input-sized map in ``[0, 1]``;
    ``<method>_raw.npy`` is the map at its native grid, before upsampling.
    """
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, explanation in report.explanations.items():
        for suffix, values in (("heatmap", explanation.heatmap), ("raw", explanation.raw)):
            path = directory / f"{name}_{suffix}.npy"
            np.save(path, np.asarray(values))
            written.append(path)
    return written


def _plain(value: Any) -> Any:
    """Numpy scalars and arrays as plain Python values, anything else as text."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def explain_image(
    loaded: LoadedModel,
    image: Image.Image,
    *,
    explainers: Mapping[str, Explainer] | None = None,
    cfg: ExplainConfig | None = None,
    class_index: int | None = None,
    layer: str | None = None,
    k: int = 5,
) -> ImageReport:
    """Score ``image`` and explain one class with every requested method.

    ``class_index`` defaults to the top prediction and ``layer`` to the
    model config's target layer.
    """
    if explainers is None:
        explainers = build_explainers(cfg or ExplainConfig())
    batch = loaded.preprocessor(image)
    predictions = top_k(loaded, batch, k=min(k, loaded.num_classes))
    if class_index is None:
        class_index = predictions[0].index
    if not 0 <= class_index < loaded.num_classes:
        raise ValueError(f"class index {class_index} is outside 0..{loaded.num_classes - 1}")
    layer = layer or loaded.config.target_layer
    report = ImageReport(
        predictions=predictions,
        model_input=loaded.preprocessor.to_display(batch),
        batch=batch,
        class_index=class_index,
        class_label=loaded.labels[class_index],
        layer=layer,
    )
    for name, explainer in explainers.items():
        try:
            report.explanations[name] = explainer.explain(loaded.model, batch, class_index, layer)
        except Exception as exc:  # noqa: BLE001 - shown to the user per method
            report.errors[name] = f"{type(exc).__name__}: {exc}"
    return report
