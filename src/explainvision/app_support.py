"""Everything the Streamlit page decides, kept out of the page so it can be tested.

``app/streamlit_app.py`` only lays out widgets. Which configs are offered,
whether a checkpoint is there, what the footer says and which gallery rows
exist are answered here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from explainvision.config import Config, ConfigError, load_config
from explainvision.models.base import CheckpointMissingError, LoadedModel
from explainvision.pipeline import ImageReport
from explainvision.utils.env import git_revision
from explainvision.utils.manifest import Manifest, ManifestError, default_path, read_manifest

#: Config file names shown first in the model list, in this order.
PREFERRED = ("cifar10_cnn", "resnet50", "efficientnet")

NO_CHECKPOINT = (
    "Predictions and heatmaps need a checkpoint. This model has no weight file yet, so the "
    "page shows no classes and no maps. Point the sidebar at a .pt file, or pin one in the "
    "config (see eval/inspect_checkpoint.py)."
)
NO_MANIFEST = (
    "The gallery appears after the manifest script has been run: "
    "python eval/build_failure_manifest.py --checkpoint <weights>. "
    "No example failures are shown until then."
)


def discover_configs(configs_dir: str | Path = "configs") -> dict[str, Path]:
    """Model display name to config path, for every config that loads."""
    paths = sorted(Path(configs_dir).glob("*.yaml"))
    rank = {stem: i for i, stem in enumerate(PREFERRED)}
    paths.sort(key=lambda p: (rank.get(p.stem, len(rank)), p.name))
    found: dict[str, Path] = {}
    for path in paths:
        try:
            cfg = load_config(path)
        except ConfigError:
            continue
        found.setdefault(cfg.model.name, path)
    return found


def needs_checkpoint_file(cfg: Config) -> bool:
    """Whether the model loads from a local weight file the user must supply."""
    return cfg.model.family == "cifar10_cnn"


@dataclass(frozen=True)
class ModelState:
    """Either a loaded model or the reason there is none."""

    loaded: LoadedModel | None
    message: str | None = None

    @property
    def ready(self) -> bool:
        return self.loaded is not None


def load_model_state(cfg: Config, checkpoint: str | Path | None = None) -> ModelState:
    """Load the model, turning a missing checkpoint into a message, not a crash."""
    from explainvision.models import load_model

    if needs_checkpoint_file(cfg) and not (checkpoint or cfg.model.checkpoint):
        return ModelState(None, NO_CHECKPOINT)
    try:
        return ModelState(load_model(cfg.model, checkpoint=checkpoint or None))
    except CheckpointMissingError as exc:
        return ModelState(None, f"{NO_CHECKPOINT}\n\n{exc}")


def footer_text(
    loaded: LoadedModel | None,
    cfg: Config,
    config_path: str | Path,
    layer: str,
    revision: str | None = None,
) -> str:
    """Checkpoint, config, preprocessing, layer and git revision, one line each."""
    checkpoint = loaded.checkpoint_id if loaded else "none loaded"
    preprocess = loaded.preprocessor.name if loaded else "n/a (no model)"
    rev = revision if revision is not None else git_revision(".")
    return "  \n".join(
        [
            f"checkpoint: {checkpoint}",
            f"config: {Path(config_path).as_posix()}",
            f"preprocessing: {preprocess}",
            f"target layer: {layer}",
            f"git revision: {rev[:12] if rev else 'unknown'}",
        ]
    )


def grid_caption(raw: np.ndarray) -> str:
    h, w = raw.shape
    return f"raw map, native {h}x{w} grid"


@dataclass(frozen=True)
class GalleryState:
    manifest: Manifest | None
    message: str | None = None


def gallery_state(model_name: str, manifest_path: str | Path | None = None) -> GalleryState:
    """The manifest for this model, or the sentence the empty tab shows."""
    path = Path(manifest_path) if manifest_path else default_path(model_name)
    try:
        manifest = read_manifest(path)
    except ManifestError as exc:
        return GalleryState(None, f"The manifest at {path} could not be read: {exc}")
    if manifest is None:
        return GalleryState(None, NO_MANIFEST)
    if not manifest.rows:
        return GalleryState(
            manifest,
            f"The manifest lists no misclassified images ({manifest.scanned} scanned).",
        )
    return GalleryState(manifest)


def report_json(report: ImageReport, *, image_name: str, model_name: str, checkpoint: str) -> str:
    """The JSON a visitor downloads from the page: what was explained and how."""
    summary = {
        "image": image_name,
        "model": model_name,
        "checkpoint": checkpoint,
        **report.to_dict(),
    }
    return json.dumps(summary, indent=2) + "\n"


def figure_png(
    report: ImageReport, *, colormap: str, alpha: float, outline_top: float | None = None
) -> bytes:
    """The side-by-side comparison figure as PNG bytes, for the download button."""
    import io

    import matplotlib.pyplot as plt

    from explainvision.figures import comparison_figure

    fig = comparison_figure(report, alpha=alpha, colormap=colormap, outline_top=outline_top)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=120)
    plt.close(fig)
    return buffer.getvalue()


def agreement_rows(report: ImageReport, fraction: float = 0.1) -> list[dict[str, str]]:
    """Pairwise agreement of the maps on the page, as rows for a small table."""
    from explainvision.explainers import LABELS
    from explainvision.metrics.agreement import pairwise_agreement

    heatmaps = {name: e.heatmap for name, e in report.explanations.items()}
    rows = []
    for pair in pairwise_agreement(heatmaps, fraction):
        rho = pair.to_dict()["spearman"]
        rows.append(
            {
                "methods": f"{LABELS.get(pair.first, pair.first)} / "
                f"{LABELS.get(pair.second, pair.second)}",
                "Spearman": "n/a (flat map)" if rho is None else f"{rho:.2f}",
                f"top {fraction:.0%} IoU": f"{pair.top_iou:.2f}",
            }
        )
    return rows


def notes_text(notes: dict[str, object]) -> str:
    """A method's notes as one readable line, such as ``baseline: zeros · steps: 50``."""
    parts = []
    for key, value in notes.items():
        if isinstance(value, float):
            shown = f"{value:.3g}"
        elif isinstance(value, (list, tuple)):
            shown = "x".join(str(v) for v in value)
        else:
            shown = str(value)
        parts.append(f"{key.replace('_', ' ')}: {shown}")
    return " · ".join(parts)


def chosen_class(labels: list[str], picked: int, typed: str) -> tuple[int, str | None]:
    """The class to explain and an error message, from the top-k pick and a typed name.

    An empty box keeps the top-k pick. A name or index that does not settle on
    one class keeps the pick too, and says why, so the page never explains a
    class the user did not mean.
    """
    from explainvision.predict import resolve_class

    if not typed.strip():
        return picked, None
    try:
        return resolve_class(labels, typed), None
    except ValueError as exc:
        return picked, str(exc)
