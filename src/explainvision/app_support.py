"""Everything the Streamlit page decides, kept out of the page so it can be tested.

``app/streamlit_app.py`` only lays out widgets. Which configs are offered,
whether a checkpoint is there, what the footer says and which gallery rows
exist are answered here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from explainvision.config import Config, ConfigError, load_config
from explainvision.models.base import CheckpointMissingError, LoadedModel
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
