"""The failure-gallery manifest: misclassified test images, capped per class.

PLAN.md, *Model-failure gallery*: walk the test set in dataset order, keep an
image whose top-1 class differs from its label, and stop taking a true class
once it has ``cap`` rows. The manifest is written before any heatmap is drawn,
so membership cannot depend on how a heatmap looks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from explainvision.datasets import EvalImage
from explainvision.models.base import LoadedModel

DEFAULT_CAP = 4
MANIFEST_DIR = Path("eval") / "manifests"
VERSION = 1


class ManifestError(ValueError):
    """A manifest file that this version cannot read."""


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    true_label: int
    true_name: str
    predicted: int
    predicted_name: str
    probability: float


@dataclass
class Manifest:
    model: str
    checkpoint_id: str
    cap_per_class: int
    scanned: int
    image_source: str
    git_revision: str | None = None
    rows: list[ManifestRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["version"] = VERSION
        return data


def slug(model_name: str) -> str:
    """A file-name form of a display name: ``ResNet-50 (ImageNet)`` is ``resnet-50-imagenet``."""
    return re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-") or "model"


def default_path(model_name: str) -> Path:
    return MANIFEST_DIR / f"{slug(model_name)}_failures.json"


def _predict(loaded: LoadedModel, items: list[EvalImage]) -> list[tuple[int, float]]:
    batch = torch.cat([loaded.preprocessor(item.image) for item in items]).to(loaded.device)
    with torch.no_grad():
        probs = torch.softmax(loaded.model(batch), dim=1)
    best = probs.max(dim=1)
    return list(zip(best.indices.tolist(), best.values.tolist(), strict=True))


def build_manifest(
    loaded: LoadedModel,
    images: Iterable[EvalImage],
    *,
    cap: int = DEFAULT_CAP,
    image_source: str = "cifar10_test",
    batch_size: int = 256,
    git_revision: str | None = None,
) -> Manifest:
    """Scan ``images`` in order and keep at most ``cap`` failures per true class."""
    if cap < 1:
        raise ValueError("the per-class cap must be at least 1")
    loaded.model.eval()
    manifest = Manifest(
        model=loaded.config.name,
        checkpoint_id=loaded.checkpoint_id,
        cap_per_class=cap,
        scanned=0,
        image_source=image_source,
        git_revision=git_revision,
    )
    taken = [0] * loaded.num_classes
    pending: list[EvalImage] = []

    def flush() -> bool:
        """Score the pending images; True once every class is full."""
        for item, (predicted, probability) in zip(pending, _predict(loaded, pending), strict=True):
            manifest.scanned += 1
            label = item.label
            if label is None:
                raise ValueError(f"{item.image_id} has no label; the manifest needs labeled images")
            if predicted != label and taken[label] < cap:
                taken[label] += 1
                manifest.rows.append(
                    ManifestRow(
                        image_id=item.image_id,
                        true_label=label,
                        true_name=loaded.labels[label],
                        predicted=predicted,
                        predicted_name=loaded.labels[predicted],
                        probability=float(probability),
                    )
                )
            if all(count >= cap for count in taken):
                return True
        pending.clear()
        return False

    for item in images:
        pending.append(item)
        if len(pending) >= batch_size and flush():
            return manifest
    if pending:
        flush()
    return manifest


def write_manifest(manifest: Manifest, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def read_manifest(path: str | Path) -> Manifest | None:
    """The manifest at ``path``, or ``None`` when the script has not been run."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != VERSION:
            raise ManifestError(f"{path} has manifest version {data.get('version')!r}")
        rows = [ManifestRow(**row) for row in data["rows"]]
        return Manifest(
            model=data["model"],
            checkpoint_id=data["checkpoint_id"],
            cap_per_class=int(data["cap_per_class"]),
            scanned=int(data["scanned"]),
            image_source=data["image_source"],
            git_revision=data.get("git_revision"),
            rows=rows,
        )
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ManifestError(f"{path} is not a failure manifest: {exc}") from exc
