"""The evaluation run behind ``eval/run_explanations.py``.

For a fixed image list and every configured method this computes:

- deletion and insertion curves for the predicted class (the headline), and
  for the true class as a separate record on misclassified labeled images,
- the cascading randomization check on the first ``randomization_images``,
- runtime per image, batch size one, after a warmup that is not measured,
- the pointing game on images that have a ground-truth region, and recorded
  as not run when no image has one,
- how much each pair of methods agrees on the same image, as description,
- top-1 agreement on the image list, as context only.

Nothing here decides whether a run is reportable; the script does that from
what this module returns and the state of the git tree.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from explainvision.config import Config
from explainvision.datasets import EvalImage
from explainvision.explainers import Explainer
from explainvision.metrics.agreement import PairAgreement, pairwise_agreement
from explainvision.metrics.concentration import Concentration, concentration
from explainvision.metrics.deletion import Curve, deletion_curve, fraction_grid, insertion_curve
from explainvision.metrics.pointing import PointingResult, is_hit, pointing_game
from explainvision.metrics.randomization import RandomizationResult, randomization_test
from explainvision.metrics.robustness import SensitivityResult, max_sensitivity
from explainvision.metrics.runtime import RuntimeResult
from explainvision.metrics.stats import bootstrap_ci, paired_wins
from explainvision.models.base import LoadedModel
from explainvision.pipeline import explain_image
from explainvision.regions import Box, model_region

#: The share of pixels compared by the top-pixel IoU between two methods.
AGREEMENT_FRACTION = 0.1

_QUIET = logging.getLogger("explainvision.eval.quiet")
_QUIET.addHandler(logging.NullHandler())


@dataclass
class MethodRecord:
    """Everything one method produced on one image."""

    deletion: Curve | None = None
    insertion: Curve | None = None
    seconds: float | None = None
    error: str | None = None
    #: Curves for the true class, kept apart and never averaged with the above.
    true_deletion: Curve | None = None
    true_insertion: Curve | None = None
    #: Whether the map's peak fell in the image's region; ``None`` without a region.
    pointing_hit: bool | None = None
    #: How concentrated the predicted-class map is (descriptive only).
    concentration: Concentration | None = None


@dataclass
class ImageRecord:
    image_id: str
    label: int | None
    predicted: int
    probability: float
    methods: dict[str, MethodRecord] = field(default_factory=dict)
    has_region: bool = False
    #: Every pair of methods that produced a map for the predicted class.
    agreement: list[PairAgreement] = field(default_factory=list)

    @property
    def misclassified(self) -> bool:
        return self.label is not None and self.label != self.predicted


@dataclass
class EvaluationResult:
    images: list[ImageRecord]
    randomization: dict[str, list[RandomizationResult]]
    runtime: dict[str, RuntimeResult]
    stages: list[str]
    #: Max-sensitivity per method; empty when ``eval.sensitivity_images`` is 0.
    sensitivity: dict[str, list[SensitivityResult]] = field(default_factory=dict)


def image_curves(
    loaded: LoadedModel, batch: torch.Tensor, heatmap: np.ndarray, class_index: int, cfg: Config
) -> tuple[Curve, Curve]:
    """Deletion and insertion curves of one map, with the config's steps and blur."""
    ev = cfg.eval
    deletion = deletion_curve(loaded.model, batch, heatmap, class_index, steps=ev.steps)
    insertion = insertion_curve(
        loaded.model,
        batch,
        heatmap,
        class_index,
        steps=ev.steps,
        blur_kernel=ev.insertion_blur_kernel,
        blur_sigma=ev.insertion_blur_sigma,
    )
    return deletion, insertion


def score_image(
    loaded: LoadedModel,
    explainers: Mapping[str, Explainer],
    item: EvalImage,
    cfg: Config,
    region: np.ndarray | None = None,
) -> ImageRecord:
    """Explain the predicted class with every method and draw its two curves.

    ``region`` is the object of the image's class, aligned with the model
    input. The pointing game reads the map of that class: the true class when
    the image is labeled, the predicted class otherwise.
    """
    report = explain_image(loaded, item.image, explainers=explainers, k=1)
    top = report.predictions[0]
    record = ImageRecord(item.image_id, item.label, top.index, top.probability)
    for name in explainers:
        method = MethodRecord()
        if name in report.errors:
            method.error = report.errors[name]
        else:
            explanation = report.explanations[name]
            method.seconds = explanation.seconds
            method.concentration = concentration(explanation.heatmap)
            method.deletion, method.insertion = image_curves(
                loaded, report.batch, explanation.heatmap, report.class_index, cfg
            )
            if region is not None and not record.misclassified:
                method.pointing_hit = is_hit(
                    explanation.heatmap, region, cfg.eval.pointing_tolerance
                )
        record.methods[name] = method
    heatmaps = {name: e.heatmap for name, e in report.explanations.items()}
    record.agreement = pairwise_agreement(heatmaps, AGREEMENT_FRACTION)
    if record.misclassified and item.label is not None:
        truth = explain_image(
            loaded, item.image, explainers=explainers, class_index=item.label, k=1
        )
        for name, explanation in truth.explanations.items():
            method = record.methods[name]
            method.true_deletion, method.true_insertion = image_curves(
                loaded, truth.batch, explanation.heatmap, item.label, cfg
            )
            if region is not None:
                method.pointing_hit = is_hit(
                    explanation.heatmap, region, cfg.eval.pointing_tolerance
                )
    return record


def warm_up(
    loaded: LoadedModel,
    explainers: Mapping[str, Explainer],
    images: Sequence[EvalImage],
    count: int,
) -> None:
    """Run every method on the first images and discard the result and the time."""
    for item in images[:count]:
        explain_image(loaded, item.image, explainers=explainers, k=1)


def run_evaluation(
    loaded: LoadedModel,
    explainers: Mapping[str, Explainer],
    images: Sequence[EvalImage],
    cfg: Config,
    *,
    device: str = "cpu",
    log: logging.Logger | None = None,
    regions: Mapping[str, Sequence[Box]] | None = None,
) -> EvaluationResult:
    log = log or _QUIET
    if not images:
        raise ValueError("the image list is empty")
    torch.manual_seed(cfg.eval.seed)
    loaded.model.eval()

    log.info("warmup: %d image(s), not measured", min(cfg.eval.warmup, len(images)))
    warm_up(loaded, explainers, images, cfg.eval.warmup)

    records = []
    for position, item in enumerate(images, start=1):
        boxes = (regions or {}).get(item.image_id, [])
        region = model_region(item.image, boxes, loaded.preprocessor)
        record = score_image(loaded, explainers, item, cfg, region)
        record.has_region = region is not None
        records.append(record)
        failed = [n for n, m in record.methods.items() if m.error]
        log.info(
            "[%d/%d] %s predicted=%s p=%.3f label=%s%s",
            position,
            len(images),
            item.image_id,
            loaded.labels[record.predicted],
            record.probability,
            "-" if item.label is None else loaded.labels[item.label],
            f" failed={','.join(failed)}" if failed else "",
        )

    stages = list(loaded.config.randomization_stages)
    randomization: dict[str, list[RandomizationResult]] = {name: [] for name in explainers}
    subset = images[: cfg.eval.randomization_images]
    log.info("randomization: %d image(s), stages %s", len(subset), " > ".join(stages))
    for item, record in zip(subset, records, strict=False):
        batch = loaded.preprocessor(item.image)
        for name, explainer in explainers.items():
            if record.methods[name].error:
                continue
            try:
                randomization[name].append(
                    randomization_test(
                        loaded.model,
                        batch,
                        explainer,
                        record.predicted,
                        stages,
                        layer=loaded.config.target_layer,
                        seed=cfg.eval.seed,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - logged, the method is marked incomplete
                log.warning("randomization failed for %s on %s: %s", name, item.image_id, exc)

    sensitivity = _sensitivity(loaded, explainers, images, records, cfg, log)

    runtime = {
        name: RuntimeResult(
            method=name,
            device=device,
            warmup=cfg.eval.warmup,
            images=len(records),
            seconds=[s for r in records if (s := r.methods[name].seconds) is not None],
        )
        for name in explainers
    }
    return EvaluationResult(records, randomization, runtime, stages, sensitivity)


def _sensitivity(
    loaded: LoadedModel,
    explainers: Mapping[str, Explainer],
    images: Sequence[EvalImage],
    records: Sequence[ImageRecord],
    cfg: Config,
    log: logging.Logger,
) -> dict[str, list[SensitivityResult]]:
    """Max-sensitivity on the first ``eval.sensitivity_images`` images, if any."""
    count = cfg.eval.sensitivity_images
    if count == 0:
        return {}
    results: dict[str, list[SensitivityResult]] = {name: [] for name in explainers}
    subset = images[:count]
    log.info(
        "max-sensitivity: %d image(s), radius %.3g, %d noisy copies",
        len(subset),
        cfg.eval.sensitivity_radius,
        cfg.eval.sensitivity_samples,
    )
    for item, record in zip(subset, records, strict=False):
        batch = loaded.preprocessor(item.image)
        for name, explainer in explainers.items():
            if record.methods[name].error:
                continue
            try:
                results[name].append(
                    max_sensitivity(
                        loaded.model,
                        explainer,
                        batch,
                        record.predicted,
                        layer=loaded.config.target_layer,
                        radius=cfg.eval.sensitivity_radius,
                        samples=cfg.eval.sensitivity_samples,
                        seed=cfg.eval.seed,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - logged, the method keeps its other results
                log.warning("max-sensitivity failed for %s on %s: %s", name, item.image_id, exc)
    return results


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _curve_summary(
    records: Sequence[ImageRecord],
    name: str,
    deletion_attr: str,
    insertion_attr: str,
    seed: int = 0,
) -> dict[str, Any]:
    rows = []
    for record in records:
        method = record.methods[name]
        deletion = getattr(method, deletion_attr)
        insertion = getattr(method, insertion_attr)
        if deletion is None or insertion is None:
            continue
        rows.append(
            {
                "image_id": record.image_id,
                "deletion_auc": deletion.auc,
                "insertion_auc": insertion.auc,
                "deletion_curve": deletion.probabilities,
                "insertion_curve": insertion.probabilities,
            }
        )
    deletion = [r["deletion_auc"] for r in rows]
    insertion = [r["insertion_auc"] for r in rows]
    return {
        "images": len(rows),
        "deletion_auc_mean": _mean(deletion),
        "insertion_auc_mean": _mean(insertion),
        "deletion_auc_ci95": _interval(deletion, seed),
        "insertion_auc_ci95": _interval(insertion, seed),
        "per_image": rows,
    }


def _interval(values: Sequence[float], seed: int) -> list[float] | None:
    interval = bootstrap_ci(values, seed=seed)
    return None if interval is None else list(interval)


def _randomization_summary(
    results: Sequence[RandomizationResult], stages: Sequence[str]
) -> dict[str, Any]:
    per_stage = []
    for position, stage in enumerate(stages):
        values = [r.stages[position].spearman for r in results]
        finite = [v for v in values if not math.isnan(v)]
        per_stage.append(
            {
                "stage": stage,
                "spearman_mean": _mean(finite),
                "images": len(finite),
                "flat_maps": len(values) - len(finite),
            }
        )
    return {
        "images": len(results),
        "per_stage": per_stage,
        "per_image": [
            {"class_index": r.class_index, "spearman": r.correlations()} for r in results
        ],
    }


def _sensitivity_summary(
    results: Sequence[SensitivityResult] | None, cfg: Config
) -> dict[str, Any] | None:
    """Mean of the per-image worst change, with its interval; ``None`` when the metric is off."""
    if results is None:
        return None
    worst = [r.max_change for r in results]
    return {
        "images": len(results),
        "radius": cfg.eval.sensitivity_radius,
        "samples": cfg.eval.sensitivity_samples,
        "mean_max_change": _mean(worst),
        "mean_max_change_ci95": _interval(worst, cfg.eval.seed),
        "direction": "lower is steadier, not more faithful",
        "per_image": [r.max_change for r in results],
    }


def _agreement_summary(records: Sequence[ImageRecord]) -> dict[str, Any]:
    pairs: dict[tuple[str, str], list[PairAgreement]] = {}
    for record in records:
        for pair in record.agreement:
            pairs.setdefault((pair.first, pair.second), []).append(pair)
    rows = []
    for (first, second), values in pairs.items():
        rhos = [p.spearman for p in values if not math.isnan(p.spearman)]
        rows.append(
            {
                "methods": [first, second],
                "images": len(values),
                "spearman_mean": _mean(rhos),
                "top_iou_mean": _mean([p.top_iou for p in values]),
            }
        )
    return {
        "top_fraction": AGREEMENT_FRACTION,
        "class": "predicted",
        "note": "agreement between methods describes the maps; it is not a correctness score",
        "pairs": rows,
    }


def _concentration_summary(records: Sequence[ImageRecord], name: str) -> dict[str, Any]:
    values = [c for r in records if (c := r.methods[name].concentration) is not None]
    return {
        "images": len(values),
        "gini_mean": _mean([c.gini for c in values]),
        "entropy_mean": _mean([c.entropy for c in values]),
        "top10_mass_mean": _mean([c.top_mass for c in values]),
    }


def _paired_summary(records: Sequence[ImageRecord], names: Sequence[str]) -> list[dict[str, Any]]:
    """For each pair of methods, on the images both scored, which one did better."""
    rows = []
    for first, second in itertools.combinations(names, 2):
        both = [
            (r.methods[first], r.methods[second])
            for r in records
            if r.methods[first].deletion is not None and r.methods[second].deletion is not None
        ]
        deletion_a = [a.deletion.auc for a, _ in both if a.deletion]
        deletion_b = [b.deletion.auc for _, b in both if b.deletion]
        insertion_a = [a.insertion.auc for a, _ in both if a.insertion]
        insertion_b = [b.insertion.auc for _, b in both if b.insertion]
        rows.append(
            {
                "methods": [first, second],
                "deletion": paired_wins(deletion_a, deletion_b, lower_is_better=True),
                "insertion": paired_wins(insertion_a, insertion_b, lower_is_better=False),
            }
        )
    return rows


def _pointing(records: Sequence[ImageRecord], name: str, cfg: Config) -> PointingResult:
    hits = sum(1 for r in records if r.methods[name].pointing_hit is True)
    misses = sum(1 for r in records if r.methods[name].pointing_hit is False)
    return PointingResult(hits, misses, len(records) - hits - misses, cfg.eval.pointing_tolerance)


def _pointing_header(records: Sequence[ImageRecord], cfg: Config) -> dict[str, Any]:
    with_region = sum(1 for r in records if r.has_region)
    if not with_region:
        return pointing_game([]).to_dict() | {
            "note": "no image in this run has a ground-truth region"
        }
    return {
        "status": "ran",
        "regions_file": cfg.eval.regions,
        "images_with_region": with_region,
        "tolerance_pixels": cfg.eval.pointing_tolerance,
        "class": "true class when labeled, predicted class otherwise",
        "note": "scores are per method, under methods.<name>.pointing_game",
    }


def summarize(result: EvaluationResult, cfg: Config) -> dict[str, Any]:
    """The metric part of ``metrics.json``: plain values, per image and mean."""
    records = result.images
    methods: dict[str, Any] = {}
    incomplete = []
    for name in result.runtime:
        errors = {r.image_id: r.methods[name].error for r in records if r.methods[name].error}
        randomized = len(result.randomization.get(name, []))
        expected = min(cfg.eval.randomization_images, len(records))
        complete = not errors and result.runtime[name].complete and randomized == expected
        if not complete:
            incomplete.append(name)
        methods[name] = {
            "complete": complete,
            "errors": errors,
            "predicted_class": _curve_summary(
                records, name, "deletion", "insertion", cfg.eval.seed
            ),
            "true_class_on_misclassified": _curve_summary(
                records, name, "true_deletion", "true_insertion", cfg.eval.seed
            ),
            "randomization": _randomization_summary(
                result.randomization.get(name, []), result.stages
            ),
            "runtime": result.runtime[name].to_dict(),
            "pointing_game": _pointing(records, name, cfg).to_dict(),
            "concentration": _concentration_summary(records, name),
            "max_sensitivity": _sensitivity_summary(result.sensitivity.get(name), cfg),
        }

    labeled = [r for r in records if r.label is not None]
    correct = sum(1 for r in labeled if r.label == r.predicted)
    return {
        "image_ids": [r.image_id for r in records],
        "predictions": [
            {
                "image_id": r.image_id,
                "label": r.label,
                "predicted": r.predicted,
                "probability": r.probability,
            }
            for r in records
        ],
        "explained_class": "predicted",
        "intervals": "percentile bootstrap of the mean over images, 95%, 2000 resamples, "
        f"seed {cfg.eval.seed}",
        "deletion": {
            "fill": cfg.eval.deletion_fill,
            "fractions": fraction_grid(cfg.eval.steps),
            "direction": "lower is better",
        },
        "insertion": {
            "start": "gaussian blur",
            "blur_kernel": cfg.eval.insertion_blur_kernel,
            "blur_sigma": cfg.eval.insertion_blur_sigma,
            "direction": "higher is better",
        },
        "randomization_stages": result.stages,
        "methods": methods,
        "incomplete_methods": incomplete,
        "method_agreement": _agreement_summary(records),
        "paired_comparison": _paired_summary(records, list(result.runtime)),
        "pointing_game": _pointing_header(records, cfg),
        "agreement_on_image_list": {
            "labeled_images": len(labeled),
            "top1_correct": correct,
            "top1": correct / len(labeled) if labeled else None,
            "note": "context for this image list only, not a test-set accuracy",
        },
    }
