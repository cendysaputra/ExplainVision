"""One evaluation run from config to ``eval/runs/<run-id>/``.

This is the code behind ``eval/run_explanations.py``. The script parses
arguments; everything that decides what lands in the run directory lives here
so it can be tested.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from explainvision import __version__
from explainvision.config import Config, load_config
from explainvision.datasets import DEFAULT_ROOT, EvalImage, eval_images
from explainvision.evaluation import EvaluationResult, run_evaluation, summarize
from explainvision.explainers import Explainer, build_explainers
from explainvision.figures import (
    agreement_figure,
    curves_figure,
    pointing_figure,
    randomization_figure,
    save_figure,
)
from explainvision.models.base import LoadedModel
from explainvision.pipeline import explain_image
from explainvision.regions import Box, load_regions, model_region
from explainvision.rundir import (
    RUNS_DIR,
    attach_log,
    close_log,
    create_run_dir,
    make_run_id,
    reportability,
    write_config,
    write_environment,
    write_metrics,
)
from explainvision.utils.device import resolve_device
from explainvision.utils.env import device_description, git_is_clean, git_revision


@dataclass(frozen=True)
class Overrides:
    """Command-line changes to the config; each one ends up in ``config.yaml``."""

    methods: tuple[str, ...] | None = None
    num_images: int | None = None
    checkpoint: str | None = None
    #: Evaluate the images in this folder instead of the configured source.
    image_dir: str | None = None
    #: A regions file for the pointing game, instead of ``eval.regions``.
    regions: str | None = None
    #: The seed for sampling, randomization and bootstrap, instead of ``eval.seed``.
    seed: int | None = None
    #: Images scored for max-sensitivity, instead of ``eval.sensitivity_images``.
    sensitivity_images: int | None = None


def resolve_config(cfg: Config, overrides: Overrides) -> Config:
    explain, evaluation, model = cfg.explain, cfg.eval, cfg.model
    if overrides.methods:
        explain = replace(explain, methods=tuple(overrides.methods))
    if overrides.num_images is not None:
        if overrides.num_images < 1:
            raise ValueError("--num-images must be at least 1")
        evaluation = replace(evaluation, num_images=overrides.num_images)
    if overrides.image_dir:
        evaluation = replace(evaluation, images="folder", image_dir=overrides.image_dir)
    if overrides.regions:
        evaluation = replace(evaluation, regions=overrides.regions)
    if overrides.seed is not None:
        evaluation = replace(evaluation, seed=overrides.seed)
    if overrides.sensitivity_images is not None:
        if overrides.sensitivity_images < 0:
            raise ValueError("--sensitivity-images cannot be negative")
        evaluation = replace(evaluation, sensitivity_images=overrides.sensitivity_images)
    if overrides.checkpoint:
        model = replace(model, checkpoint=overrides.checkpoint)
    return replace(cfg, model=model, explain=explain, eval=evaluation)


def _pointing_example(
    run_dir: Path,
    result: EvaluationResult,
    loaded: LoadedModel,
    images: Sequence[EvalImage],
    cfg: Config,
    explainers: Mapping[str, Explainer],
    regions: Mapping[str, Sequence[Box]],
) -> Path | None:
    """The pointing-game figure for the first image that has a region."""
    for item, record in zip(images, result.images, strict=False):
        if not record.has_region:
            continue
        region = model_region(item.image, regions[item.image_id], loaded.preprocessor)
        assert region is not None
        class_index = item.label if item.label is not None else record.predicted
        report = explain_image(loaded, item.image, explainers=explainers, class_index=class_index)
        heatmaps = {name: e.heatmap for name, e in report.explanations.items()}
        fig = pointing_figure(
            report.model_input,
            region,
            heatmaps,
            tolerance=cfg.eval.pointing_tolerance,
            colormap=cfg.explain.colormap,
            alpha=cfg.explain.alpha,
            title=f"{item.image_id}: {loaded.labels[class_index]}",
        )
        return save_figure(fig, run_dir / "figures" / "pointing_first_region.png")
    return None


def _save_figures(
    run_dir: Path,
    result: EvaluationResult,
    loaded: LoadedModel,
    images: Sequence[EvalImage],
    cfg: Config,
    explainers: Mapping[str, Explainer] | None = None,
    regions: Mapping[str, Sequence[Box]] | None = None,
    summary: dict[str, Any] | None = None,
) -> list[str]:
    saved = []
    first = result.images[0]
    pairs = {
        name: (m.deletion, m.insertion)
        for name, m in first.methods.items()
        if m.deletion is not None and m.insertion is not None
    }
    if pairs:
        fig = curves_figure(pairs, title=f"{first.image_id}: {loaded.labels[first.predicted]}")
        saved.append(save_figure(fig, run_dir / "figures" / "curves_first_image.png"))
    model_input = loaded.preprocessor.to_display(loaded.preprocessor(images[0].image))
    for name, results in result.randomization.items():
        if results:
            fig = randomization_figure(
                results[0], model_input, colormap=cfg.explain.colormap, alpha=cfg.explain.alpha
            )
            saved.append(save_figure(fig, run_dir / "figures" / f"randomization_{name}.png"))
    agreement = (summary or {}).get("method_agreement") or {}
    if agreement.get("pairs"):
        fig = agreement_figure(agreement)
        saved.append(save_figure(fig, run_dir / "figures" / "method_agreement.png"))
    if regions and explainers:
        example = _pointing_example(run_dir, result, loaded, images, cfg, explainers, regions)
        if example is not None:
            saved.append(example)
    return [p.relative_to(run_dir).as_posix() for p in saved]


def execute(
    config_path: str | Path,
    *,
    overrides: Overrides | None = None,
    run_id: str | None = None,
    runs_dir: str | Path = RUNS_DIR,
    data_root: str | Path = DEFAULT_ROOT,
    repo_root: str | Path = ".",
    loaded: LoadedModel | None = None,
    images: list[EvalImage] | None = None,
    device: str = "cpu",
) -> Path:
    """Run the evaluation and return the run directory.

    ``loaded`` and ``images`` replace the model and the image source named in
    the config; the tests use them, a real run does not.
    """
    cfg = resolve_config(load_config(config_path), overrides or Overrides())
    revision = git_revision(repo_root)
    clean_at_start = git_is_clean(repo_root)
    run_dir = create_run_dir(run_id or make_run_id(cfg.model.name, revision), runs_dir)
    log = attach_log(run_dir)
    started = datetime.now(timezone.utc)
    finished = False
    metrics: dict[str, Any] = {}
    try:
        write_config(run_dir, cfg)
        write_environment(run_dir, repo_root)
        log.info("run %s, config %s, git %s", run_dir.name, config_path, revision or "unknown")
        if not clean_at_start:
            log.warning("the git tree has uncommitted changes; this run will not be reportable")
        # Images first: a missing dataset should stop the run before weights download.
        if images is None:
            images = eval_images(cfg.eval, data_root)
        images = images[: cfg.eval.num_images]
        log.info("%d image(s) from %s", len(images), cfg.eval.images)
        regions = load_regions(cfg.eval.regions) if cfg.eval.regions else None
        if regions is not None:
            covered = sum(1 for item in images if regions.get(item.image_id))
            log.info("regions from %s cover %d of the images", cfg.eval.regions, covered)
        if loaded is None:
            from explainvision.models import load_model

            loaded = load_model(cfg.model, checkpoint=cfg.model.checkpoint)
        loaded.to(resolve_device(device))
        device_name = device_description(loaded.device)
        log.info("model %s [%s] on %s", cfg.model.name, loaded.checkpoint_id, device_name)
        explainers = build_explainers(cfg.explain)
        start = time.perf_counter()
        result = run_evaluation(
            loaded, explainers, images, cfg, device=device_name, log=log, regions=regions
        )
        metrics = summarize(result, cfg)
        metrics["figures"] = _save_figures(
            run_dir, result, loaded, images, cfg, explainers, regions, metrics
        )
        metrics["wall_seconds"] = time.perf_counter() - start
        finished = True
    except Exception:
        log.exception("the run stopped")
        raise
    finally:
        reportable, reasons = reportability(
            finished=finished,
            clean_at_start=clean_at_start,
            clean_at_end=git_is_clean(repo_root),
            incomplete_methods=list(metrics.get("incomplete_methods", [])),
            random_weights=loaded is not None and "random init" in loaded.checkpoint_id,
        )
        header = {
            "run_id": run_dir.name,
            "reportable": reportable,
            "not_reportable_because": reasons,
            "finished": finished,
            "started_utc": started.isoformat(),
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "explainvision": __version__,
            "git_revision": revision,
            "config_path": str(config_path),
            "model": {
                "name": cfg.model.name,
                "family": cfg.model.family,
                "checkpoint_id": loaded.checkpoint_id if loaded is not None else None,
                "checkpoint_sha256": cfg.model.checkpoint_sha256,
                "source_repo": cfg.model.source_repo,
                "source_commit": cfg.model.source_commit,
                "target_layer": cfg.model.target_layer,
                "score": cfg.model.score,
            },
            "seed": cfg.eval.seed,
            "explain_seed": cfg.explain.seed,
            "image_source": cfg.eval.images,
            "device": device_description(loaded.device) if loaded is not None else None,
        }
        write_metrics(run_dir, header | metrics)
        log.info("reportable: %s%s", reportable, "" if reportable else f" ({'; '.join(reasons)})")
        close_log(log)
    return run_dir
