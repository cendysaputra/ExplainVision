"""Markdown tables from a run's ``metrics.json``.

PLAN.md, Phase 5: the README results are filled from ``metrics.json`` only,
each number linked to its run directory. This module renders that table so
nobody retypes a value. It refuses a run that is not reportable unless the
caller asks for a draft, and a draft says so in its first line.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from explainvision.explainers import LABELS

DEL_CI = "deletion_auc_ci95"
INS_CI = "insertion_auc_ci95"


class NotReportableError(ValueError):
    """The run's own metrics say it may not be quoted."""


def load_metrics(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; is this a run directory?")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _with_interval(mean: float | None, interval: list[float] | None) -> str:
    if mean is None or not interval:
        return _fmt(mean)
    return f"{mean:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _last_stage(randomization: dict[str, Any]) -> tuple[str | None, float | None]:
    stages = randomization.get("per_stage") or []
    if not stages:
        return None, None
    last = stages[-1]
    return last["stage"], last["spearman_mean"]


def results_table(metrics: dict[str, Any], run_link: str, *, allow_draft: bool = False) -> str:
    """One row per method; every value comes from ``metrics``."""
    if not metrics.get("reportable") and not allow_draft:
        reasons = "; ".join(metrics.get("not_reportable_because") or ["no reason recorded"])
        raise NotReportableError(f"run {metrics.get('run_id')} is not reportable: {reasons}")
    lines = []
    if not metrics.get("reportable"):
        lines += ["**DRAFT: this run is not reportable and must not be quoted.**", ""]
    model = metrics.get("model", {})
    lines.append(
        f"Model: {model.get('name')} [{model.get('checkpoint_id')}], target layer "
        f"`{model.get('target_layer')}`, {len(metrics.get('image_ids', []))} images, "
        f"run [{metrics.get('run_id')}]({run_link})."
    )
    lines.append("")
    pointing = metrics.get("pointing_game", {}).get("status") == "ran"
    header = (
        "| Method | Deletion AUC (lower is better) | Insertion AUC (higher is better) "
        "| Spearman after full randomization | Median seconds per image |"
    )
    lines.append(header + (" Pointing game |" if pointing else ""))
    lines.append("| --- | --- | --- | --- | --- |" + (" --- |" if pointing else ""))
    stage_name = None
    for name, data in metrics.get("methods", {}).items():
        curves = data["predicted_class"]
        stage_name, rho = _last_stage(data.get("randomization", {}))
        runtime = data.get("runtime", {})
        row = (
            f"| {LABELS.get(name, name)} "
            f"| {_with_interval(curves.get('deletion_auc_mean'), curves.get(DEL_CI))} "
            f"| {_with_interval(curves.get('insertion_auc_mean'), curves.get(INS_CI))} "
            f"| {_fmt(rho, 2)} "
            f"| {_fmt(runtime.get('median_seconds'), 2)} |"
        )
        if pointing:
            game = data.get("pointing_game", {})
            row += f" {_fmt(game.get('score'), 2)} ({game.get('hits', 0)}/"
            row += f"{game.get('hits', 0) + game.get('misses', 0)}) |"
        lines.append(row)
    first: dict[str, Any] = next(iter(metrics.get("methods", {}).values()), {})
    device = first.get("runtime", {}).get("device", "n/a")
    lines.append("")
    lines.append(
        "AUCs are means over the images for the predicted class, with a 95% bootstrap interval "
        "where the run recorded one. The Spearman column is the "
        f"rank correlation between the trained map and the map after the last cascade stage"
        f"{f' (`{stage_name}`)' if stage_name else ''}; a value near zero means the map changed "
        f"with the weights. Runtime is on {device}."
    )
    if pointing:
        header = metrics["pointing_game"]
        lines.append(
            f"The pointing game used {header.get('images_with_region')} images with regions from "
            f"`{header.get('regions_file')}` and a tolerance of "
            f"{header.get('tolerance_pixels', 0)} pixels; the score is hits over hits plus misses."
        )
    return "\n".join(lines) + "\n"


def agreement_table(metrics: dict[str, Any]) -> str:
    """Method agreement from ``metrics.json`` as a Markdown table, or ``""`` without pairs."""
    agreement = metrics.get("method_agreement") or {}
    pairs = agreement.get("pairs") or []
    if not pairs:
        return ""
    fraction = agreement.get("top_fraction", 0.1)
    lines = [
        f"| Methods | Mean Spearman | Mean IoU of the top {fraction:.0%} | Images |",
        "| --- | --- | --- | --- |",
    ]
    for row in pairs:
        first, second = (LABELS.get(n, n) for n in row["methods"])
        lines.append(
            f"| {first} / {second} | {_fmt(row.get('spearman_mean'), 2)} "
            f"| {_fmt(row.get('top_iou_mean'), 2)} | {row.get('images')} |"
        )
    lines += ["", "Agreement between methods describes the maps; it is not a correctness score."]
    return "\n".join(lines) + "\n"


def sensitivity_table(metrics: dict[str, Any]) -> str:
    """Max-sensitivity per method as a Markdown table, or ``""`` when the run did not score it."""
    rows = [
        (name, block)
        for name, data in metrics.get("methods", {}).items()
        if (block := data.get("max_sensitivity"))
    ]
    if not rows:
        return ""
    first = rows[0][1]
    lines = [
        "| Method | Mean worst relative change (lower is steadier) | Images |",
        "| --- | --- | --- |",
    ]
    for name, block in rows:
        lines.append(
            f"| {LABELS.get(name, name)} "
            f"| {_with_interval(block.get('mean_max_change'), block.get('mean_max_change_ci95'))} "
            f"| {block.get('images')} |"
        )
    lines += [
        "",
        f"Each image was copied {first.get('samples')} times with uniform noise of half-width "
        f"{first.get('radius')} times the input's standard deviation. A steady map is not a "
        "faithful one: a map that ignores the input does not move at all.",
    ]
    return "\n".join(lines) + "\n"


def comparison_table(runs: dict[str, dict[str, Any]], *, allow_draft: bool = False) -> str:
    """Deletion and insertion AUC per method across several runs, one column pair per run.

    ``runs`` maps a link (the run directory) to its metrics. Runs that are
    not reportable are refused unless ``allow_draft`` is set, as for one run.
    """
    if not runs:
        raise ValueError("no runs to compare")
    drafts = [m.get("run_id") for m in runs.values() if not m.get("reportable")]
    if drafts and not allow_draft:
        raise NotReportableError(f"not reportable: {', '.join(str(d) for d in drafts)}")
    methods: list[str] = []
    for metrics in runs.values():
        for name in metrics.get("methods", {}):
            if name not in methods:
                methods.append(name)
    lines = ["**DRAFT: includes runs that are not reportable.**", ""] if drafts else []
    header = "| Method |"
    rule = "| --- |"
    for link, metrics in runs.items():
        model = metrics.get("model", {}).get("name", "?")
        header += f" [{metrics.get('run_id')}]({link}) {model}: deletion / insertion |"
        rule += " --- |"
    lines += [header, rule]
    for name in methods:
        row = f"| {LABELS.get(name, name)} |"
        for metrics in runs.values():
            curves = metrics.get("methods", {}).get(name, {}).get("predicted_class", {})
            row += (
                f" {_fmt(curves.get('deletion_auc_mean'))} / "
                f"{_fmt(curves.get('insertion_auc_mean'))} |"
            )
        lines.append(row)
    lines += ["", "Deletion: lower is better. Insertion: higher is better. Predicted class."]
    return "\n".join(lines) + "\n"
