"""Matplotlib figures: method comparison, deletion/insertion curves, sanity-check pairs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from explainvision.explainers import LABELS  # noqa: E402
from explainvision.metrics.agreement import top_mask  # noqa: E402
from explainvision.metrics.deletion import Curve  # noqa: E402
from explainvision.metrics.pointing import is_hit, peak  # noqa: E402
from explainvision.metrics.randomization import RandomizationResult  # noqa: E402
from explainvision.pipeline import ImageReport  # noqa: E402
from explainvision.utils.overlay import outline, overlay, show_grid  # noqa: E402


def highlight(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "turbo",
    outline_top: float | None = None,
) -> np.ndarray:
    """The overlay, with the edge of the map's top ``outline_top`` fraction drawn in white.

    ``None`` draws the plain overlay. The outline marks where the map is
    highest; it is not a segmentation of the object.
    """
    picture = overlay(image, heatmap, alpha, colormap)
    if outline_top is None:
        return picture
    return outline(picture, top_mask(heatmap, outline_top))


def comparison_figure(
    report: ImageReport,
    *,
    alpha: float = 0.5,
    colormap: str = "turbo",
    title: str | None = None,
    outline_top: float | None = None,
) -> Figure:
    """Two rows per figure: the raw map on its native grid, then the overlay.

    The first column is the model input, the tensor the network scored.
    """
    methods = list(report.explanations)
    columns = 1 + max(1, len(methods))
    fig, axes = plt.subplots(2, columns, figsize=(2.4 * columns, 5.2), squeeze=False)
    size = report.model_input.shape[:2]
    axes[0][0].imshow(report.model_input)
    axes[0][0].set_title("model input", fontsize=9)
    best = report.predictions[0]
    axes[1][0].text(
        0.02,
        0.5,
        "\n".join(f"{p.label[:18]}  {p.probability:.2f}" for p in report.predictions[:5]),
        fontsize=8,
        va="center",
        family="monospace",
    )
    axes[1][0].set_title(f"top-{len(report.predictions)}", fontsize=9)
    for col, name in enumerate(methods, start=1):
        explanation = report.explanations[name]
        h, w = explanation.grid
        axes[0][col].imshow(show_grid(explanation.raw, size, colormap))
        axes[0][col].set_title(f"{LABELS.get(name, name)}\nraw {h}x{w}", fontsize=9)
        axes[1][col].imshow(
            highlight(report.model_input, explanation.heatmap, alpha, colormap, outline_top)
        )
        axes[1][col].set_title(f"{explanation.seconds:.2f} s", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    explained = f"explaining: {report.class_label} (class {report.class_index})"
    if best.index != report.class_index:
        explained += f"; top-1 is {best.label}"
    fig.suptitle(title or explained, fontsize=10)
    fig.tight_layout()
    return fig


def class_figure(
    reports: list[ImageReport],
    method: str,
    *,
    alpha: float = 0.5,
    colormap: str = "turbo",
    outline_top: float | None = None,
) -> Figure:
    """The same method for several classes of one image, one overlay per class."""
    columns = 1 + len(reports)
    fig, axes = plt.subplots(1, columns, figsize=(2.4 * columns, 2.8), squeeze=False)
    row = axes[0]
    row[0].imshow(reports[0].model_input)
    row[0].set_title("model input", fontsize=9)
    probabilities = {p.index: p.probability for p in reports[0].predictions}
    for ax, report in zip(row[1:], reports, strict=True):
        explanation = report.explanations.get(method)
        if explanation is None:
            ax.text(0.5, 0.5, report.errors.get(method, "no map"), ha="center", fontsize=7)
        else:
            ax.imshow(
                highlight(report.model_input, explanation.heatmap, alpha, colormap, outline_top)
            )
        p = probabilities.get(report.class_index)
        ax.set_title(
            f"{report.class_label[:20]}\n" + ("" if p is None else f"p={p:.2f}"), fontsize=8
        )
    for ax in row:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{LABELS.get(method, method)} for each of the top classes", fontsize=9)
    fig.tight_layout()
    return fig


def curves_figure(curves: Mapping[str, tuple[Curve, Curve]], *, title: str | None = None) -> Figure:
    """Deletion and insertion curves of several methods on one image.

    ``curves`` maps a method name to its ``(deletion, insertion)`` pair. The
    legend carries each area, so the figure and the JSON can be checked
    against each other.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    for name, (deletion, insertion) in curves.items():
        label = LABELS.get(name, name)
        left.plot(deletion.fractions, deletion.probabilities, label=f"{label} ({deletion.auc:.3f})")
        right.plot(
            insertion.fractions, insertion.probabilities, label=f"{label} ({insertion.auc:.3f})"
        )
    left.set_title("deletion (lower area is better)", fontsize=9)
    right.set_title("insertion (higher area is better)", fontsize=9)
    for ax in (left, right):
        ax.set_xlabel("fraction of pixels changed")
        ax.set_ylabel("probability of the explained class")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def randomization_figure(
    result: RandomizationResult,
    model_input: np.ndarray,
    *,
    colormap: str = "turbo",
    alpha: float = 0.5,
    title: str | None = None,
) -> Figure:
    """The trained map next to the map after each cascade step, with its Spearman value.

    PLAN.md asks for the images beside the number, because a similarity score
    can hide a randomized map that still looks like an edge picture.
    """
    columns = 1 + len(result.stages)
    fig, axes = plt.subplots(1, columns, figsize=(2.2 * columns, 2.6), squeeze=False)
    row = axes[0]
    row[0].imshow(overlay(model_input, result.trained, alpha, colormap))
    row[0].set_title("trained", fontsize=8)
    for ax, stage in zip(row[1:], result.stages, strict=True):
        ax.imshow(overlay(model_input, stage.heatmap, alpha, colormap))
        rho = "flat map" if stage.constant else f"rho {stage.spearman:.2f}"
        ax.set_title(f"+ {stage.stage}\n{rho}", fontsize=8)
    for ax in row:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        title or f"{LABELS.get(result.method, result.method)}: cascading randomization", fontsize=9
    )
    fig.tight_layout()
    return fig


def pointing_figure(
    model_input: np.ndarray,
    region: np.ndarray,
    heatmaps: Mapping[str, np.ndarray],
    *,
    tolerance: int = 0,
    colormap: str = "turbo",
    alpha: float = 0.5,
    title: str | None = None,
) -> Figure:
    """Each method's map with the region outlined and its peak marked hit or miss."""
    columns = max(1, len(heatmaps))
    fig, axes = plt.subplots(1, columns, figsize=(2.4 * columns, 2.8), squeeze=False)
    for ax, (name, heatmap) in zip(axes[0], heatmaps.items(), strict=False):
        ax.imshow(overlay(model_input, heatmap, alpha, colormap))
        ax.contour(np.asarray(region, dtype=float), levels=[0.5], colors="white", linewidths=1.2)
        row, col = peak(heatmap)
        hit = is_hit(heatmap, region, tolerance)
        ax.plot(col, row, marker="o" if hit else "x", color="lime" if hit else "red", ms=8, mew=2)
        ax.set_title(f"{LABELS.get(name, name)}\n{'hit' if hit else 'miss'}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title or "pointing game: region outlined, peak marked", fontsize=9)
    fig.tight_layout()
    return fig


def agreement_figure(agreement: Mapping[str, object], *, title: str | None = None) -> Figure:
    """Two matrices from ``method_agreement``: mean Spearman and mean top-pixel IoU."""
    rows = list(agreement.get("pairs", []))  # type: ignore[call-overload]
    names: list[str] = []
    for row in rows:
        for name in row["methods"]:
            if name not in names:
                names.append(name)
    size = len(names)
    fig, axes = plt.subplots(1, 2, figsize=(2.0 + 1.1 * size * 2, 1.6 + 0.9 * size), squeeze=False)
    for ax, key, label, low in zip(
        axes[0],
        ("spearman_mean", "top_iou_mean"),
        ("Spearman", f"top {agreement.get('top_fraction', 0.1):.0%} IoU"),
        (-1.0, 0.0),
        strict=True,
    ):
        matrix = np.full((size, size), np.nan)
        np.fill_diagonal(matrix, 1.0)
        for row in rows:
            i, j = (names.index(n) for n in row["methods"])
            value = row.get(key)
            if value is not None:
                matrix[i, j] = matrix[j, i] = value
        ax.imshow(matrix, vmin=low, vmax=1.0, cmap="viridis")
        for i in range(size):
            for j in range(size):
                text = "n/a" if np.isnan(matrix[i, j]) else f"{matrix[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white")
        labels = [LABELS.get(n, n) for n in names]
        ax.set_xticks(range(size), labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(size), labels, fontsize=7)
        ax.set_title(label, fontsize=8)
    fig.suptitle(title or "agreement between methods (predicted class)", fontsize=9)
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 120) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
