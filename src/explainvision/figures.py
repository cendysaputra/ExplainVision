"""Matplotlib figures: the side-by-side comparison of methods on one image."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from explainvision.explainers import LABELS  # noqa: E402
from explainvision.pipeline import ImageReport  # noqa: E402
from explainvision.utils.overlay import overlay, show_grid  # noqa: E402


def comparison_figure(
    report: ImageReport, *, alpha: float = 0.5, colormap: str = "turbo", title: str | None = None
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
        axes[1][col].imshow(overlay(report.model_input, explanation.heatmap, alpha, colormap))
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


def save_figure(fig: Figure, path: str | Path, dpi: int = 120) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path
