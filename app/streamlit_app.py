"""ExplainVision demo: why did the classifier say that?

    streamlit run app/streamlit_app.py

The page imports preprocessing, prediction and every explainer from
``src/explainvision/``; it keeps no copy of them. What it shows follows
PLAN.md, *Streamlit app*.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from explainvision.app_support import (  # noqa: E402
    ModelState,
    agreement_rows,
    chosen_class,
    discover_configs,
    figure_png,
    footer_text,
    gallery_state,
    grid_caption,
    load_model_state,
    needs_checkpoint_file,
    notes_text,
    report_json,
)
from explainvision.config import ALL_METHODS, CORE_METHODS, Config, load_config  # noqa: E402
from explainvision.explainers import (  # noqa: E402
    LABELS,
    Explainer,
    build_explainer,
    is_extra_cam,
    is_optional,
)
from explainvision.figures import highlight  # noqa: E402
from explainvision.models.base import LoadedModel  # noqa: E402
from explainvision.models.layers import spatial_layer_names  # noqa: E402
from explainvision.pipeline import ImageReport, explain_image  # noqa: E402
from explainvision.predict import Prediction  # noqa: E402
from explainvision.utils.image import ImageLoadError, load_image  # noqa: E402
from explainvision.utils.overlay import show_grid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
COLORMAPS = ("turbo", "jet", "inferno", "viridis", "magma")


@st.cache_resource(show_spinner="Loading the model...")
def _model_state(config_path: str, checkpoint: str) -> ModelState:
    return load_model_state(load_config(config_path), checkpoint or None)


@st.cache_data(show_spinner=False)
def _layers(config_path: str, checkpoint: str) -> list[str]:
    loaded = _model_state(config_path, checkpoint).loaded
    if loaded is None:
        return []
    import torch

    h, w = loaded.preprocessor.input_size
    probe = torch.zeros(1, 3, h, w, device=loaded.device)
    return spatial_layer_names(loaded.model, probe)


def _top_k_chart(predictions: Sequence[Prediction]) -> Figure:
    labels = [p.label for p in predictions][::-1]
    values = [p.probability for p in predictions][::-1]
    fig, ax = plt.subplots(figsize=(4.2, 0.45 * len(labels) + 0.6))
    ax.barh(labels, values, color="#4c72b0")
    ax.set_xlim(0, 1)
    ax.set_xlabel("softmax probability within this model's classes")
    for y, v in enumerate(values):
        ax.text(min(v + 0.01, 0.9), y, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    return fig


def _method_rows(
    report: ImageReport, colormap: str, alpha: float, outline_top: float | None = None
) -> None:
    size = report.model_input.shape[:2]
    for name, explanation in report.explanations.items():
        st.markdown(f"**{LABELS.get(name, name)}** · {explanation.seconds:.2f} s")
        left, right = st.columns(2)
        left.image(
            show_grid(explanation.raw, size, colormap),
            caption=grid_caption(explanation.raw),
            width="stretch",
        )
        right.image(
            highlight(report.model_input, explanation.heatmap, alpha, colormap, outline_top),
            caption="overlay on the model input",
            width="stretch",
        )
        if explanation.target_layer is None:
            st.caption("This method attributes the input pixels; the target layer does not apply.")
        if explanation.notes.get("class_specific") is False:
            st.caption("This map uses no class score, so it is the same for every class.")
        if explanation.notes:
            st.caption(notes_text(explanation.notes))
    for name, message in report.errors.items():
        st.error(f"{LABELS.get(name, name)} failed: {message}")


def show_report(
    report: ImageReport,
    image: Image.Image,
    preprocessing: str,
    colormap: str,
    alpha: float,
    outline_top: float | None = None,
) -> None:
    """Upload, model input and top-k side by side, then one row per method."""
    cols = st.columns(3)
    cols[0].image(image, caption="uploaded image", width="stretch")
    h, w = report.model_input.shape[:2]
    cols[1].image(
        report.model_input, caption=f"model input, {h}x{w} ({preprocessing})", width="stretch"
    )
    cols[2].pyplot(_top_k_chart(report.predictions))
    st.subheader(f"Explaining: {report.class_label}")
    _method_rows(report, colormap, alpha, outline_top)
    if len(report.explanations) > 1:
        with st.expander("How much do the methods agree?"):
            st.table(agreement_rows(report))
            st.caption(
                "Spearman compares the whole pixel ranking; IoU compares the top 10% of each "
                "map. Agreement describes the maps; two methods can agree and both be wrong."
            )


def show_downloads(
    report: ImageReport,
    *,
    image_name: str,
    model_name: str,
    checkpoint: str,
    colormap: str,
    alpha: float,
    outline_top: float | None = None,
) -> None:
    """Buttons for the comparison figure and the JSON summary of this explanation."""
    stem = Path(image_name).stem or "explanation"
    cols = st.columns(2)
    cols[0].download_button(
        "Download figure (PNG)",
        figure_png(report, colormap=colormap, alpha=alpha, outline_top=outline_top),
        file_name=f"{stem}_explanation.png",
        mime="image/png",
    )
    cols[1].download_button(
        "Download summary (JSON)",
        report_json(report, image_name=image_name, model_name=model_name, checkpoint=checkpoint),
        file_name=f"{stem}_explanation.json",
        mime="application/json",
    )


def show_class_comparison(
    loaded: LoadedModel,
    image: Image.Image,
    explainer: Explainer,
    layer: str,
    colormap: str,
    alpha: float,
    outline_top: float | None = None,
) -> None:
    """One method across the top three classes, to see whether the map follows the class."""
    from explainvision.figures import class_figure
    from explainvision.pipeline import explain_classes

    top = min(3, loaded.num_classes)
    reports = explain_classes(loaded, image, explainer, top=top, layer=layer)
    st.pyplot(
        class_figure(
            reports, explainer.name, alpha=alpha, colormap=colormap, outline_top=outline_top
        )
    )
    st.caption(
        "A class-discriminative method should move between classes. Eigen-CAM uses no class "
        "score, so its map stays the same."
    )


def main() -> None:
    st.set_page_config(page_title="ExplainVision", layout="wide")
    st.title("ExplainVision")
    st.caption("See which pixels a classifier's prediction depends on.")

    configs = discover_configs(CONFIGS)
    if not configs:
        st.error(f"No model configs found in {CONFIGS}.")
        return

    with st.sidebar:
        model_name = st.selectbox("Model", list(configs)) or next(iter(configs))
        config_path = configs[model_name]
        cfg = load_config(config_path)
        checkpoint = ""
        if needs_checkpoint_file(cfg):
            checkpoint = st.text_input(
                "Checkpoint (.pt)", value=cfg.model.checkpoint or "", help="local weight file"
            )
        state = _model_state(str(config_path), checkpoint)

        optional = [m for m in ALL_METHODS if is_optional(m)]
        methods = st.multiselect(
            "Methods",
            ALL_METHODS,
            default=[m for m in cfg.explain.methods if m in CORE_METHODS] or list(CORE_METHODS),
            format_func=lambda m: LABELS.get(m, m),
        )
        extra = [m for m in ALL_METHODS if is_extra_cam(m)]
        st.caption(
            "Off by default. More CAM variants, as fast as Grad-CAM: "
            + ", ".join(LABELS.get(m, m) for m in extra)
            + ". Slower surrogates: "
            + ", ".join(LABELS.get(m, m) for m in optional)
            + "."
        )
        layers = _layers(str(config_path), checkpoint)
        default_layer = cfg.model.target_layer
        layer = (
            st.selectbox(
                "Target layer (CAM methods)",
                layers or [default_layer],
                index=(layers.index(default_layer) if default_layer in layers else 0),
            )
            or default_layer
        )
        k_max = state.loaded.num_classes if state.loaded is not None else 10
        k = st.slider("Top-k", 1, min(k_max, 20), min(5, k_max))
        colormap = (
            st.selectbox(
                "Colormap",
                COLORMAPS,
                index=COLORMAPS.index(cfg.explain.colormap)
                if cfg.explain.colormap in COLORMAPS
                else 0,
            )
            or COLORMAPS[0]
        )
        alpha = st.slider("Overlay opacity", 0.0, 1.0, float(cfg.explain.alpha), 0.05)
        outline_top: float | None = None
        if st.checkbox("Outline the top of each map"):
            outline_top = st.slider("Share of pixels to outline", 0.05, 0.5, 0.2, 0.05)

    explain_tab, gallery_tab = st.tabs(["Explain an image", "Failure gallery"])

    with explain_tab:
        upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
        loaded = state.loaded
        if loaded is None:
            st.info(state.message)
        elif upload is None:
            st.write("Upload a PNG, JPEG or WEBP image to see the prediction and the maps.")
        else:
            try:
                image = load_image(upload.getvalue())
            except ImageLoadError as exc:
                st.error(str(exc))
                image = None
            if image is not None:
                explainers = {m: build_explainer(m, cfg.explain) for m in methods}
                first = explain_image(loaded, image, explainers={}, k=k)
                choices = {f"{p.label} ({p.probability:.3f})": p.index for p in first.predictions}
                picked = st.selectbox("Class to explain", list(choices), index=0) or next(
                    iter(choices)
                )
                typed = st.text_input(
                    "Or type any class by name or index",
                    help="an exact label such as 'tabby', or its index",
                )
                class_index, problem = chosen_class(loaded.labels, choices[picked], typed)
                if problem:
                    st.warning(f"{problem}. Explaining the class picked above instead.")
                with st.spinner("Computing heatmaps..."):
                    report = explain_image(
                        loaded,
                        image,
                        explainers=explainers,
                        class_index=class_index,
                        layer=layer,
                        k=k,
                    )
                show_report(report, image, loaded.preprocessor.name, colormap, alpha, outline_top)
                if methods and st.checkbox("Compare the top classes with one method"):
                    compared = (
                        st.selectbox(
                            "Method to compare", methods, format_func=lambda m: LABELS.get(m, m)
                        )
                        or methods[0]
                    )
                    show_class_comparison(
                        loaded, image, explainers[compared], layer, colormap, alpha, outline_top
                    )
                show_downloads(
                    report,
                    image_name=upload.name,
                    model_name=model_name,
                    checkpoint=loaded.checkpoint_id,
                    colormap=colormap,
                    alpha=alpha,
                    outline_top=outline_top,
                )

    with gallery_tab:
        _gallery(cfg, model_name, state, methods, layer, colormap, alpha, outline_top)

    st.divider()
    st.caption(footer_text(state.loaded, cfg, config_path.relative_to(ROOT), layer))


def _gallery(
    cfg: Config,
    model_name: str,
    state: ModelState,
    methods: list[str],
    layer: str,
    colormap: str,
    alpha: float,
    outline_top: float | None = None,
) -> None:
    from explainvision.datasets import DatasetMissingError, image_by_id
    from explainvision.utils.manifest import default_path

    gallery = gallery_state(model_name, ROOT / default_path(model_name))
    if gallery.message:
        st.info(gallery.message)
    if gallery.manifest is None or not gallery.manifest.rows:
        return
    manifest = gallery.manifest
    st.caption(
        f"{len(manifest.rows)} misclassified images from {manifest.scanned} scanned in dataset "
        f"order, at most {manifest.cap_per_class} per true class. Checkpoint "
        f"{manifest.checkpoint_id}."
    )
    loaded = state.loaded
    if loaded is None:
        st.info(state.message)
        return
    if manifest.checkpoint_id != loaded.checkpoint_id:
        st.warning(
            "The manifest was written for another checkpoint "
            f"({manifest.checkpoint_id}); the rows may not be failures of this one."
        )
    options = methods or list(CORE_METHODS)
    method = (
        st.selectbox("Method for the gallery", options, format_func=lambda m: LABELS.get(m, m))
        or options[0]
    )
    explainer = {method: build_explainer(method, cfg.explain)}
    for row in manifest.rows:
        try:
            item = image_by_id(row.image_id, ROOT / "data")
        except (DatasetMissingError, IndexError) as exc:
            st.error(f"{row.image_id}: {exc}")
            continue
        st.markdown(
            f"**{row.image_id}** · true: {row.true_name} · predicted: {row.predicted_name} "
            f"({row.probability:.3f})"
        )
        cols = st.columns(3)
        cols[0].image(item.image, caption="test image", width="stretch")
        for col, (title, index) in zip(
            cols[1:], (("predicted", row.predicted), ("true", row.true_label)), strict=True
        ):
            report = explain_image(
                loaded, item.image, explainers=explainer, class_index=index, layer=layer
            )
            if method in report.explanations:
                heat = report.explanations[method].heatmap
                col.image(
                    highlight(report.model_input, heat, alpha, colormap, outline_top),
                    caption=f"{title} class: {report.class_label}",
                    width="stretch",
                )
            else:
                col.error(report.errors.get(method, "no map"))


if __name__ == "__main__":
    main()
