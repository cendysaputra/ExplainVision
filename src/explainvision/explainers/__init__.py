"""Explanation methods behind one heatmap interface.

``build_explainer("gradcam", cfg.explain)`` returns an object whose
``explain(model, batch, class_index, layer)`` gives an
:class:`~explainvision.explainers.base.Explanation`.
"""

from __future__ import annotations

from explainvision.config import (
    ALL_METHODS,
    EXTRA_CAM_METHODS,
    OPTIONAL_METHODS,
    ExplainConfig,
)
from explainvision.explainers.base import KINDS, Explainer, Explanation

__all__ = [
    "KINDS",
    "LABELS",
    "Explainer",
    "Explanation",
    "build_explainer",
    "build_explainers",
]

#: How each method is named on screen and in figures.
LABELS = {
    "gradcam": "Grad-CAM",
    "gradcampp": "Grad-CAM++",
    "scorecam": "Score-CAM",
    "integrated_gradients": "Integrated Gradients",
    "saliency": "Saliency",
    "lime": "LIME",
    "gradient_shap": "GradientSHAP",
    "kernel_shap": "KernelSHAP",
    "xgradcam": "XGrad-CAM",
    "hirescam": "HiResCAM",
    "layercam": "LayerCAM",
    "eigencam": "Eigen-CAM",
}


_EXTRA_CAMS = {
    "xgradcam": "XGradCAMExplainer",
    "hirescam": "HiResCAMExplainer",
    "layercam": "LayerCAMExplainer",
    "eigencam": "EigenCAMExplainer",
}


def build_explainer(name: str, cfg: ExplainConfig | None = None) -> Explainer:
    """Construct one method with the settings from the explain config."""
    cfg = cfg or ExplainConfig()
    if name not in ALL_METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(ALL_METHODS)}")
    if name == "gradcam":
        from explainvision.explainers.cam import GradCAMExplainer

        return GradCAMExplainer()
    if name == "gradcampp":
        from explainvision.explainers.cam import GradCAMPlusPlusExplainer

        return GradCAMPlusPlusExplainer()
    if name == "scorecam":
        from explainvision.explainers.cam import ScoreCAMExplainer

        return ScoreCAMExplainer(batch_size=cfg.scorecam_batch_size)
    if name in _EXTRA_CAMS:
        from explainvision.explainers import cam

        return getattr(cam, _EXTRA_CAMS[name])()
    if name == "integrated_gradients":
        from explainvision.explainers.attribution import IntegratedGradientsExplainer

        return IntegratedGradientsExplainer(steps=cfg.ig_steps, baseline=cfg.ig_baseline)
    if name == "saliency":
        from explainvision.explainers.attribution import SaliencyExplainer

        return SaliencyExplainer()
    if name == "lime":
        from explainvision.explainers.optional import LimeExplainer

        return LimeExplainer(samples=cfg.lime_samples, grid=cfg.lime_grid, seed=cfg.seed)
    if name == "kernel_shap":
        from explainvision.explainers.optional import KernelShapExplainer

        return KernelShapExplainer(samples=cfg.lime_samples, grid=cfg.lime_grid, seed=cfg.seed)
    from explainvision.explainers.optional import GradientShapExplainer

    return GradientShapExplainer(samples=cfg.shap_samples, seed=cfg.seed)


def build_explainers(cfg: ExplainConfig) -> dict[str, Explainer]:
    """Every method the config turns on, in config order."""
    return {name: build_explainer(name, cfg) for name in cfg.methods}


def is_optional(name: str) -> bool:
    """Slow methods (LIME and the SHAP variants) that a page should not run by default."""
    return name in OPTIONAL_METHODS


def is_extra_cam(name: str) -> bool:
    """CAM variants beyond the core three: fast, but off by default."""
    return name in EXTRA_CAM_METHODS
