"""Typed configuration for models, explanation methods and evaluation runs.

A config file is YAML with up to three sections::

    model:     # which network, which weights, which target layer
    explain:   # which methods, and the knobs that change their maps
    eval:      # how an evaluation run scores the maps

Every value that changes a heatmap or a metric lives here, so a run can
store the resolved config next to its metrics and be repeated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODEL_FAMILIES = ("torchvision", "cifar10_cnn")

#: The core methods, on by default.
CORE_METHODS = ("gradcam", "gradcampp", "scorecam", "integrated_gradients", "saliency")
#: More class activation maps from pytorch-grad-cam, as fast as Grad-CAM, off by default.
EXTRA_CAM_METHODS = ("xgradcam", "hirescam", "layercam", "eigencam")
#: Slower methods that stay off unless a config turns them on.
OPTIONAL_METHODS = ("lime", "gradient_shap", "kernel_shap")
ALL_METHODS = CORE_METHODS + EXTRA_CAM_METHODS + OPTIONAL_METHODS
IG_BASELINES = ("zeros", "blur")
IMAGE_SOURCES = ("cifar10_test", "folder")


class ConfigError(ValueError):
    """A config file is missing a field or holds a value the code cannot use."""


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ConfigError(f"{where}.{key} is required")
    return mapping[key]


def _reject_unknown(mapping: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"{where} has unknown field(s): {', '.join(unknown)}")


@dataclass(frozen=True)
class ModelConfig:
    """Which network to load and how to read it.

    ``family`` is ``torchvision`` for an ImageNet-pretrained torchvision CNN,
    or ``cifar10_cnn`` for the VisionClassify CIFAR-10 CNN.
    """

    name: str
    family: str
    target_layer: str
    score: str = "logit"
    # torchvision family
    constructor: str | None = None
    weights: str | None = None
    # cifar10_cnn family
    architecture: dict[str, Any] | None = None
    module: str | None = None
    checkpoint: str | None = None
    checkpoint_sha256: str | None = None
    source_repo: str | None = None
    source_commit: str | None = None
    preprocess: dict[str, Any] | None = None
    labels: list[str] | None = None
    # parameter-randomization cascade, top of the network first
    randomization_stages: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        where = "model"
        if not isinstance(data, dict):
            raise ConfigError(f"{where} must be a mapping")
        _reject_unknown(data, set(cls.__dataclass_fields__), where)
        name = _require(data, "name", where)
        family = _require(data, "family", where)
        if family not in MODEL_FAMILIES:
            raise ConfigError(f"{where}.family must be one of {', '.join(MODEL_FAMILIES)}")
        target_layer = _require(data, "target_layer", where)
        score = data.get("score", "logit")
        if score != "logit":
            raise ConfigError(
                f"{where}.score must be 'logit': softmax gradients shrink on confident "
                "predictions, so explanations differentiate the class logit"
            )
        if family == "torchvision":
            _require(data, "constructor", where)
            _require(data, "weights", where)
        if family == "cifar10_cnn":
            if not data.get("architecture") and not data.get("module"):
                raise ConfigError(f"{where} needs an architecture spec or a module import path")
            _require(data, "preprocess", where)
            labels = _require(data, "labels", where)
            if len(labels) != 10:
                raise ConfigError(f"{where}.labels must list the 10 CIFAR-10 classes")
        stages = data.get("randomization_stages") or []
        return cls(
            name=str(name),
            family=str(family),
            target_layer=str(target_layer),
            score=score,
            constructor=data.get("constructor"),
            weights=data.get("weights"),
            architecture=data.get("architecture"),
            module=data.get("module"),
            checkpoint=data.get("checkpoint"),
            checkpoint_sha256=data.get("checkpoint_sha256"),
            source_repo=data.get("source_repo"),
            source_commit=data.get("source_commit"),
            preprocess=data.get("preprocess"),
            labels=list(data["labels"]) if data.get("labels") else None,
            randomization_stages=[str(s) for s in stages],
        )


@dataclass(frozen=True)
class ExplainConfig:
    """Which methods run, and every knob that changes their maps."""

    methods: tuple[str, ...] = CORE_METHODS
    ig_steps: int = 50
    ig_baseline: str = "zeros"
    scorecam_batch_size: int = 32
    lime_samples: int = 500
    lime_grid: int = 8
    shap_samples: int = 50
    seed: int = 0
    colormap: str = "turbo"
    alpha: float = 0.5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ExplainConfig:
        where = "explain"
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ConfigError(f"{where} must be a mapping")
        _reject_unknown(data, set(cls.__dataclass_fields__), where)
        defaults = cls()
        methods = tuple(data.get("methods") or defaults.methods)
        unknown = [m for m in methods if m not in ALL_METHODS]
        if unknown:
            raise ConfigError(
                f"{where}.methods has unknown method(s): {', '.join(unknown)}; "
                f"choose from {', '.join(ALL_METHODS)}"
            )
        if len(set(methods)) != len(methods):
            raise ConfigError(f"{where}.methods lists a method twice")
        values: dict[str, Any] = {"methods": methods}
        for name in (
            "ig_steps",
            "scorecam_batch_size",
            "lime_samples",
            "lime_grid",
            "shap_samples",
        ):
            value = int(data.get(name, getattr(defaults, name)))
            if value < 1:
                raise ConfigError(f"{where}.{name} must be at least 1")
            values[name] = value
        values["seed"] = int(data.get("seed", defaults.seed))
        baseline = data.get("ig_baseline", defaults.ig_baseline)
        if baseline not in IG_BASELINES:
            raise ConfigError(f"{where}.ig_baseline must be one of {', '.join(IG_BASELINES)}")
        values["ig_baseline"] = baseline
        values["colormap"] = str(data.get("colormap", defaults.colormap))
        alpha = float(data.get("alpha", defaults.alpha))
        if not 0.0 <= alpha <= 1.0:
            raise ConfigError(f"{where}.alpha must be between 0 and 1")
        values["alpha"] = alpha
        return cls(**values)


@dataclass(frozen=True)
class EvalConfig:
    """How an evaluation run scores the maps (PLAN.md, Evaluation plan)."""

    images: str = "cifar10_test"
    image_dir: str | None = None
    num_images: int = 100
    deletion_fill: str = "mean"
    insertion_blur_kernel: int = 11
    insertion_blur_sigma: float = 5.0
    steps: int = 20
    randomization_images: int = 10
    warmup: int = 2
    seed: int = 0
    #: JSON boxes per image for the pointing game; see :mod:`explainvision.regions`.
    regions: str | None = None
    #: Pixels a region grows by before the peak is tested against it.
    pointing_tolerance: int = 0
    #: Images scored for max-sensitivity; 0 turns the metric off.
    sensitivity_images: int = 0
    #: Noise half-width as a fraction of the model input's standard deviation.
    sensitivity_radius: float = 0.02
    #: Noisy copies per image.
    sensitivity_samples: int = 5

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EvalConfig:
        where = "eval"
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ConfigError(f"{where} must be a mapping")
        _reject_unknown(data, set(cls.__dataclass_fields__), where)
        defaults = cls()
        images = data.get("images", defaults.images)
        if images not in IMAGE_SOURCES:
            raise ConfigError(f"{where}.images must be one of {', '.join(IMAGE_SOURCES)}")
        image_dir = data.get("image_dir")
        if images == "folder" and not image_dir:
            raise ConfigError(f"{where}.image_dir is required when images is 'folder'")
        if data.get("deletion_fill", defaults.deletion_fill) != "mean":
            raise ConfigError(
                f"{where}.deletion_fill must be 'mean': removed pixels take the dataset "
                "mean, which is zero in the normalized tensor"
            )
        kernel = int(data.get("insertion_blur_kernel", defaults.insertion_blur_kernel))
        if kernel < 1 or kernel % 2 == 0:
            raise ConfigError(f"{where}.insertion_blur_kernel must be a positive odd number")
        sigma = float(data.get("insertion_blur_sigma", defaults.insertion_blur_sigma))
        if sigma <= 0:
            raise ConfigError(f"{where}.insertion_blur_sigma must be positive")
        counts: dict[str, int] = {}
        for name in ("num_images", "steps", "randomization_images"):
            counts[name] = int(data.get(name, getattr(defaults, name)))
            if counts[name] < 1:
                raise ConfigError(f"{where}.{name} must be at least 1")
        warmup = int(data.get("warmup", defaults.warmup))
        if warmup < 0:
            raise ConfigError(f"{where}.warmup cannot be negative")
        tolerance = int(data.get("pointing_tolerance", defaults.pointing_tolerance))
        if tolerance < 0:
            raise ConfigError(f"{where}.pointing_tolerance cannot be negative")
        sensitivity_images = int(data.get("sensitivity_images", defaults.sensitivity_images))
        if sensitivity_images < 0:
            raise ConfigError(f"{where}.sensitivity_images cannot be negative")
        radius = float(data.get("sensitivity_radius", defaults.sensitivity_radius))
        if radius <= 0:
            raise ConfigError(f"{where}.sensitivity_radius must be positive")
        samples = int(data.get("sensitivity_samples", defaults.sensitivity_samples))
        if samples < 1:
            raise ConfigError(f"{where}.sensitivity_samples must be at least 1")
        regions = data.get("regions")
        return cls(
            images=images,
            image_dir=str(image_dir) if image_dir else None,
            insertion_blur_kernel=kernel,
            insertion_blur_sigma=sigma,
            warmup=warmup,
            seed=int(data.get("seed", defaults.seed)),
            num_images=counts["num_images"],
            steps=counts["steps"],
            randomization_images=counts["randomization_images"],
            regions=str(regions) if regions else None,
            pointing_tolerance=tolerance,
            sensitivity_images=sensitivity_images,
            sensitivity_radius=radius,
            sensitivity_samples=samples,
        )


@dataclass(frozen=True)
class Config:
    """A whole config file."""

    model: ModelConfig
    explain: ExplainConfig = field(default_factory=ExplainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("source", None)
        return data


def config_from_dict(data: dict[str, Any], source: str | None = None) -> Config:
    if not isinstance(data, dict):
        raise ConfigError("a config file must hold a mapping at the top level")
    _reject_unknown(data, {"model", "explain", "eval"}, "config")
    model = ModelConfig.from_dict(_require(data, "model", "config"))
    explain = ExplainConfig.from_dict(data.get("explain"))
    evaluation = EvalConfig.from_dict(data.get("eval"))
    return Config(model=model, explain=explain, eval=evaluation, source=source)


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return config_from_dict(data, source=str(path))
