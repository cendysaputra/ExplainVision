"""Command-line entry point: ``explainvision`` or ``python -m explainvision``.

explainvision explain photo.jpg --config configs/resnet50.yaml --out cmp.png
explainvision explain photo.jpg --json summary.json --save-maps maps/
explainvision batch my_photos/ --config configs/resnet50.yaml --out-dir explanations/
explainvision score photo.jpg --config configs/resnet50.yaml
explainvision classes photo.jpg --method gradcam --top 3
explainvision methods --config configs/resnet50.yaml
explainvision layers --config configs/resnet50.yaml
explainvision labels cat --config configs/resnet50.yaml
explainvision check
explainvision app
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from explainvision import __version__
from explainvision.config import ALL_METHODS, ConfigError, load_config
from explainvision.utils.device import CHOICES as DEVICE_CHOICES

if TYPE_CHECKING:
    from explainvision.models.base import LoadedModel


def _fraction(text: str) -> float:
    """An argparse type for a share of the pixels, in (0, 1]."""
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return value


CLASS_HELP = "class to explain: an index or the exact label, e.g. 281 or 'tabby'"
OUTLINE_HELP = "outline this share of each map's highest pixels, e.g. 0.2"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="explainvision",
        description="See why an image classifier made its prediction.",
    )
    parser.add_argument("--version", action="version", version=f"explainvision {__version__}")
    sub = parser.add_subparsers(dest="command")

    explain = sub.add_parser("explain", help="explain one image and save the comparison figure")
    explain.add_argument("image", type=Path, help="a PNG, JPEG or WEBP file")
    explain.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))
    explain.add_argument("--methods", nargs="+", choices=ALL_METHODS, help="override the config")
    explain.add_argument("--class", dest="class_index", metavar="CLASS", help=CLASS_HELP)
    explain.add_argument("--layer", help="target layer for the CAM methods")
    explain.add_argument("--k", type=int, default=5, help="how many top classes to list")
    explain.add_argument("--checkpoint", type=Path, help="weight file for the CIFAR-10 CNN")
    explain.add_argument("--out", type=Path, default=Path("explanation.png"))
    explain.add_argument(
        "--device", default="cpu", choices=DEVICE_CHOICES, help="where the model runs"
    )
    explain.add_argument("--json", type=Path, help="also write a JSON summary to this file")
    explain.add_argument(
        "--save-maps", type=Path, help="also write each map as .npy files in this directory"
    )
    explain.add_argument("--outline", type=_fraction, metavar="FRACTION", help=OUTLINE_HELP)

    batch = sub.add_parser("batch", help="explain every image in a folder")
    batch.add_argument("image_dir", type=Path, help="a folder of PNG, JPEG or WEBP files")
    batch.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))
    batch.add_argument("--methods", nargs="+", choices=ALL_METHODS, help="override the config")
    batch.add_argument("--layer", help="target layer for the CAM methods")
    batch.add_argument("--k", type=int, default=5, help="how many top classes to list")
    batch.add_argument("--limit", type=int, help="only the first N files by name")
    batch.add_argument("--checkpoint", type=Path, help="weight file for the CIFAR-10 CNN")
    batch.add_argument("--out-dir", type=Path, default=Path("explanations"))
    batch.add_argument("--outline", type=_fraction, metavar="FRACTION", help=OUTLINE_HELP)
    batch.add_argument(
        "--device", default="cpu", choices=DEVICE_CHOICES, help="where the model runs"
    )

    score = sub.add_parser("score", help="deletion and insertion AUC of each method on one image")
    score.add_argument("image", type=Path, help="a PNG, JPEG or WEBP file")
    score.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))
    score.add_argument("--methods", nargs="+", choices=ALL_METHODS, help="override the config")
    score.add_argument("--class", dest="class_index", metavar="CLASS", help=CLASS_HELP)
    score.add_argument("--checkpoint", type=Path, help="weight file for the CIFAR-10 CNN")
    score.add_argument(
        "--noise",
        type=int,
        default=0,
        metavar="N",
        help="also report max-sensitivity over N noisy copies (eval.sensitivity_radius)",
    )
    score.add_argument(
        "--device", default="cpu", choices=DEVICE_CHOICES, help="where the model runs"
    )

    classes = sub.add_parser("classes", help="one method for each of the top classes")
    classes.add_argument("image", type=Path, help="a PNG, JPEG or WEBP file")
    classes.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))
    classes.add_argument("--method", default="gradcam", choices=ALL_METHODS)
    classes.add_argument("--top", type=int, default=3, help="how many classes")
    classes.add_argument("--layer", help="target layer for a CAM method")
    classes.add_argument("--checkpoint", type=Path, help="weight file for the CIFAR-10 CNN")
    classes.add_argument("--out", type=Path, default=Path("classes.png"))
    classes.add_argument("--outline", type=_fraction, metavar="FRACTION", help=OUTLINE_HELP)
    classes.add_argument(
        "--device", default="cpu", choices=DEVICE_CHOICES, help="where the model runs"
    )

    methods = sub.add_parser("methods", help="list the explanation methods")
    methods.add_argument("--config", type=Path, help="mark the methods this config turns on")

    layers = sub.add_parser("layers", help="list the layers a CAM method can read")
    layers.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))

    labels = sub.add_parser("labels", help="list the classes a model predicts, or search them")
    labels.add_argument("query", nargs="?", help="only labels containing this text")
    labels.add_argument("--config", type=Path, default=Path("configs/resnet50.yaml"))

    sub.add_parser("check", help="report the installed libraries")

    app = sub.add_parser("app", help="open the Streamlit demo page")
    app.add_argument("--port", type=int, help="port for the local server")
    return parser


def app_script() -> Path:
    """``app/streamlit_app.py`` in the source checkout this package runs from."""
    return Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


def app_command(port: int | None = None) -> list[str]:
    command = [sys.executable, "-m", "streamlit", "run", str(app_script())]
    if port is not None:
        command += ["--server.port", str(port)]
    return command


def _cmd_app(args: argparse.Namespace) -> int:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        print(
            'explainvision: Streamlit is not installed; run pip install -e ".[app]"',
            file=sys.stderr,
        )
        return 2
    if not app_script().is_file():
        print(
            f"explainvision: the app runs from a source checkout; {app_script()} is not there",
            file=sys.stderr,
        )
        return 2
    return subprocess.call(app_command(args.port))


def _class_index(loaded: LoadedModel, value: str | None) -> int | None:
    from explainvision.predict import resolve_class

    return None if value is None else resolve_class(loaded.labels, value)


def _cmd_explain(args: argparse.Namespace) -> int:
    from explainvision.figures import comparison_figure, save_figure
    from explainvision.models import load_model
    from explainvision.pipeline import explain_image, save_maps
    from explainvision.utils.image import load_image

    cfg = load_config(args.config)
    explain_cfg = cfg.explain
    if args.methods:
        explain_cfg = replace(explain_cfg, methods=tuple(args.methods))
    from explainvision.utils.device import resolve_device

    loaded = load_model(cfg.model, checkpoint=args.checkpoint).to(resolve_device(args.device))
    report = explain_image(
        loaded,
        load_image(args.image),
        cfg=explain_cfg,
        class_index=_class_index(loaded, args.class_index),
        layer=args.layer,
        k=args.k,
    )
    print(f"model:  {cfg.model.name} [{loaded.checkpoint_id}] on {loaded.device}")
    print(f"input:  {loaded.preprocessor.name}")
    for rank, p in enumerate(report.predictions, start=1):
        print(f"  {rank}. {p.label:30s} {p.probability:.4f}  (logit {p.logit:.3f})")
    print(f"explaining class {report.class_index} ({report.class_label}) at layer {report.layer}")
    for name, explanation in report.explanations.items():
        h, w = explanation.grid
        print(f"  {name:22s} {h}x{w} map, {explanation.seconds:.2f} s")
    for name, message in report.errors.items():
        print(f"  {name:22s} failed: {message}", file=sys.stderr)
    if len(report.explanations) > 1:
        from explainvision.metrics.agreement import pairwise_agreement

        heatmaps = {name: e.heatmap for name, e in report.explanations.items()}
        print("agreement (Spearman, IoU of the top 10% of pixels):")
        for pair in pairwise_agreement(heatmaps):
            rho = "n/a" if pair.to_dict()["spearman"] is None else f"{pair.spearman:+.2f}"
            print(f"  {pair.first} / {pair.second}: {rho}, {pair.top_iou:.2f}")
    fig = comparison_figure(
        report,
        alpha=explain_cfg.alpha,
        colormap=explain_cfg.colormap,
        outline_top=args.outline,
    )
    print(f"saved {save_figure(fig, args.out)}")
    if args.json:
        summary = {
            "image": str(args.image),
            "model": cfg.model.name,
            "checkpoint": loaded.checkpoint_id,
            "device": str(loaded.device),
            **report.to_dict(),
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"saved {args.json}")
    if args.save_maps:
        written = save_maps(report, args.save_maps)
        print(f"saved {len(written)} map files in {args.save_maps}")
    return 1 if report.errors and not report.explanations else 0


def _cmd_batch(args: argparse.Namespace) -> int:
    from explainvision.batch import explain_folder
    from explainvision.datasets import DatasetMissingError
    from explainvision.models import load_model
    from explainvision.utils.device import resolve_device

    cfg = load_config(args.config)
    explain_cfg = cfg.explain
    if args.methods:
        explain_cfg = replace(explain_cfg, methods=tuple(args.methods))
    loaded = load_model(cfg.model, checkpoint=args.checkpoint).to(resolve_device(args.device))
    try:
        result = explain_folder(
            loaded,
            args.image_dir,
            args.out_dir,
            cfg=explain_cfg,
            k=args.k,
            limit=args.limit,
            layer=args.layer,
            outline_top=args.outline,
        )
    except DatasetMissingError as exc:
        print(f"explainvision: {exc}", file=sys.stderr)
        return 2
    for name, label in result.explained.items():
        print(f"  {name:30s} {label}")
    for name, message in result.failed.items():
        print(f"  {name:30s} failed: {message}", file=sys.stderr)
    print(f"explained {len(result.explained)} images into {result.out_dir}")
    print(f"open {result.out_dir / 'index.html'} to look through them")
    return 1 if result.failed and not result.explained else 0


def _cmd_score(args: argparse.Namespace) -> int:
    from explainvision.evaluation import image_curves
    from explainvision.explainers import build_explainer
    from explainvision.metrics.robustness import max_sensitivity
    from explainvision.models import load_model
    from explainvision.pipeline import explain_image
    from explainvision.utils.device import resolve_device
    from explainvision.utils.image import load_image

    cfg = load_config(args.config)
    if args.methods:
        cfg = replace(cfg, explain=replace(cfg.explain, methods=tuple(args.methods)))
    loaded = load_model(cfg.model, checkpoint=args.checkpoint).to(resolve_device(args.device))
    report = explain_image(
        loaded,
        load_image(args.image),
        cfg=cfg.explain,
        class_index=_class_index(loaded, args.class_index),
        k=1,
    )
    if args.noise < 0:
        raise ValueError("--noise cannot be negative")
    print(f"class {report.class_index} ({report.class_label}), {cfg.eval.steps} steps")
    header = f"{'method':22s} {'deletion AUC':>13s} {'insertion AUC':>14s}"
    print(header + (f" {'max-sensitivity':>16s}" if args.noise else ""))
    for name, explanation in report.explanations.items():
        deletion, insertion = image_curves(
            loaded, report.batch, explanation.heatmap, report.class_index, cfg
        )
        line = f"{name:22s} {deletion.auc:13.3f} {insertion.auc:14.3f}"
        if args.noise:
            steadiness = max_sensitivity(
                loaded.model,
                build_explainer(name, cfg.explain),
                report.batch,
                report.class_index,
                layer=explanation.target_layer,
                radius=cfg.eval.sensitivity_radius,
                samples=args.noise,
                seed=cfg.eval.seed,
            )
            line += f" {steadiness.max_change:16.3f}"
        print(line)
    for name, message in report.errors.items():
        print(f"{name:22s} failed: {message}", file=sys.stderr)
    print("one image says little; deletion: lower is better, insertion: higher is better")
    if args.noise:
        print("max-sensitivity: lower is steadier, which is not the same as more faithful")
    return 1 if report.errors and not report.explanations else 0


def _cmd_classes(args: argparse.Namespace) -> int:
    from explainvision.explainers import build_explainer
    from explainvision.figures import class_figure, save_figure
    from explainvision.models import load_model
    from explainvision.pipeline import explain_classes
    from explainvision.utils.device import resolve_device
    from explainvision.utils.image import load_image

    cfg = load_config(args.config)
    loaded = load_model(cfg.model, checkpoint=args.checkpoint).to(resolve_device(args.device))
    if not 1 <= args.top <= loaded.num_classes:
        raise ValueError(f"--top must be between 1 and {loaded.num_classes}")
    reports = explain_classes(
        loaded,
        load_image(args.image),
        build_explainer(args.method, cfg.explain),
        top=args.top,
        layer=args.layer,
    )
    for report in reports:
        failed = report.errors.get(args.method)
        print(f"  {report.class_label:30s}" + (f" failed: {failed}" if failed else ""))
    fig = class_figure(
        reports,
        args.method,
        alpha=cfg.explain.alpha,
        colormap=cfg.explain.colormap,
        outline_top=args.outline,
    )
    print(f"saved {save_figure(fig, args.out)}")
    return 0


def _cmd_methods(args: argparse.Namespace) -> int:
    from explainvision.config import CORE_METHODS
    from explainvision.explainers import LABELS, build_explainer, is_extra_cam, is_optional

    enabled = set(load_config(args.config).explain.methods) if args.config else set(CORE_METHODS)
    print(f"{'name':22s} {'method':22s} {'kind':12s} {'layer':6s} group")
    for name in ALL_METHODS:
        explainer = build_explainer(name)
        group = "optional" if is_optional(name) else "extra CAM" if is_extra_cam(name) else "core"
        mark = "*" if name in enabled else " "
        layer = "yes" if explainer.uses_layer else "no"
        print(
            f"{mark}{name:21s} {LABELS.get(name, name):22s} {explainer.kind:12s} {layer:6s} {group}"
        )
    source = args.config or "the defaults"
    print(f"* on in {source}; see docs/methods.md for what each one reads and costs")
    return 0


def _cmd_layers(args: argparse.Namespace) -> int:
    import torch

    from explainvision.models import load_model
    from explainvision.models.layers import layer_output_shape, spatial_layer_names

    cfg = load_config(args.config)
    loaded = load_model(cfg.model, pretrained=False)
    h, w = loaded.preprocessor.input_size
    batch = torch.zeros(1, 3, h, w)
    for name in spatial_layer_names(loaded.model, batch):
        marker = "  <- default" if name == cfg.model.target_layer else ""
        print(f"{name:40s} {layer_output_shape(loaded.model, name, batch)}{marker}")
    return 0


def _cmd_labels(args: argparse.Namespace) -> int:
    from explainvision.models import model_labels
    from explainvision.predict import find_labels

    names = model_labels(load_config(args.config).model)
    rows = find_labels(names, args.query) if args.query else list(enumerate(names))
    for index, label in rows:
        print(f"{index:5d}  {label}")
    if args.query and not rows:
        print(f"no label contains {args.query!r}", file=sys.stderr)
        return 1
    return 0


def _cmd_check() -> int:
    from explainvision.utils.env import library_versions

    for name, version in library_versions().items():
        print(f"{name:18s} {version}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "explain":
            return _cmd_explain(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "score":
            return _cmd_score(args)
        if args.command == "classes":
            return _cmd_classes(args)
        if args.command == "methods":
            return _cmd_methods(args)
        if args.command == "layers":
            return _cmd_layers(args)
        if args.command == "labels":
            return _cmd_labels(args)
        if args.command == "check":
            return _cmd_check()
        if args.command == "app":
            return _cmd_app(args)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"explainvision: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
