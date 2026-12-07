# Changelog

All notable changes to ExplainVision are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added

- Package skeleton under `src/explainvision/`, the MIT license, a gitignore for
  data, checkpoints and run scratch files, and pinned runtime ranges.
- CI on Linux, Windows and macOS with ruff, mypy and pytest, plus a job that
  downloads the pretrained ImageNet weights.
- Typed YAML configs for the model, the explanation methods and evaluation,
  with `configs/resnet50.yaml`, `configs/efficientnet.yaml` and
  `configs/cifar10_cnn.yaml`.
- Image loading for PNG, JPEG and WEBP, and one preprocessing path per
  checkpoint (`weights.transforms()` for ImageNet models).
- Model loaders for torchvision and for the CIFAR-10 CNN (config description
  or import path, strict and hash-pinned weights), target-layer resolution,
  and top-k prediction.
- `eval/inspect_checkpoint.py` to compare a weight file with a config.
- One explainer interface returning an image-sized heatmap and the raw map.
- Grad-CAM, Grad-CAM++ and Score-CAM through pytorch-grad-cam, Integrated
  Gradients and saliency through Captum, all differentiating the class logit.
- Optional LIME, KernelSHAP and GradientSHAP over a fixed grid of regions,
  off unless a config lists them.
- A from-scratch Grad-CAM that checks the library on the same tensor.
- `explain_image`, the one pipeline function the CLI, app and eval share,
  and a side-by-side comparison figure.
- `explainvision explain`, `explainvision layers` and `explainvision check`.
