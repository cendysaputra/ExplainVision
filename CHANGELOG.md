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
- Deletion and insertion curves with their areas, the cascading parameter
  randomization check with Spearman correlation, the pointing game (recorded
  as not run without regions) and per-image runtime after a warmup.
- CIFAR-10 and image-folder readers in a fixed order, and
  `eval/download_cifar10.py`.
- `eval/run_explanations.py`, which writes a run directory whose
  `metrics.json` is reportable only for a finished run on a clean tree with
  trained weights and complete methods.
- `eval/build_failure_manifest.py`, the misclassification manifest capped per
  true class in dataset order.
- The Streamlit page `app/streamlit_app.py`: upload, model, methods, layer,
  class and top-k; the model input beside the upload; raw maps at their native
  grid beside the overlays; a gallery tab bound to the manifest; a footer with
  checkpoint, config, preprocessing, layer and git revision; and a
  checkpoint-missing state that shows no class bars.
- `explainvision app`, which starts the Streamlit page from the installed
  package.
- `eval/summarize_run.py`, which turns a reportable `metrics.json` into the
  README results table and refuses a run that is not reportable unless
  `--draft` is given.
- `--device cpu|cuda|mps|auto` on `explainvision explain` and
  `eval/run_explanations.py`; the device is recorded in `metrics.json`, and a
  device that is not available stops the run instead of falling back.
- XGrad-CAM, HiResCAM, LayerCAM and Eigen-CAM as extra CAM methods a config
  can list. Eigen-CAM uses no class score, so the page says its map is the
  same for every class.
- `docs/methods.md`, one section per method: what it reads, what it costs and
  where it misleads.
- `--json` and `--save-maps` on `explainvision explain`: a JSON summary of
  the predictions and each method, and every heatmap and raw map as `.npy`.
- `explainvision batch`, which explains every image in a folder into one
  figure and one JSON summary each, plus an `index.json` that also lists the
  images that failed.
- Download buttons on the page for the comparison figure and the JSON
  summary of the explanation shown.
- The pointing game on real regions: `--regions` or `eval.regions` names a
  JSON file of boxes per image, the boxes go through the model's own
  preprocessing, and each method gets hits, misses and a score in
  `metrics.json`. `eval.pointing_tolerance` sets the pixel slack.
- `configs/mobilenet_v3.yaml` and `configs/convnext.yaml`: MobileNetV3-Large
  and ConvNeXt-Tiny with their ImageNet weights, a 7x7 target layer and a full
  randomization cascade each.
- Method agreement in every evaluation run: per pair of methods, the mean
  Spearman correlation and the mean IoU of the top 10% of pixels, with a
  matrix figure. It describes the maps and is not scored as correctness.
- The page shows each method's notes (grid, baseline, convergence delta and
  the like) under its maps, and a table of how much the methods agree for the
  uploaded image; `explainvision explain` prints the same agreement.
- `explainvision methods`, which lists every method with its kind, whether it
  reads a layer and whether a config turns it on, and `explainvision score`,
  which prints deletion and insertion AUC per method for one image.
- `explainvision classes`, which draws one method for each of the top
  classes of an image, to see whether the map moves with the class.
- The page can draw one method across the top three classes of the uploaded
  image.
- Seeded 95% bootstrap intervals for every AUC mean, shown in the results
  table, and `paired_comparison`: per pair of methods, on how many images each
  one had the better deletion or insertion curve.
- Map concentration per method in every run: mean Gini coefficient,
  normalized entropy and top-10% mass, described as readability, not
  faithfulness.
- `eval/compare_runs.py`, which prints several runs side by side, and
  `--seed` on `eval/run_explanations.py`.
- `docs/architecture.md`, which maps each step of the pipeline onto its module,
  and `docs/app.md`, which walks through the Streamlit page. Tests keep both
  in step with the code.
- Python 3.13 in the CI test matrix on Linux.
- Max-sensitivity (Yeh et al., 2019), off by default: `eval.sensitivity_images`
  or `--sensitivity-images` scores how far each map moves under small input
  noise, `eval/summarize_run.py` prints it as its own table, and
  `explainvision score --noise N` reports it for one image.
- `--outline FRACTION` on `explain`, `batch` and `classes`, and a matching
  checkbox on the Streamlit page, draw a white edge around the top share of
  each map's pixels. The edge marks where the map is highest, not the object.
- Classes by name: `--class tabby` on `explain` and `score`, a name box on the
  Streamlit page, and `explainvision labels [text]` to list or search a model's
  classes without loading its weights. A name must match one label exactly;
  a partial match is refused with the close candidates.
- `explainvision batch` also writes `index.html`, one page with every figure,
  its top class and the images that failed.

### Changed

- mypy now requires full type hints across the package and the Streamlit page.
