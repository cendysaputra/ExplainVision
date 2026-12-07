# ExplainVision

**See why an image classifier made its prediction.**

![Status](https://img.shields.io/badge/status-working%2C%20no%20results%20yet-2f7d4a)
[![CI](https://github.com/cendysaputra/ExplainVision/actions/workflows/ci.yml/badge.svg)](https://github.com/cendysaputra/ExplainVision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-EE4C2C)
![Streamlit](https://img.shields.io/badge/demo-Streamlit-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-666666)

ExplainVision is a learning and portfolio project in explainable image classification. You upload a photo, a convolutional network names its top classes, and the app shows where the network was looking. Several explanation methods run on the same image, side by side, so a heatmap is something you can compare.

It is the follow-up to [VisionClassify](https://github.com/cendysaputra/VisionClassify), which classifies CIFAR-10 images with a CNN. It sits beside [AudioScope](https://github.com/cendysaputra/AudioScope) (spectrogram classification with Grad-CAM), [VecScope](https://github.com/cendysaputra/VecScope) (an embedding explorer), and [DetectIt](https://github.com/cendysaputra/DetectIt) (object detection), all under [github.com/cendysaputra](https://github.com/cendysaputra).

The code in this repository runs: the explainers, the evaluation harness and the demo page are tested on Linux, Windows and macOS. No evaluation run has been committed yet, so the [Results](#results) section stays free of scores until the rules in [PLAN.md](PLAN.md) are met.

## Overview

A classifier returns a class and a confidence. That pair does not say which pixels mattered. ExplainVision attaches an explanation to the prediction.

- The uploaded image is scored by a CNN.
- The app lists the top-k classes from that model's own label set.
- For a chosen class, it builds a heatmap with more than one method.
- Each heatmap is shown beside the others and overlaid on the image.

The core methods are Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients, and saliency maps. LIME, KernelSHAP and GradientSHAP are available but off by default, because they are slower and answer a slightly different question: a local surrogate, or a game-theoretic attribution, rather than a class activation map.

Two model families are in scope. The first is the CIFAR-10 CNN from VisionClassify, so the explanations start on a small model from the same series of projects. The second is an ImageNet-pretrained torchvision network, such as ResNet-50 or EfficientNet, so the same methods can be shown on higher-resolution photographs. The second family is there for the explanation, and this repository does not claim a new ImageNet accuracy.

A model-failure gallery shows heatmaps on images the classifier got wrong. The set comes from an evaluation manifest, so the gallery is a sample of the model's mistakes rather than a hand-picked set of flattering cases.

## How it works

![ExplainVision pipeline](docs/pipeline.svg)

Blue boxes are the classification path. Tan boxes are the explanation path. The same drawing is stored as [docs/pipeline.png](docs/pipeline.png).

1. **Input image.** A file the user uploads, or a test image named by an evaluation manifest.
2. **Preprocess.** Resize and normalize the way that model was trained. The CIFAR-10 CNN and an ImageNet network do not share a recipe. The app shows the tensor the network actually scores.
3. **CNN classifier.** A forward pass through the selected network.
4. **Prediction (top-k).** The top classes and their confidences, from the label set that belongs to the loaded model.
5. **CNN target-layer activations + gradients.** For the class being explained, the explanation reads the spatial activations of a chosen convolutional layer and the gradients of the class score at that layer. Integrated Gradients and saliency attribute the input pixels instead, and they still leave the CNN along this branch. The method decides what it reads.
6. **Explanation method.** Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients, saliency, and, when turned on, LIME or SHAP.
7. **Heatmap.** One single-channel map, upsampled to the image.
8. **Overlay on image.** The heatmap drawn on the original image, next to the other methods.

Feature maps, gradients, the target layer, class activation maps, and the comparison between methods are written out in [PLAN.md](PLAN.md#background). What each method reads, what it costs and where it misleads is in [docs/methods.md](docs/methods.md).

## Features

- Upload an image and run a CNN forward pass.
- Show the top-k predicted classes with confidences.
- Show the raw map at its native grid beside the upsampled overlay, so a 7x7 Grad-CAM does not pass for a segmentation.
- Build heatmaps with Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients, and saliency maps.
- Turn on LIME, KernelSHAP or GradientSHAP over a fixed grid of regions when the slower surrogates are wanted.
- Add XGrad-CAM, HiResCAM, LayerCAM or the class-agnostic Eigen-CAM to a config when you want more of the CAM family beside the core five.
- Overlay each heatmap on the image and compare the methods side by side.
- Switch model: the VisionClassify CIFAR-10 CNN, or an ImageNet-pretrained torchvision model (ResNet-50, EfficientNet-B0, MobileNetV3-Large and ConvNeXt-Tiny).
- Choose the class to explain: the top prediction, another class in the top-k, or the true label when the image comes from a labeled set.
- Choose the target layer, with a documented default for each architecture. A CAM method pointed at a layer with no spatial grid stops with a message that names the layer.
- A model-failure gallery of heatmaps on misclassified images, taken from an `eval/` manifest.
- A Streamlit demo that calls the same preprocessing and explainer code as the evaluation scripts, and a command-line `explainvision explain` that does too.
- An evaluation harness for deletion and insertion AUC, the randomization sanity check, and runtime, which marks a run reportable only when it meets the rules in PLAN.md.

## Models and datasets

| Model | Role | Data |
| --- | --- | --- |
| VisionClassify CIFAR-10 CNN | The classifier this project explains first. Small images, ten classes. | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009) |
| torchvision ResNet-50 | A residual network with ImageNet weights, for higher-resolution photos. | [ImageNet](https://www.image-net.org) (Russakovsky et al., 2015) |
| torchvision EfficientNet | A second pretrained architecture, so a heatmap is not an artifact of one backbone. | [ImageNet](https://www.image-net.org) |

The CIFAR-10 model is the CNN from VisionClassify, pinned by the commit and the weight file that define it. A later checkpoint in that repository, if it is a different architecture, is a different system and is not loaded in its place. ImageNet weights come from torchvision's published checkpoints. This repository does not redistribute CIFAR-10, ImageNet, or those weight files. `eval/download_cifar10.py` places CIFAR-10 in `data/`, which is gitignored.

No accuracy is listed above. A figure for any of these checkpoints will be quoted in this file only after a script in `eval/` measures the checkpoint this repository actually loads, and writes a metrics file. How that rule works, including the external accuracy reported for the VisionClassify CNN, is in [PLAN.md](PLAN.md#models-and-datasets).

## Tech stack

| Piece | Choice |
| --- | --- |
| Language | Python 3.10+ |
| Models | [PyTorch](https://pytorch.org/), [torchvision](https://pytorch.org/vision/) |
| Class activation maps | [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam) (jacobgil): Grad-CAM, Grad-CAM++, Score-CAM, and optionally XGrad-CAM, HiResCAM, LayerCAM, Eigen-CAM |
| Input attributions | [Captum](https://captum.ai/): Integrated Gradients, saliency, and SHAP variants |
| Image handling | [OpenCV](https://opencv.org/) |
| Figures | [matplotlib](https://matplotlib.org/) |
| Demo | [Streamlit](https://streamlit.io/) |

Supported version ranges are in `pyproject.toml`. Every evaluation run records the versions it actually imported in `environment.txt`.

## Project structure

```text
ExplainVision/
├── README.md
├── PLAN.md                       # design, evaluation rules, milestones
├── CHANGELOG.md
├── docs/
│   ├── pipeline.svg              # static pipeline figure
│   ├── pipeline.png
│   ├── methods.md                # one section per explanation method
│   ├── architecture.md           # which module does which step
│   └── app.md                    # what each part of the Streamlit page does
├── configs/                      # cifar10_cnn, resnet50, efficientnet, mobilenet_v3, convnext
├── data/                         # CIFAR-10 and local images (gitignored)
├── checkpoints/                  # local weight files (gitignored)
├── src/explainvision/
│   ├── models/                   # torchvision wrappers, the CIFAR-10 CNN loader, layers
│   ├── explainers/               # Grad-CAM family, Captum, optional LIME/SHAP
│   ├── metrics/                  # deletion, insertion, randomization, pointing game, runtime
│   ├── utils/                    # images, preprocessing, overlays, manifests, environment
│   ├── pipeline.py               # explain_image: the one path the CLI, app and eval share
│   ├── evaluation.py, runner.py  # the evaluation run behind eval/run_explanations.py
│   ├── batch.py                  # explain every image in a folder
│   └── cli.py                    # explain | batch | score | classes | methods | layers | labels | check | app
├── eval/                         # scripts that write logs, metrics JSON and manifests
│   ├── runs/                     # one directory per run worth keeping
│   └── manifests/                # failure-gallery manifests
├── app/
│   └── streamlit_app.py          # the demo page
└── tests/
```

`src/explainvision/` is the library; [docs/architecture.md](docs/architecture.md) says which module does which step. `eval/` holds the scripts a person runs. This README may quote a number only when one of those scripts wrote it.

## Getting started

**Status: working code, no reported results yet.** The package, the five core explainers (plus optional LIME and SHAP), the evaluation harness, the failure-gallery manifest and the Streamlit page are in the tree, with tests on Linux, Windows and macOS. ResNet-50, EfficientNet-B0, MobileNetV3-Large and ConvNeXt-Tiny load torchvision's ImageNet weights. The VisionClassify CIFAR-10 CNN needs its weight file and a pinned config before it can run; see [the CIFAR-10 model](#the-cifar-10-model).

Install (Python 3.10 or newer):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"
explainvision check                # library versions this install will record
```

Explain one image from the command line. The first run downloads the torchvision weights.

```bash
explainvision explain photo.jpg --config configs/resnet50.yaml --out explanation.png
explainvision explain photo.jpg --config configs/efficientnet.yaml --methods gradcam integrated_gradients
explainvision explain photo.jpg --config configs/convnext.yaml   # also mobilenet_v3.yaml
explainvision explain photo.jpg --json summary.json --save-maps maps/   # top-k and timings as JSON, maps as .npy
explainvision batch my_photos/ --config configs/resnet50.yaml --out-dir explanations/   # a figure and JSON per image, and index.html to browse them
explainvision score photo.jpg --config configs/resnet50.yaml   # deletion and insertion AUC on this one image
explainvision score photo.jpg --noise 5   # plus how far each map moves under small input noise
explainvision classes photo.jpg --method gradcam --top 3   # does the map move with the class?
explainvision explain photo.jpg --outline 0.2   # draw a white edge around each map's top 20% of pixels
explainvision methods                 # every method, its kind, and which are on
explainvision layers --config configs/resnet50.yaml   # layers a CAM method can read
explainvision labels cat --config configs/resnet50.yaml   # class indexes and names, e.g. 281 tabby
explainvision explain photo.jpg --class tabby   # explain a class by its exact name
```

Open the demo page. [docs/app.md](docs/app.md) walks through each control.

```bash
explainvision app                  # or: streamlit run app/streamlit_app.py
```

Run an evaluation. The script, not a person editing a file, writes the run directory described in [eval/README.md](eval/README.md).

```bash
python eval/download_cifar10.py                                     # CIFAR-10 into data/
python eval/run_explanations.py --config configs/resnet50.yaml --image-dir my_photos/ --num-images 20
python eval/run_explanations.py --config configs/cifar10_cnn.yaml --checkpoint checkpoints/cifar10_cnn.pt
python eval/build_failure_manifest.py --checkpoint checkpoints/cifar10_cnn.pt
```

Development checks: `make check` runs ruff, mypy and the tests that need no downloads; `pytest -m pretrained` also loads the real ImageNet weights.

### The CIFAR-10 model

`configs/cifar10_cnn.yaml` describes the VisionClassify network, but its architecture fields, `source_commit`, `checkpoint` and `checkpoint_sha256` are placeholders marked `PIN BEFORE USE`. Until they match the real weight file, the app shows its checkpoint-missing state and the evaluation refuses to load the model. To pin it, put the `.pt` file under `checkpoints/` (gitignored) and run:

```bash
python eval/inspect_checkpoint.py checkpoints/cifar10_cnn.pt --config configs/cifar10_cnn.yaml
```

It prints the tensors in the file, the SHA-256, and where the config and the file disagree.

## Results

No results yet. No run in `eval/runs/` has been committed, so this README states no accuracy and no explanation score.

Every number that later appears in this file will come from a script in `eval/` that was actually run. The run saves its log and a metrics JSON file, and that file records the model and the config versions. A number that was not produced that way will not be added. That includes an estimate, a partial run, a score remembered from another project, and a vendor figure presented as a measurement made here.

`eval/run_explanations.py` computes deletion AUC, insertion AUC, the model-parameter randomization sanity check of Adebayo et al. (2018), and runtime per method. The pointing game runs when a regions file gives boxes for the images (`--regions`); without one it is recorded as not run, because neither CIFAR-10 nor the ImageNet classification split ships ground-truth regions. Definitions, citations, and the rule for a reportable run are in [PLAN.md](PLAN.md#evaluation-plan) and [eval/README.md](eval/README.md).

## Roadmap

The work is sequenced in [PLAN.md](PLAN.md#milestones). Checked items there are in the repository.

1. **Skeleton.** Done: package layout, pinned dependency ranges, the MIT license file, CI on three operating systems.
2. **Models.** Done for the torchvision ImageNet models. The CIFAR-10 CNN loader is in place and waits for the pinned weight file.
3. **Explainers.** Done: Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients and saliency behind one heatmap interface, plus optional LIME and SHAP.
4. **Evaluation.** Done: deletion and insertion, the randomization sanity check, runtime, run directories, and the failure-gallery manifest.
5. **Streamlit.** Done: upload, top-k, raw maps beside overlays, the failure gallery and the footer, calling the same code as `eval/`.
6. **Write-up.** Next: run the CIFAR-10 CNN evaluation once the checkpoint is pinned, then fill in Results from the metrics files only.

## Related projects

- [VisionClassify](https://github.com/cendysaputra/VisionClassify) — CNN image classification on CIFAR-10. ExplainVision explains that model.
- [AudioScope](https://github.com/cendysaputra/AudioScope) — environmental sound classification on log-mel spectrograms, with Grad-CAM on the spectrogram.
- [VecScope](https://github.com/cendysaputra/VecScope) — a tokenizer and embedding explorer.
- [DetectIt](https://github.com/cendysaputra/DetectIt) — object detection.

## License

ExplainVision is released under the [MIT License](LICENSE). Datasets and pretrained weights keep their own licenses, and the MIT license does not relicense them.
