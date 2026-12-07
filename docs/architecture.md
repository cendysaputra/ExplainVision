# How the code is laid out

ExplainVision has three front doors: the `explainvision` command, the
Streamlit app and the evaluation scripts in `eval/`. All three call the same
package, so a heatmap in the app is the same array the evaluation scores.

The picture in [pipeline.svg](pipeline.svg) shows the path of one image.
This page maps that path onto the modules.

## One image, end to end

| Step | Module | What it does |
| --- | --- | --- |
| Configuration | `explainvision.config` | Typed model, method and evaluation settings, read from `configs/*.yaml`. |
| Model | `explainvision.models` | Loads a torchvision ImageNet network or the VisionClassify CIFAR-10 CNN, with its own preprocessor and target layer. |
| Target layer | `explainvision.models.layers` | Finds the layer by name and checks that it still has a spatial grid. |
| Preprocessing | `explainvision.utils.preprocess` | One path per checkpoint, so the model and the overlay see the same crop. |
| Prediction | `explainvision.predict` | The forward pass and the top-k classes. |
| Explanation | `explainvision.explainers` | Grad-CAM family, Integrated Gradients, saliency and the optional LIME and SHAP, behind one interface. |
| Overlay | `explainvision.utils.overlay` | Colormaps, overlays and the raw grid. |
| Whole path | `explainvision.pipeline` | Runs the steps above for one image and returns an `ImageReport`. |

## Many images

| Module | What it does |
| --- | --- |
| `explainvision.batch` | Explains every image in a folder and writes a figure and a JSON summary per image. |
| `explainvision.datasets` | The CIFAR-10 test split or a local folder, as a list of evaluation images. |
| `explainvision.regions` | Ground-truth boxes for the pointing game, aligned through the model's preprocessor. |

## Scoring the explanations

| Module | What it does |
| --- | --- |
| `explainvision.metrics.deletion` | Deletion and insertion curves and their area. |
| `explainvision.metrics.randomization` | Cascading model-parameter randomization. |
| `explainvision.metrics.pointing` | The pointing game. |
| `explainvision.metrics.agreement` | How much two methods agree on one image. |
| `explainvision.metrics.concentration` | How concentrated one heatmap is. |
| `explainvision.metrics.robustness` | Max-sensitivity: how far a map moves under small input noise. |
| `explainvision.metrics.stats` | Bootstrap intervals and paired wins for run summaries. |
| `explainvision.metrics.runtime` | Wall-clock time per image and method. |
| `explainvision.evaluation` | Scores every image and summarizes the run. |
| `explainvision.runner` | One run from config to `eval/runs/<run-id>/`. |
| `explainvision.rundir` | What goes in a run directory and whether it is reportable. |
| `explainvision.report` | Markdown tables from a run's `metrics.json`. |
| `explainvision.figures` | Matplotlib figures for the comparison, the curves and the checks. |

## Front doors

| Entry point | Module |
| --- | --- |
| `explainvision` / `python -m explainvision` | `explainvision.cli` |
| `streamlit run app/streamlit_app.py` | `app/streamlit_app.py`, with its decisions in `explainvision.app_support` |
| `python eval/run_explanations.py` | `explainvision.runner` |

## Rules the layout keeps

- Every gradient method differentiates the class logit, never a softmax
  probability, so the methods explain the same quantity.
- The app page holds no logic worth testing. Anything it decides lives in
  `app_support`, which the tests import without Streamlit.
- Scripts in `eval/` parse arguments and call the package. A number in a
  run directory comes from code that the tests cover.
- No number goes in the README unless an evaluation run wrote it.
