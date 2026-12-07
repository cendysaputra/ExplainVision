# eval/

Scripts that write results. Every number the README may quote comes from one
of these, run as written, with its run directory kept.

| Script | What it writes |
| --- | --- |
| `download_cifar10.py` | The CIFAR-10 test split under `data/` (gitignored). |
| `run_explanations.py` | `runs/<run-id>/`: `config.yaml`, `metrics.json`, `eval.log`, `environment.txt`, `figures/`. |
| `build_failure_manifest.py` | `manifests/<model>_failures.json`, read by the app's gallery tab. |
| `summarize_run.py` | Nothing; prints the README results table from one run's `metrics.json`. |
| `compare_runs.py` | Nothing; prints deletion and insertion AUC per method for several runs side by side. |
| `inspect_checkpoint.py` | Nothing; prints how a weight file compares with a config. |

## A run directory

```text
runs/<run-id>/
├── config.yaml        # the resolved config, overrides included
├── metrics.json       # values, per image and mean, plus "reportable"
├── eval.log           # the console log
├── environment.txt    # Python and library versions, device, git revision
└── figures/           # deletion/insertion curves, randomization map pairs
```

`metrics.json` says `"reportable": true` only when all of these hold, and
lists every reason in `not_reportable_because` when one does not:

- the run finished,
- the git tree was clean when it started and when it ended,
- every method covered every image (curves, randomization, timing),
- the model ran with trained weights.

Deletion AUC: lower is better. Insertion AUC: higher is better. Both are for
the predicted class; on misclassified labeled images the true-class curves
are kept apart under `true_class_on_misclassified` and never averaged in.
The randomization check reports a Spearman correlation per cascade stage with
no pass threshold; the figures show the maps beside the numbers.

The pointing game needs ground-truth regions, which neither CIFAR-10 nor the
ImageNet classification split has, so it stays `not_run` unless a regions
file is given with `--regions` or `eval.regions`. That file is JSON mapping an
image id (the file name for a folder) to boxes `[x0, y0, x1, y1]` in pixels
of the original image:

```json
{"cat.jpg": [[12, 30, 140, 200]], "two_dogs.png": [[0, 0, 64, 64], [70, 10, 90, 40]]}
```

The boxes go through the model's own resize and crop, so they line up with
the heatmap. The map tested is the true class when the image is labeled and
the predicted class otherwise. Each method's score is under
`methods.<name>.pointing_game`, with the images that had no region counted
separately. `eval.pointing_tolerance` grows each region by that many pixels.

Each AUC mean comes with `deletion_auc_ci95` and `insertion_auc_ci95`: a
percentile bootstrap interval of the mean over the images (2000 resamples,
seeded by `eval.seed`). A wide interval says the image list is too short to
rank the methods. `paired_comparison` counts, for each pair of methods, on how
many images each one had the better curve.

`methods.<name>.concentration` describes how peaked the maps are: the mean
Gini coefficient (0 flat, near 1 one pixel), the mean normalized entropy (1
flat) and the mean share of the map's mass in its top 10% of pixels. A
concentrated map is easier to read, not more faithful.

`methods.<name>.max_sensitivity` is off (`null`) unless
`eval.sensitivity_images` or `--sensitivity-images` is above zero. For each of
the first N images it adds uniform noise to the model input
(`eval.sensitivity_samples` copies, half-width `eval.sensitivity_radius` times
the input's standard deviation), recomputes the map for the same class, and
keeps the worst relative change of the normalized map (Yeh et al., 2019). The
summary is the mean of those worst changes with a bootstrap interval. Lower is
steadier, not more faithful: a map that ignores the input never moves.

`method_agreement` compares the methods with each other on the same image
and the predicted class: the mean Spearman rank correlation over all pixels,
and the mean intersection over union of each map's top 10% of pixels, for
every pair. `figures/method_agreement.png` draws both as matrices. Agreement
describes the maps; two methods can agree and both be wrong.

`agreement_on_image_list` is top-1 agreement with the labels on the images
the run used. It is context for that list, not a test-set accuracy.

## Typical commands

```bash
python eval/download_cifar10.py
python eval/run_explanations.py --config configs/resnet50.yaml --num-images 20
python eval/run_explanations.py --config configs/cifar10_cnn.yaml --checkpoint checkpoints/cifar10_cnn.pt
python eval/run_explanations.py --config configs/resnet50.yaml --image-dir my_photos/
python eval/run_explanations.py --config configs/resnet50.yaml --image-dir my_photos/ --regions my_photos/boxes.json
python eval/run_explanations.py --config configs/resnet50.yaml --image-dir my_photos/ --sensitivity-images 5
python eval/summarize_run.py eval/runs/<run-id>
python eval/compare_runs.py eval/runs/<run-a> eval/runs/<run-b>
python eval/build_failure_manifest.py --checkpoint checkpoints/cifar10_cnn.pt
```

Commit a run directory only when it is reportable. Weights never go in it.
