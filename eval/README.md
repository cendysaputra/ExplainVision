# eval/

Scripts that write results. Every number the README may quote comes from one
of these, run as written, with its run directory kept.

| Script | What it writes |
| --- | --- |
| `download_cifar10.py` | The CIFAR-10 test split under `data/` (gitignored). |
| `run_explanations.py` | `runs/<run-id>/`: `config.yaml`, `metrics.json`, `eval.log`, `environment.txt`, `figures/`. |
| `build_failure_manifest.py` | `manifests/<model>_failures.json`, read by the app's gallery tab. |
| `summarize_run.py` | Nothing; prints the README results table from one run's `metrics.json`. |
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
no pass threshold; the figures show the maps beside the numbers. The
pointing game stays `not_run` because neither CIFAR-10 nor the ImageNet
classification split has ground-truth regions.

`agreement_on_image_list` is top-1 agreement with the labels on the images
the run used. It is context for that list, not a test-set accuracy.

## Typical commands

```bash
python eval/download_cifar10.py
python eval/run_explanations.py --config configs/resnet50.yaml --num-images 20
python eval/run_explanations.py --config configs/cifar10_cnn.yaml --checkpoint checkpoints/cifar10_cnn.pt
python eval/run_explanations.py --config configs/resnet50.yaml --image-dir my_photos/
python eval/build_failure_manifest.py --checkpoint checkpoints/cifar10_cnn.pt
```

Commit a run directory only when it is reportable. Weights never go in it.
