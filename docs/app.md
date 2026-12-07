# The Streamlit page

The page shows one image, the model's top classes and a heatmap per method,
side by side. It calls the same `explain_image` as the command line, so what
you see is what the evaluation scores.

## Start it

```bash
pip install -e ".[app]"
explainvision app            # or: streamlit run app/streamlit_app.py
explainvision app --port 8502
```

## The sidebar

- **Model**: one entry per file in `configs/`. A model that needs a local
  weight file, like the VisionClassify CIFAR-10 CNN, also asks for the
  checkpoint path.
- **Methods**: the core methods are on by default. The extra CAM variants are
  as fast as Grad-CAM. LIME and the SHAP variants are slower surrogates.
- **Target layer (CAM methods)**: every layer that still has a spatial grid.
  Attribution methods such as Integrated Gradients ignore it, and the page
  says so under their map.
- **Top-k**, **Colormap** and **Overlay opacity** change only what is drawn.
- **Outline the top of each map** draws a white edge around the highest share
  of each map's pixels (20% unless you move **Share of pixels to outline**).
  The outline marks where the map is highest. It is not a segmentation of the
  object.

## Explain an image

1. Upload a PNG, JPEG or WEBP file.
2. Pick the class to explain. The first entry is the model's top class, and
   each entry shows its probability. To explain a class outside the top-k,
   type its exact label or its index in **Or type any class by name or index**.
   A name that matches no class, or only part of one, keeps the pick and
   lists the close matches.
3. Each method gets an overlay and its raw map at the grid it was computed on.
   A method that fails shows its error and the others still run.
4. Open **How much do the methods agree?** for the rank correlation and the
   overlap of the top 10% of each pair of maps.
5. Tick **Compare the top classes with one method** to see whether a method
   changes its map when the class changes.
6. **Download figure (PNG)** saves the comparison. **Download summary (JSON)**
   saves the predictions, the methods, their timings and any errors.

## Failure gallery

The second tab shows heatmaps on test images the model got wrong. The rows come
from a manifest that `eval/build_failure_manifest.py` writes, so the set is a
sample of the model's mistakes and not a hand-picked one. If the manifest was
written for another checkpoint, the page warns that the rows may not be
failures of the loaded model.

## The footer

The last lines name the checkpoint, the config file, the preprocessing, the
target layer and the git revision. Quote them with any screenshot, because a
heatmap means little without them.
