# Explanation methods

Every method returns one single-channel map for one class of one image,
behind the same interface: `build_explainer(name).explain(model, batch,
class_index, layer)`. The raw map is kept at its native size next to the
upsampled heatmap, because a 7x7 Grad-CAM upsampled to 224x224 still only
knows 49 locations.

All gradient-based methods differentiate the **class logit**, not the softmax
probability (`score: logit` in every config). Softmax gradients shrink on
confident predictions and would make a sure prediction look unexplained.

## Core methods (on by default)

| Name | Method | Reads | Cost per image | Notes |
| --- | --- | --- | --- | --- |
| `gradcam` | Grad-CAM (Selvaraju et al., 2017) | target-layer activations and the gradient of the logit | one forward and one backward pass | Channel weights are the gradient averaged over the grid; ReLU on the weighted sum. A from-scratch version in `explainers/reference.py` checks the library. |
| `gradcampp` | Grad-CAM++ (Chattopadhay et al., 2018) | same as Grad-CAM | same as Grad-CAM | Higher-order gradient terms weight locations, which helps when several instances of a class appear. |
| `scorecam` | Score-CAM (Wang et al., 2020) | target-layer activations, no gradient | one forward pass per channel of the layer, batched by `scorecam_batch_size` | Each upsampled channel masks the input and the logit of the masked image is its weight. Slow on wide layers (2048 channels in ResNet-50 `layer4`). |
| `integrated_gradients` | Integrated Gradients (Sundararajan et al., 2017) | input pixels | `ig_steps` forward and backward passes | Baseline is `zeros` (the dataset mean after normalization) or `blur`. The convergence delta is kept in the notes. The target layer does not apply. |
| `saliency` | Saliency, the vanilla gradient (Simonyan et al., 2014) | input pixels | one backward pass | The maximum absolute gradient over the colour channels. Noisy, and a useful floor for the comparison. |

## Extra CAM variants (off by default)

These come from pytorch-grad-cam and cost about the same as Grad-CAM. Turn one
on with `methods:` in a config, `--methods` on the command line, or the
sidebar of the page.

| Name | Method | What differs from Grad-CAM |
| --- | --- | --- |
| `xgradcam` | XGrad-CAM (Fu et al., 2020) | Gradients are weighted by the normalized activations before averaging. |
| `hirescam` | HiResCAM (Draelos and Carin, 2020) | Element-wise gradient times activation, with no averaging over the grid. |
| `layercam` | LayerCAM (Jiang et al., 2021) | Positive gradients weight each location separately; meant to work on shallower layers too. |
| `eigencam` | Eigen-CAM (Muhammad and Yeasin, 2020) | The first principal component of the activations. It uses no class score, so the map is **the same for every class**; the notes and the page say so. |

## Slower surrogates (off by default)

| Name | Method | Regions | Notes |
| --- | --- | --- | --- |
| `lime` | LIME (Ribeiro et al., 2016) | an `lime_grid` x `lime_grid` grid of square cells | `lime_samples` perturbed images, seeded by `seed`. Only positive cell weights are drawn; the total negative weight is kept in the notes. |
| `kernel_shap` | KernelSHAP (Lundberg and Lee, 2017) | the same grid | Same sampling budget and seed as LIME. |
| `gradient_shap` | GradientSHAP (Captum) | input pixels | Expected gradients over a zero image and a blurred copy, `shap_samples` noisy samples. |

## Choosing the target layer

CAM methods need a layer whose output is a 4-dimensional feature map. Each
config names a default (`layer4` for ResNet-50, `features.8` for
EfficientNet-B0). `explainvision layers --config <file>` lists every layer that
qualifies, with its output shape. A layer with no spatial grid, such as the
classifier, is refused with a message that names it.

## What a heatmap does not tell you

A heatmap says where the class score was sensitive for this model and this
image under this method. It does not say the model is right, that the
highlighted object caused the label, or that another method would agree.
The evaluation harness measures two separate things: whether removing the
highlighted pixels lowers the score (deletion and insertion), and whether the
map changes when the weights are destroyed (the randomization check). A method
can pass one and fail the other. Max-sensitivity, when a run turns it on, adds
a third: how far the map moves under small input noise. A steady map is not a
faithful one, so it never ranks methods alone. See [PLAN.md](../PLAN.md#evaluation-plan).
