# Background Bias in Image Classification

CSCI 494: Deep Learning · Amina Abdikalyk, Islam Sanatbek, Tomiris Rakymbay, Assylkhan Tleubayev

Does a breed classifier look at the animal, or does it use the background as a shortcut?
And does random background replacement during training reduce that dependence?

- Data: Oxford-IIIT Pet (37 breeds, trimap masks); backgrounds from Places365 (val, 256px).
- Models: HOG + linear SVM · ResNet-18 A (original images) · ResNet-18 B (50% random background swap).
- Test conditions: original · background-swapped · foreground-only (+ background-only as a diagnostic).

Full plan, decisions and schedule: [`PLAN.md`](PLAN.md).

## Running

Everything runs in **Google Colab** (Runtime → T4 GPU). Each notebook clones this repo, mounts Drive and
caches dataset archives in `MyDrive/bgbias/data/`.

| Notebook | What it does |
|---|---|
| [`00_setup`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/00_setup.ipynb) | Environment check, dataset download + Drive cache |
| [`01_data`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/01_data.ipynb) | Splits, mask audit, background pools, fixed val/test backgrounds, example gallery, DataLoader smoke test |
| [`02_hog_svm`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/02_hog_svm.ipynb) | HOG + linear SVM baseline, C chosen on validation |
| [`03_train_resnet`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/03_train_resnet.ipynb) | Train ResNet-18 A, B and the p ablation (0.25, 1.0), seeds 0–2 (resumable, checkpoints on Drive) |
| [`03b_train_methods`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/03b_train_methods.ipynb) | ResNet-18 with other background strategies: gray background, blurred background, CutMix |
| [`03c_train_convnext_swin`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/03c_train_convnext_swin.ipynb) | ConvNeXt-Tiny and Swin-T, A and B |
| [`03d_train_resnet50_scratch`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/03d_train_resnet50_scratch.ipynb) | ResNet-50 and ResNet-18 from scratch, A and B |
| [`03e_train_rrr`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/03e_train_rrr.ipynb) | ResNet-18 with a saliency penalty on the background (right for the right reasons), λ = 1 and 10 |
| [`04_evaluate`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/04_evaluate.ipynb) | All models × all conditions → predictions, metrics, main table (test) |
| [`04b_external_stanford_dogs`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/04b_external_stanford_dogs.ipynb) | External test on real Stanford Dogs photos (21 shared breeds), full image vs dog crop |
| [`05_analysis`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/05_analysis.ipynb) | Report figures, bootstrap CI, per-breed gaps, flip examples, Grad-CAM, architecture and method comparison |
| [`05b_probing`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/05b_probing.ipynb) | Linear probe: how well the background scene can be decoded from each model's features |
| [`06_demo`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/06_demo.ipynb) | Gradio demo: upload a pet photo, swap the background, compare A and B |
| [`07_case_waterbirds`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/07_case_waterbirds.ipynb) | Case study: our background swap on the Waterbirds shortcut benchmark (worst-group accuracy) |
| [`08_attribution`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/08_attribution.ipynb) | Interpretability: how much of each decision comes from the pet vs the background (region Shapley for all models, Integrated Gradients for ResNet-18) |
| [`09_mask_robustness`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/09_mask_robustness.ipynb) | Paper, stage 1: model B trained with automatic (DeepLabV3), dilated, eroded and box masks instead of human trimaps; test unchanged |
| [`10_cue_or_distractor`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/10_cue_or_distractor.ipynb) | Paper: a controlled background cue of strength ρ (breed-specific home scenes) to validate the cue-vs-distractor diagnostic; Grad-CAM for comparison |
| [`11_donor_swap`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/11_donor_swap.ipynb) | G02 feedback: donor-background test; the probe prediction for EfficientNet-B0, multi-background with paste-back and occlusion vs Grad-CAM run from `tools/run_g02_colab.py` (results in `results/g02/`, report section 7) |
| [`12_feedback`](https://colab.research.google.com/github/mundmina/dl_project/blob/main/notebooks/12_feedback.ipynb) | Optional extension of the G02 experiments (not run yet): prospective probe test on MobileNetV3, DenseNet-121, ViT-B/16, paste-back variants with inpainting and low-res background, patch restoration test. Then `python tools/make_feedback_tables.py` |

Notebooks 03–05 push their small outputs (histories, predictions, tables, figures) to this repo at the end;
this needs a Colab secret `GITHUB_TOKEN` (fine-grained, Contents read/write on this repo).

## Layout

```
src/bgbias/      code (notebooks only call it)
  data_setup.py  download + Drive cache
  splits.py      stratified train/val split, official test, image/mask audit
  backgrounds.py Places365 pools (disjoint scene categories) and fixed eval manifests
  compose.py     trimap -> soft alpha, background swap, neutral / background-only variants
  datasets.py    PyTorch Dataset for all test conditions + random swap for training
  project.py     loads splits/manifests/pools, builds datasets
  models.py      ResNet-18 with a 37-class head
  train.py       training loop: AMP, cosine LR, best/last checkpoints, resume
  hog_svm.py     HOG features + linear SVM
  evaluate.py    predictions per condition, accuracy / macro F1 / gaps / flip rate, seed aggregation
  analysis.py    bootstrap CI for gap difference, per-breed gaps, flip examples
  gradcam.py     Grad-CAM and the share of CAM mass on the pet
  github_sync.py copy results from Drive into the repo and push from Colab
configs/         resnet_A / resnet_B / resnet_p025 / resnet_p100 (identical except p_swap)
notebooks/       Colab notebooks
splits/          train/val/test CSV (generated by 01_data, committed)
manifests/       background pools and fixed val/test backgrounds (committed)
results/         metrics and audits (small files, committed)
report/          report and figures
```

Large files (datasets, checkpoints) live on Google Drive, not in git.
