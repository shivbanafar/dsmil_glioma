# Glioma Survival Prediction from Whole Slide Images using DSMIL

Predicting patient survival for brain tumour patients (LGG and GBM) directly from H&E whole slide images, using Dual-Stream Multiple Instance Learning (DSMIL) followed by Cox Proportional Hazards regression. Everything runs in Google Colab on publicly available TCGA data.

---

## Overview

Whole slide images (WSIs) are gigapixel images — too large to feed directly into a neural network. This project uses Multiple Instance Learning to handle that: each slide is treated as a **bag** of 256×256 pixel **patches (instances)**, and a slide-level label is learned without needing patch-level annotations.

The pipeline:

1. Fetch 50 LGG + 50 GBM diagnostic slides from TCGA via the GDC API
2. Extract patch features using a pretrained ResNet50
3. Train DSMIL (Li et al., CVPR 2021) for LGG vs GBM classification
4. Use the learned slide representations as input to a Cox Proportional Hazards model
5. Evaluate survival prediction with C-index and Kaplan-Meier curves

---

## Results

| Metric | Value |
|--------|-------|
| DSMIL Validation AUC (LGG vs GBM) | **0.9688** |
| Cox C-index (LGG survival) | **0.8678** |
| Log-rank p-value (KM separation) | **0.045** |
| Cox cohort | 46 LGG patients (11 events, 35 censored) |

---

## Repository Structure

```
CVProject/
├── CV_project.ipynb          # Main notebook — run this in Google Colab
├── clean_survival.csv        # TCGA-LGG overall survival data (OS_time, event)
├── generate_report.py        # Generates the Word report (DSMIL_Glioma_Survival_Report.docx)
├── DSMIL_Glioma_Survival_Report.docx  # Project report
├── DSMIL-WSI-Repl/
│   └── dsmil-wsi/
│       └── dsmil.py          # Original DSMIL source (Li et al.) — inlined into notebook
└── viva_notes.md             # Study notes for oral examination
```

> The CLAM_REPL and FiVE Repl folders contain separate unrelated replications and are not part of this pipeline.

---

## Notebook Walkthrough (`CV_project.ipynb`)

The notebook is self-contained and runs top-to-bottom in Colab. Each section has a verification cell to check progress before moving on.

### Cell 0 — Setup
Mounts Google Drive and installs dependencies: `openslide-python`, `lifelines`, and other requirements.

### Cell 1 — GDC Client
Downloads and installs the NCI GDC data transfer client used to download slides.

### Cell 3 — Build Balanced Manifest
Queries the GDC API programmatically to fetch 50 diagnostic slides from `TCGA-LGG` and 50 from `TCGA-GBM`, constructing a balanced 100-slide manifest (`gdc_manifest_balanced_100.txt`) and a `slide_labels` dictionary automatically. No manual portal downloads needed.

```python
GDC_API     = "https://api.gdc.cancer.gov"
N_PER_CLASS = 50   # 50 LGG + 50 GBM
```

### Cell 6 — Upload Survival CSV
Prompts for `clean_survival.csv` upload. The CSV contains:
- `submitter_id` — TCGA patient ID (e.g. `TCGA-HT-A614`)
- `OS_time` — overall survival in days
- `event` — 1 if deceased, 0 if censored

### Cell 9 — Download Slides
Runs `gdc-client` to download all 100 `.svs` slide files.

### Cell 14 — Feature Extraction
Extracts patch-level features using ResNet50 (ImageNet pretrained, final layer removed). Key design choices:
- **MAX_PATCHES = 200** per slide (higher values crashed the Colab session)
- **BATCH_SIZE = 16** — patches are streamed one batch at a time to keep RAM flat
- **Tissue masking** — HSV saturation threshold removes background; only patches with ≥50% tissue are kept
- Features saved per-slide to `Google Drive` immediately, so a session disconnect does not require re-running extraction

```python
FEAT_DIR = "/content/drive/MyDrive/bag_features"   # persists across reconnects
```

### Cell 17 — DSMIL Model
Inlines `FCLayer`, `BClassifier`, and `MILNet` verbatim from `DSMIL-WSI-Repl/dsmil-wsi/dsmil.py` (Li et al., CVPR 2021). No local import needed — works cleanly in Colab.

**How DSMIL works:**
- `FCLayer` scores each patch individually (instance classifier)
- `BClassifier` finds the highest-scoring patch, uses it as a query anchor, and computes scaled dot-product attention across all other patches to produce a single bag-level embedding `B`
- `MILNet` combines both streams with dual loss: `0.5 × bag_loss + 0.5 × max_instance_loss`

### Cell 23 — DSMIL Training
- **Split**: 80 slides train / 20 slides validation (random, stratified)
- **Optimiser**: Adam, lr=2e-4, cosine annealing over 30 epochs
- **Loss**: BCEWithLogitsLoss, balanced dataset so no class weighting needed
- Best model (highest val AUC) saved for downstream use

### Cell 26 — Extract Bag Representations
Runs the trained DSMIL in eval mode to extract the bag embedding `B` (shape `1×2048`) for each slide. These vectors are the input to the survival model.

### Cell 34 — Cox Proportional Hazards
Fits a penalised Cox model on the 46 LGG patients with survival data:
1. Standardise the 2048-d bag representations
2. PCA to 10 components (78.1% variance retained) — direct Cox on 2048 features fails to converge with n=46
3. Fit `CoxPHFitter(penalizer=0.1)` from the `lifelines` library
4. Evaluate with concordance index (C-index)

### Cell 36 — Kaplan-Meier Curves
Splits patients at the median predicted hazard score into high-risk and low-risk groups. Plots KM survival curves and runs a log-rank test.

### Cell 37 — Risk vs Actual Survival
Scatter plot of Cox predicted risk score vs actual survival time, coloured by vital status (Dead/Alive), to visually validate the direction of predictions.

---

## How to Run

1. Open `CV_project.ipynb` in **Google Colab**
2. Run **Cell 0** — mount your Drive and install deps
3. Run **Cell 1** — install gdc-client
4. Run **Cell 3** — builds manifest and slide_labels automatically
5. Run **Cell 6** — upload `clean_survival.csv`
6. Run **Cell 9** — downloads slides (~100 `.svs` files, several GB)
7. Run **Cell 14** — extract features (~3.5 hours on Colab CPU; saves to Drive)
8. Run **Cells 17–37** — DSMIL training and survival analysis

> If the Colab session disconnects after feature extraction, re-run Cells 0 and 3 only, then skip Cell 14 (it detects existing `.npy` files and skips already-processed slides). The Drive-cached features are preserved.

---

## Dependencies

All installed in Cell 0 of the notebook:

```
torch torchvision
openslide-python
lifelines
scikit-learn
pandas numpy matplotlib tqdm
```

The GDC client is installed separately in Cell 1.

---

## Data

- **Slides**: Downloaded from TCGA via the NCI GDC API. No manual download required — the notebook builds and submits the manifest automatically.
  - `TCGA-LGG`: Low Grade Glioma (Grade II/III)
  - `TCGA-GBM`: Glioblastoma Multiforme (Grade IV)
- **Survival**: `clean_survival.csv` — curated TCGA-LGG overall survival data with `OS_time` (days) and `event` (1=dead, 0=censored)

---

## Key Design Decisions

**Why two-stage (classify then Cox)?**
Training a Cox loss end-to-end through DSMIL requires enough survival events to compute meaningful gradients. With only 11 deaths in the cohort, end-to-end training is unreliable. Training DSMIL on the well-powered LGG/GBM classification task (100 slides, balanced) and reusing those representations for survival is more stable.

**Why PCA before Cox?**
With 2048 features and 46 patients (p >> n), the Cox model fails to converge without dimensionality reduction. PCA to 10 components + L2 penalisation gives a well-conditioned fit.

**Why C-index, not Pearson correlation?**
Pearson treats a censored patient (alive at day 400) the same as a patient who died at day 400, which is wrong. The C-index correctly handles censoring and is the standard evaluation metric for survival models.

---

## Limitations

- Small Cox cohort (46 patients, 11 events) — C-index estimate has high variance
- MAX_PATCHES=200 per slide is below typical WSI-MIL settings (1000–10000)
- ResNet50 (ImageNet pretrained) rather than a pathology-specific extractor
- No ABMIL baseline comparison
- GBM slides have no survival data in this pipeline (LGG-only Cox cohort)

---

## Reference

Li, B., Li, Y., and Eliceiri, K.W. (2021). **Dual-stream multiple instance learning network for whole slide image classification with self-supervised contrastive learning.** CVPR 2021.

The DSMIL model code in `DSMIL-WSI-Repl/dsmil-wsi/dsmil.py` is from their [official repository](https://github.com/binli123/dsmil-wsi).
