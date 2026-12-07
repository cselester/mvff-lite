# MVFF-Lite — Lightweight Multi-View Forensic Fusion for Document Forgery Detection

Image-level **authentic (0) vs forged (1)** classification of document images on the
**AIForge-Doc-v2** dataset, combining three views:

1. **Sobel spatial-edge features** (24-D)
2. **Adaptive 8×8 block-DCT features with explicit reliability weighting** (64-D) — the proposed component
3. **MobileNetV2 visual embedding** (1280-D)

fused by a compact classifier, plus the eight ablations (A–H) needed to test whether the fusion
and the reliability weighting actually help.

> **No result in this repository is pre-filled.** Every number shown by the app or written to
> `outputs/` is produced by running the commands below on the real dataset. The synthetic images
> in `tests/` exist only to test the plumbing and their scores mean nothing.

---

## 1. Which algorithm uses which library

| View / step                     | What it computes                                                                                                                                                                                                                     | Library (exact call)                                                                                                     |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Image decoding                  | Full decode, no EXIF rotation                                                                                                                                                                                                        | **Pillow** `Image.open(...).load()`                                                                                      |
| Grayscale for handcrafted views | ITU-R 601-2 luma, uint8, **native resolution**                                                                                                                                                                                       | **Pillow** `convert("L")`                                                                                                |
| **Sobel view (24-D)**           | `Gx, Gy` 3×3 Sobel → `G = √(Gx²+Gy²)/(4√2)` ∈ [0,1] → 16-bin histogram of √G + mean, std, P25, P50, P75, P90, P99, edge density (G>0.05)                                                                                             | **OpenCV** `cv2.Sobel(ksize=3, BORDER_REFLECT_101)` + **NumPy** `histogram/percentile`                                   |
| **Block DCT (64-D)**            | 8×8 non-overlapping blocks (top-left crop to multiple of 8, no padding), level shift −128, orthonormal 2-D DCT-II, `log(1+                                                                                                           | C                                                                                                                        | )`, JPEG zig-zag order (all 64 kept)                                                                              | **SciPy** `scipy.fft.dctn(type=2, norm="ortho")` + **NumPy**                                    |
| **Reliability weighting**       | `w_b = σ_b/(σ_b+τ) · (1 − s_b)`, normalised `ŵ_b = w_b/Σw_b` (uniform 1/N fallback if Σw_b = 0); feature `f_k = Σ_b ŵ_b log(1+                                                                                                       | C_b,k                                                                                                                    | )`. τ=8, clip levels 0 and 255                                                                                    | **NumPy** (`src/features.py::reliability_weights`)                                              |
| Unweighted DCT (ablation G)     | same as above with `ŵ_b = 1/N`                                                                                                                                                                                                       | **NumPy**                                                                                                                |
| **CNN view (1280-D)**           | RGB → resize 224×224 (bilinear, antialias, aspect not preserved) → ImageNet normalisation → MobileNetV2 features → global average pool                                                                                               | **torchvision** `transforms.Resize/ToTensor/Normalize`, `models.mobilenet_v2(weights=IMAGENET1K_V1)` (ResNet18 optional) |
| **Local Sobel, v2 (18-D)**      | per 128×128 tile: gradient on text / background pixels, edge sharpness (                                                                                                                                                             | G                                                                                                                        | ÷ 3×3 contrast), background noise (std of image − median3), edge density, text fraction → odd-one-out aggregation | **OpenCV** `cv2.Sobel`, `cv2.threshold(OTSU)`, `cv2.medianBlur`, `cv2.dilate/erode` + **NumPy** |
| **Local DCT, v2 (60-D)**        | per tile: reliability-weighted log energy of AC zig-zag 1–15, near-zero fraction, JPEG 8×8 grid strength along x/y and whether the tile's grid phase differs from the page's → odd-one-out aggregation, + page misalignment fraction | **SciPy** `scipy.fft.dctn` + **NumPy**                                                                                   |
| Odd-one-out aggregation         | per feature: page median m, robust z = (x − m)/(1.4826·MAD + 0.001), keep median, max\|z\|, mean of top-3 \|z\|                                                                                                                      | **NumPy**                                                                                                                |
| Projected fusion (I–M)          | each view → Linear(·,32) → LayerNorm → ReLU, then the same head                                                                                                                                                                      | **PyTorch**                                                                                                              |
| Feature standardisation         | z-score of handcrafted features, **fitted on the training split only**, stored inside the checkpoint                                                                                                                                 | **scikit-learn** `StandardScaler`                                                                                        |
| Fusion head                     | `concat(z_cnn, z_hc)` → Linear(·,256) → ReLU → Dropout(0.2) → Linear(256,1) → 1 logit                                                                                                                                                | **PyTorch** `torch.nn`                                                                                                   |
| Training                        | AdamW, `BCEWithLogitsLoss`, early stopping on validation macro-F1                                                                                                                                                                    | **PyTorch**                                                                                                              |
| Metrics                         | accuracy, forged P/R/F1, macro-F1, ROC-AUC, confusion matrix `[authentic, forged]`                                                                                                                                                   | **scikit-learn** `metrics`                                                                                               |
| Leakage-safe split              | group-level seeded split of the official training partition                                                                                                                                                                          | **NumPy** `default_rng` + **pandas**                                                                                     |
| Robustness transforms           | JPEG Q80/50/30, down-and-restore 75%/50%, Gaussian blur 3×3 σ=0.8                                                                                                                                                                    | **Pillow** (JPEG), **OpenCV** `cv2.resize` (INTER_AREA ↓ / INTER_CUBIC ↑), `cv2.GaussianBlur`                            |
| Plots / app                     | confusion matrices, training curves, tabbed results app                                                                                                                                                                              | **matplotlib**, **Streamlit**                                                                                            |

The reliability weighting is a **hypothesis** (flat blocks carry little AC information; clipped
pixels destroy quantisation traces). Experiment **G vs H** is the test of whether it helps.

## 2. Experiments

| ID  | Views                                    | Purpose                 | Run folder                           |
| --- | ---------------------------------------- | ----------------------- | ------------------------------------ |
| A   | MobileNetV2                              | learned visual baseline | `outputs/A_cnn_only`                 |
| B   | Sobel                                    | edge baseline           | `outputs/B_sobel_only`               |
| C   | weighted DCT                             | frequency baseline      | `outputs/C_dct_only`                 |
| D   | Sobel + weighted DCT                     | handcrafted fusion      | `outputs/D_sobel_dct`                |
| E   | MobileNetV2 + Sobel                      | edge/CNN fusion         | `outputs/E_cnn_sobel`                |
| F   | MobileNetV2 + weighted DCT               | DCT/CNN fusion          | `outputs/F_cnn_dct`                  |
| G   | MobileNetV2 + Sobel + **unweighted** DCT | weighting ablation      | `outputs/G_cnn_sobel_dct_unweighted` |
| H   | MobileNetV2 + Sobel + **weighted** DCT   | **full MVFF-Lite**      | `outputs/H_mvff_lite_full`           |

**v2 — local views for manual edits (I–M).** A manual forgery (changed name, marks, amount) is a
small region that disagrees with the rest of its own page, so averaging over the whole page hides
it. v2 computes each handcrafted view per 128×128 tile and keeps how far the most unusual tiles
are from the page median. It also adds JPEG-grid alignment (a region pasted from another JPEG
usually sits on a shifted 8×8 grid), and projects every view to the same size before fusion.

| ID  | Views                                                         | Purpose                   | Run folder                          |
| --- | ------------------------------------------------------------- | ------------------------- | ----------------------------------- |
| I   | local DCT (weighted)                                          | local frequency baseline  | `outputs/I_local_dct`               |
| J   | local Sobel                                                   | local edge baseline       | `outputs/J_local_sobel`             |
| K   | global + local Sobel and DCT, projected fusion                | handcrafted v2, no CNN    | `outputs/K_local_handcrafted`       |
| L   | CNN + global + local Sobel and weighted DCT, projected fusion | **MVFF-Lite v2**          | `outputs/L_mvff_lite_v2`            |
| M   | as L, all DCT unweighted                                      | weighting ablation for v2 | `outputs/M_mvff_lite_v2_unweighted` |

Compare L with H (does the local view help?), K with D, and L with M (does the weighting help?).
Not implemented yet: double-compression histograms, chroma DCT, paste-seam line detection,
native-resolution / noise-residual CNN input.

All variants share the same split, seed, head, optimiser, epochs, early-stopping rule and threshold rule.
**Default protocol:** the MobileNetV2 backbone is frozen (ImageNet weights); embeddings are computed
once and cached, and only the fusion head is trained. This makes all eight runs fast on a 4 GB GPU.
`--finetune` (or `configs/finetune.yaml`) trains the backbone end-to-end instead.

## 3. Setup (Windows 11, PowerShell)

```powershell
cd D:\Codebase\mvff_lite
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 1) PyTorch with CUDA: take the exact command for your driver from https://pytorch.org/get-started/locally/
#    (Windows / Pip / Python / a CUDA 12.x build), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# 2) everything else
pip install -r requirements.txt
# 3) verify (GPU is used only if "Available: True")
.\scripts\check_environment.ps1
```

The first CNN run downloads the MobileNetV2 ImageNet weights once (internet needed) into the
torch cache. If CUDA is unavailable, everything runs on CPU (slower).

## 4. Dataset

The Git/Hugging Face clone of AIForge-Doc-v2 may contain **only forged images, masks and metadata**.
Download the **full paired package** linked in the dataset README
(`https://drive.google.com/file/d/14rUt2SIOHSSEW_gYeywIaXtRTaYcwr4T/view`) and extract it so that:

```
AIForge-Doc-v2/
├── TrainingSet/{images, masks, authentic}/
├── TestingSet/{images, masks, authentic}/
└── source_mapping.csv   (if provided)
```

`src.prepare_aiforge` refuses to run without the `authentic/` folders — it never relabels or
synthesises images. Pairs are matched by identical filename stem, then every file is fully
decoded and checked. It reports: counts per split/class, missing counterparts and masks,
ambiguous stems, duplicates, unreadable files, unsupported files, dimension mismatches,
byte-identical pairs, file format per class, and train/val/test leakage.

**Grouping:** pair → merged with any pair sharing a byte-identical image → optionally merged by
source document using `source_mapping.csv` (`--id-column <image name col> --group-column <source col>`;
the report lists that file's columns). Groups spanning official train and test stop strict mode;
`--cross-split drop_from_train` removes the **training-side** members only. The official test
split is never altered. Validation = 15% of training rows by default (`--val-fraction`), whole groups only.

## 5. Running everything (exact commands)

One shot:

```powershell
.\scripts\run_all.ps1 -Source ".\AIForge-Doc-v2" -Epochs 20 -BatchSize 8 -Seed 42
streamlit run app.py -- --data data --outputs outputs
```

Adding the v2 experiments to an existing A–H run (no need to retrain A–H):

```powershell
python -m src.train --data data --output outputs --experiment v2 --batch-size 8 --epochs 20 --seed 42 --workers 2
python -m src.evaluate --data data --runs outputs --workers 2
python -m src.evaluate --data data --runs outputs --split robustness --workers 2
```

`--experiment` accepts `all` (A–M), `v1` (A–H), `v2` (I–M) or a list such as `H,L,M`.

Step by step:

```powershell
python -m src.prepare_aiforge --source ".\AIForge-Doc-v2" --output data            # strict (default)
python -m src.prepare_aiforge --source ".\AIForge-Doc-v2" --output data --mode diagnostic   # exclude + list invalid pairs

python -m src.train --data data --output outputs --experiment all --backbone mobilenet_v2 --batch-size 8 --epochs 20 --seed 42
python -m src.train --data data --output outputs --experiment H            # one experiment
python -m src.train --config configs/finetune.yaml --data data --output outputs_ft   # optional end-to-end fine-tuning

python -m src.evaluate --data data --runs outputs                          # all runs, official test split
python -m src.evaluate --data data --checkpoint outputs/H_mvff_lite_full/best_model.pt

python -m src.make_robustness_suite --data data
python -m src.evaluate --data data --runs outputs --split robustness

python -m src.predict --checkpoint outputs/H_mvff_lite_full/best_model.pt --image "path\to\document.png"
python -m src.predict --runs outputs --image "path\to\document.png"        # all algorithms at once
```

Out of GPU memory → `--batch-size 4` (or 2). Extra seeds for mean ± std:
`--seed 1 --output outputs_seed1`, etc.

## 6. The app (tabs)

`streamlit run app.py -- --data data --outputs outputs`

| Tab                         | Shows (all read from your run outputs)                                                                                                                                                                                        |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Overview & comparison       | dataset verification status/counts/warnings, A–H table on the official test split, bar chart, H−G weighting delta                                                                                                             |
| CNN (A), Sobel (B), DCT (C) | libraries + formula, test metrics, confusion matrix, training curves, per-image predictions                                                                                                                                   |
| Partial fusions (D–G)       | same, for each partial fusion                                                                                                                                                                                                 |
| Local views v2 (I–M)        | same, for the tile-level experiments, plus the L − M weighting delta in the overview                                                                                                                                          |
| MVFF-Lite full (H)          | same, for the proposed method                                                                                                                                                                                                 |
| Robustness                  | experiment × transform table (clean row included) and chart, choice of metric                                                                                                                                                 |
| See the views               | for any real test image: input, Sobel magnitude map, DCT reliability map per 8×8 block, CNN input, **local anomaly maps (which tiles differ most from the page, and where the JPEG grid is misaligned)**, raw feature vectors |
| Test an image               | pick a real test image (ground truth shown) or upload one; runs **every** trained algorithm and shows probability, prediction, correctness and per-stage timing                                                               |

## 7. Outputs

```
data/manifest.csv, dataset_report.json/.txt, cache/ (features, embeddings), robustness/
outputs/<run>/best_model.pt, history.csv, config.json, train.log
outputs/<run>/eval_test/metrics.json, metrics.csv, predictions.csv, summary.txt, confusion_matrix.png
outputs/<run>/eval_robustness/... (one confusion matrix per transform)
outputs/comparison_test.csv/.json, comparison_robustness.csv/.json
```

`config.json` records every argument, the DCT configuration, package versions, device, class
counts, manifest SHA-1, parameter count and timings. The checkpoint stores the backbone weights,
the train-fitted scaler and the decision threshold, so inference reproduces training preprocessing.

## 8. Verification status

| Item                                                                              | Status                                                                                                                                                                                |
| --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| All modules implemented                                                           | yes                                                                                                                                                                                   |
| Unit tests (features, pairing, leakage, model shapes, metrics edge cases)         | `pytest -q` → 54 passed, 1 skipped (CUDA test; no GPU in the build environment)                                                                                                       |
| End-to-end plumbing (prepare → train A–H → evaluate → robustness → predict → app) | run on a synthetic fixture on CPU                                                                                                                                                     |
| Fine-tuning path                                                                  | ran 1 epoch on the fixture                                                                                                                                                            |
| v2 local features                                                                 | unit-tested (sizes, finite on blank/black/noise/tiny images, determinism; a JPEG patch pasted on a shifted grid raises the misalignment map); A–M pipeline and app run on the fixture |
| Real AIForge-Doc v2, A–H                                                          | trained and evaluated by the user (results in `outputs/`)                                                                                                                             |
| Real data, I–M                                                                    | not yet run                                                                                                                                                                           |
| CUDA execution                                                                    | not yet verified (run `pytest -q` on the RTX 3050 machine)                                                                                                                            |

## 9. Limitations

- AIForge-Doc-v2 contains only AI-generated (GPT-Image-2 inpainting) forgeries. The target use case,
  manual edits to real documents (marksheets, certificates, statements, passports), is NOT
  evaluated by it. Manually forged datasets (e.g. Find it again!, RTM, SIDTD) are needed for that claim.
- Printed-and-rescanned forgeries lose most digital traces; they need separate evaluation.
- Models can learn dataset artefacts (file format, compression, source). The verifier warns if
  authentic and forged files use different formats; the robustness suite re-encodes both classes identically.
- Authentic/forged pairs are highly correlated; source leakage is a real risk unless `source_mapping.csv` grouping is applied.
- Global features and 224×224 resizing can miss small edits.
- DCT reliability weighting is a hypothesis until G vs H (over several seeds) supports it.
- Image-level classification does not localise the edited region; masks are not used as inputs.
- A prediction is decision support, not a forensic verdict.

## 10. License and citation

AIForge-Doc-v2 is distributed under **CC BY-NC-SA 4.0** (non-commercial, share-alike, attribution).
Do not commit the dataset to Git. Cite the dataset exactly as instructed in its own README.
MobileNetV2 ImageNet weights come from torchvision.
#   m v f f - l i t e  
 