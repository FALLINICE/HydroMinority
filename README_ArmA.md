# HydroMinority — Arm A: Original-image baseline

**Checkpoint:** 29 December 2026  
**Status:** Classification and background-probe experiments complete; detection pending.  
**Environment:** Windows, PowerShell, project root `C:\HydroMinority`, Python virtual environment `venv`, NVIDIA T1000 (8 GB VRAM).

This README is a research handover and reproducibility record. Read it before revisiting Arm A after completing Arms B and C. It describes the baseline actually established, not the final conclusions of the entire project.

## 1. Research objective

Investigate background-associated bias and minority-class performance in hydroponic leaf classification and detection. The task uses three crops (Bayam, Pakcoy and Selada), each with Healthy and Diseased labels. The primary task is six-class prediction; binary condition and crop-wise metrics are secondary diagnostics.

| Arm | Intervention | Status at this checkpoint |
|---|---|---|
| A | Original images, no background replacement | Classification and background probes complete; detection pending |
| B | Leaf segmentation and constant neutral background | Planned; not evaluated |
| C | Training-only replacement of plain backgrounds with natural backgrounds/textures | Planned; not evaluated |

Use the natural-background test subset as the primary classification endpoint, with all-image and plain-background results as secondary endpoints. Keep the same split manifests, class definitions and evaluation rules across arms. For Arm B, evaluate the transformed images using the **original** background flag for subgroup membership; also consider a common original-image test evaluation to distinguish intervention-specific performance from generalization. For Arm C, keep validation and test images unchanged. Never source replacement backgrounds from validation/test data. These are prospective comparison rules, not completed experiments.

## 2. Dataset preparation and leakage control

- Original dataset: approximately 5,670 images; cleaned/deduplicated dataset: 1,780 images.
- Near-duplicate grouping: 1,395 groups, using similarity thresholds 0.92 (natural) and 0.95 (plain), as recorded in the earlier preprocessing transcript. Groups are not guaranteed to be independent biological specimens.
- Group-stratified splits preserve crop-condition class and background flag; whole near-duplicate groups stay in one split.
- Additional cross-split similarity purge at threshold 0.90 removed approximately 96–116 validation/test images per seed, leaving training intact. This reduces leakage risk but is not proof that every possible duplicate was removed.
- Five fixed split/training seeds: 42, 43, 44, 45, 46. Do not regenerate these for arm comparisons.
- `plain_bg=0` identifies natural-background images; `plain_bg=1` identifies plain-background images.
- Dataset-level observations: 94.7% of plain-background images were Healthy; 80.9% of Bayam-Healthy images had plain backgrounds versus 1.9% of Bayam-Diseased images. These refer to the earlier cleaned-dataset analysis, not the purged test subsets.

### Data inputs (actual paths used by training scripts)

```text
data/
├── raw/roboflow_export/                 # original image files
└── processed/
    ├── clean/unique_all.coco.json       # cleaned COCO annotations
    └── splits/split_seed{42..46}.csv    # fixed split manifests
results/near_dupes/
├── near_groups.csv
└── features.npz
```

Preserve the original raw files, cleaned COCO annotations, grouping records, split manifests and purge audits. Earlier scripts use `data/`, not `datasets/`; do not rename the data directory merely to match a proposed scripts layout.

### Split sizes

| Seed | Train | Validation | Test | Natural test | Plain test |
|---|---:|---:|---:|---:|---:|
| 42 | 1270 | 202 | 212 | 168 | 44 |
| 43 | 1271 | 197 | 212 | 168 | 44 |
| 44 | 1270 | 205 | 206 | 159 | 47 |
| 45 | 1271 | 202 | 200 | 164 | 36 |
| 46 | 1270 | 194 | 200 | 161 | 39 |

The classification label of an image is its majority annotated box class; ties use COCO annotation order. Five mixed-label images were reported in seed 42. Preserve `mixed_labels.json` for each run. Detection will instead use individual object annotations.

Seed 42 training class counts: Bayam-Diseased 149; Bayam-Healthy 246; Pakcoy-Diseased 187; Pakcoy-Healthy 185; Selada-Diseased 348; Selada-Healthy 155.

## 3. Preprocessing incident and resolution

The background baseline initially failed a COCO/image dimension assertion. A read-only audit of all 1,780 images found 1,778 matching dimensions and two EXIF orientation-6 images:

| Image | Raw width × height | COCO / corrected width × height |
|---|---|---|
| `19_jpg.rf.9GxRtsIND52BkGhH10QJ.jpg` | 4032 × 3024 | 3024 × 4032 |
| `15_jpg.rf.OgS3ODbxZaNC79Qa7JQT.jpg` | 640 × 480 | 480 × 640 |

`ImageOps.exif_transpose` before RGB conversion resolved the mismatches and reduced out-of-bounds boxes from one to zero per affected image. The corrected overlays were visually reviewed. No raw images or annotation coordinates were changed and neither image was deliberately removed.

**Important reproducibility exception:** Seed 42 classifiers were retained from before the EXIF correction; seeds 43–46 were run after the intended loader update. The background probes used corrected loading. The original seed 42 results were retained to avoid five additional training runs. Record this discrepancy when publishing; the two dimension mismatches represent 0.112% of the cleaned dataset, but that does not establish the effect size on model results. Other EXIF transformations can preserve dimensions, so the dimension audit alone is not a complete orientation audit. If strict cross-arm preprocessing consistency is required, verify the actual loaders and rerun seed 42 in a separate output directory before final analysis. Do not overwrite the historical run.

Audit artifacts: `results/analysis/coco_dimension_audit.csv`, `results/analysis/bbox_alignment/` (overlay PNGs and `alignment_report.csv`).

## 4. Arm A classification protocol

25/25 runs completed: five architectures × five seeds.

| Architecture | Script identifier | Parameters (six-class head) |
|---|---|---:|
| ResNet-50 | `resnet50` | 23,520,326 |
| EfficientNet-B0 | `efficientnet_b0` | 4,015,234 |
| ConvNeXt-Tiny | `convnext_tiny` | 27,824,742 |
| ViT-B/16 | `vit_b_16` | 85,803,270 |
| Swin-Tiny | `swin_t` | 27,523,968 |

Training settings (from classifier source and run records): Torchvision pretrained models with replacement six-class heads; full-scene resize to 224 × 224; training-only random horizontal flip and color jitter (0.2 brightness/contrast/saturation); ImageNet normalization; cross-entropy loss; AdamW, learning rate 1e-4, weight decay 1e-4; cosine annealing; batch size 16; up to 40 epochs; early stopping patience 10. Best checkpoint chosen by validation natural-background macro-F1, then evaluated on the held-out test set. No class-weighted loss or resampling was part of this baseline. Consult each run's `config.json` for actual arguments and pretrained-weight identifier.

FP16 AMP caused non-finite training loss earlier. Final classifier runs used FP32 with gradient-norm clipping at 1.0. Non-finite checks were added. Do not silently change precision or optimization settings for a controlled arm comparison. Sklearn deprecation warnings during training/background probes were non-fatal; record the actual installed versions before reproducing.

### Metric definitions

- `img_macro_f1`: unweighted mean of class F1 for classes with positive ground-truth support in that subset.
- `macro_f1_fixed_six`: mean across all six classes, with zero for absent classes. This is a distinct measure and should not be conflated with present-class macro-F1.
- `cond_macro_f1`: binary Healthy/Diseased F1 after mapping the six-class predictions to condition; no separately trained binary model.
- `per_crop_condition`: binary condition F1 on examples of a given true crop; wrong-crop predictions are encoded as errors even if their condition agrees. The implementation averages over the two condition labels, so an absent condition can lower this score; it is not the same as averaging the two six-class F1 scores.
- Report five-seed mean ± sample SD (`ddof=1`). Paired differences compare models within the same seed. Repeated splits can overlap; SD is descriptive, not a confidence interval or evidence of significance.

## 5. Classification results (full eligible classification test sets)

All values in the next tables are percentages, mean ± sample SD, across five seeds. Source: `results/analysis/armA/classification/aggregate.csv` as supplied at the checkpoint.

| Model | Natural accuracy | Natural macro-F1 (primary) | All accuracy | All macro-F1 | Plain accuracy | Plain macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 81.68 ± 2.86 | 82.92 ± 5.50 | 85.34 ± 2.01 | 85.33 ± 2.08 | 99.49 ± 1.15 | 96.00 ± 8.94 |
| EfficientNet-B0 | 80.28 ± 2.68 | 81.74 ± 4.19 | 83.88 ± 2.40 | 83.63 ± 3.09 | 97.96 ± 2.15 | 87.58 ± 11.36 |
| ResNet-50 | 79.28 ± 2.21 | 80.78 ± 3.43 | 83.10 ± 2.03 | 82.68 ± 2.68 | 98.11 ± 1.94 | 86.52 ± 12.36 |
| Swin-Tiny | 81.52 ± 3.19 | **83.92 ± 3.36** | 84.70 ± 1.85 | 84.60 ± 1.89 | 97.18 ± 3.88 | 84.37 ± 21.48 |
| ViT-B/16 | 79.02 ± 1.58 | 78.48 ± 2.20 | 82.30 ± 1.97 | 81.21 ± 2.16 | 95.06 ± 3.63 | 81.06 ± 16.81 |

| Model | Validation natural F1 | Natural binary condition F1 | Plain fixed-six F1 | Plain − natural accuracy (pp) |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 87.53 ± 2.83 | 98.01 ± 0.65 | 79.33 ± 7.23 | 17.81 ± 3.02 |
| EfficientNet-B0 | 83.74 ± 1.30 | 96.09 ± 1.39 | 72.26 ± 8.03 | 17.69 ± 3.27 |
| ResNet-50 | 84.20 ± 3.09 | 94.22 ± 1.17 | 72.10 ± 15.65 | 18.83 ± 2.76 |
| Swin-Tiny | 85.38 ± 3.25 | 97.05 ± 2.11 | 69.08 ± 14.65 | 15.66 ± 6.76 |
| ViT-B/16 | 80.80 ± 1.32 | 95.60 ± 1.63 | 66.41 ± 9.91 | 16.05 ± 2.85 |

### Natural-background per-class F1 (mean %)

| Model | Bayam-D | Bayam-H | Pakcoy-D | Pakcoy-H | Selada-D | Selada-H |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 67.03 | 93.50 | 67.87 | 96.53 | 85.90 | 86.67 |
| EfficientNet-B0 | 69.35 | 90.36 | 63.11 | 91.86 | 84.81 | 90.95 |
| ResNet-50 | 68.00 | 94.50 | 63.28 | 92.91 | 83.40 | 82.60 |
| Swin-Tiny | 68.66 | 96.44 | 64.37 | 92.70 | 86.30 | 95.06 |
| ViT-B/16 | 69.29 | 89.26 | 64.35 | 90.01 | 83.50 | 74.46 |

Natural-background Bayam-Diseased and Pakcoy-Diseased are consistently difficult. Mean binary condition F1 is much higher than six-class F1, suggesting crop misidentification is an important error source; confirm via saved confusion matrices. Do not infer the cause of disease-class errors without further analysis.

| Class | Average natural test support | Average plain test support |
|---|---:|---:|
| Bayam-Diseased | 27.8 | 0.6 |
| Bayam-Healthy | 8.8 | 25.8 |
| Pakcoy-Diseased | 29.2 | 0.6 |
| Pakcoy-Healthy | 28.6 | 6.4 |
| Selada-Diseased | 62.2 | 2.0 |
| Selada-Healthy | 7.4 | 6.6 |

Plain test images are approximately 92.4% Healthy across repeated evaluations. Bayam-Diseased is present in only two plain test seeds and Pakcoy-Diseased in three. Report class support and fixed-six F1 alongside present-class macro-F1; near-perfect plain accuracy does not imply reliable disease recognition.

### Training cost and model selection

| Model | Mean epochs | Mean recorded epoch time total (min/run) |
|---|---:|---:|
| ConvNeXt-Tiny | 26.0 | 47.34 |
| EfficientNet-B0 | 22.0 | 6.62 |
| ResNet-50 | 18.0 | 9.89 |
| Swin-Tiny | 20.2 | 14.19 |
| ViT-B/16 | 20.4 | 37.63 |

Total: 533 epochs, approximately 9.64 hours of recorded epoch time (includes validation within epoch timing, excludes other overhead). Swin-Tiny has the highest natural test F1; ConvNeXt-Tiny leads validation and all-image F1; EfficientNet-B0 offers the lowest training cost. Swin minus ConvNeXt natural F1 is +1.01 ± 7.45 percentage points (paired), so no claim of statistically significant superiority is justified. Retain all five models across interventions if feasible; finalize any reduced architecture set before viewing intervention test results.

## 6. Background-only probe and matched comparisons

Five background probes and five matched comparisons completed. The aggregation script was run successfully according to the project owner; its final full-precision output was not provided at this checkpoint.

### Method

Mask all annotated bounding boxes, expanded by 5% of their width/height, and extract normalized RGB histograms from the remaining pixels (16 bins per channel, 48 features). Require at least 64 usable pixels. Fit StandardScaler and logistic regression (`C=1`, max_iter=2000) on eligible training images only. No box size, box count or mask area is passed as a model feature. Compare against global training majority and background-specific training majority (conditioned on plain/natural flag). Compare neural predictions on exactly the same eligible test filenames and verify labels/background flags agree. No test-label fitting.

The probe observes pixels outside boxes, not a guaranteed pure-background segmentation: residual leaf/foreground pixels, crop context, acquisition conditions and lighting may contribute. Its performance establishes predictive information in the retained region, not causal reliance by the neural networks.

### Coverage

| Seed | All test | Eligible test | Eligible natural | Eligible plain |
|---|---:|---:|---:|---:|
| 42 | 212 | 185 | 142 | 43 |
| 43 | 212 | 194 | 150 | 44 |
| 44 | 206 | 192 | 145 | 47 |
| 45 | 200 | 184 | 148 | 36 |
| 46 | 200 | 186 | 147 | 39 |
| Total | 1030 | 941 | 732 | 209 |

Coverage: 91.36% overall, 89.27% natural (732/820), 99.52% plain (209/210). Counts represent repeated image evaluations, not unique images. Exclusions apply only to the probe comparison, not the normal classifier tests; eligibility may introduce selection bias.

### Matched results

Mean ± sample SD (%), recomputed from the rounded terminal outputs of all five seeds. For publication, replace these with the full-precision values in `aggregate_matched_comparison.csv`.

| Model | All accuracy | All F1 | Natural accuracy | Natural F1 | Plain accuracy | Plain F1 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 83.00 ± 2.07 | 82.46 ± 2.97 | 78.71 ± 2.25 | 80.30 ± 3.84 | 98.11 ± 1.94 | 86.52 ± 12.36 |
| EfficientNet-B0 | 83.43 ± 2.27 | 83.11 ± 3.10 | 79.26 ± 2.65 | 81.14 ± 4.12 | 97.96 ± 2.15 | 87.58 ± 11.36 |
| ConvNeXt-Tiny | 84.94 ± 2.34 | 84.87 ± 2.33 | 80.73 ± 3.33 | 82.01 ± 6.25 | 99.49 ± 1.14 | 96.00 ± 8.94 |
| ViT-B/16 | 81.68 ± 2.23 | 80.52 ± 2.54 | 77.85 ± 1.87 | 77.34 ± 3.31 | 95.05 ± 3.62 | 80.99 ± 16.72 |
| Swin-Tiny | 84.51 ± 2.22 | 84.25 ± 2.40 | 80.88 ± 3.82 | 83.42 ± 3.82 | 97.19 ± 3.88 | 84.37 ± 21.48 |
| Background histogram | 42.07 ± 2.98 | 38.77 ± 3.47 | 30.28 ± 3.81 | 21.54 ± 3.95 | 83.09 ± 6.83 | 48.40 ± 10.99 |
| Majority prior | 27.93 ± 2.40 | 7.27 ± 0.49 | 34.53 ± 2.41 | 8.55 ± 0.44 | 4.76 ± 2.73 | 1.82 ± 1.00 |
| Background-specific prior | 40.56 ± 1.80 | 19.67 ± 0.67 | 34.53 ± 2.41 | 8.55 ± 0.44 | 61.48 ± 4.79 | 15.53 ± 2.86 |

The histogram achieves 74.36–89.36% plain accuracy across the five seeds and exceeds the background-specific prior in every seed on plain accuracy. Mean gain: 21.61 pp accuracy and 32.87 pp present-class macro-F1. This motivates the background interventions; it does not establish causal shortcuts or a causal performance benefit from removing backgrounds.

## 7. Scripts and folder organization

Recommended post-reorganization structure (verify actual moves locally; these paths are a proposed layout, not a verified directory listing):

```text
scripts/
├── common/
│   ├── train_classifier.py
│   └── train_detector.py
├── armA/
│   ├── README.md                     # this file
│   ├── classification/
│   │   ├── run_classifiers.ps1
│   │   ├── compare_classifiers.py
│   │   ├── aggregate_classifiers.py
│   │   └── visualize_results.py
│   ├── background/
│   │   ├── train_background_baseline.py
│   │   ├── compare_background_baseline.py
│   │   └── aggregate_background_comparison.py
│   └── detection/
│       └── run_armA.ps1               # legacy Faster R-CNN runner
├── armB/                              # future
├── armC/                              # future
└── utils/
    ├── audit_coco_dimensions.py
    ├── bbox_alignment.py
    └── aggregate_results.py           # legacy detection summary
```

Earlier background script typo `train_background_baselline.py` was corrected to `train_background_baseline.py` in the latest successful commands. The overlay script was delivered as `verify_bbox_alignment.py` but executed locally as `bbox_alignment.py`. Preserve the working versions, not an older pre-EXIF copy. The original data preparation scripts (including `make_splits.py`) should also be preserved wherever currently stored.

Run from the project root. Inspected Python scripts use root-relative defaults; check any additional `__file__` parent calculations, imports and hardcoded PowerShell paths after moving. The legacy runner references `scripts/train_detector.py` and `scripts/aggregate_results.py`; update before use. Do not move the existing result trees.

## 8. Reproduce analysis without training

The following uses the proposed reorganized paths. If scripts have not been moved, replace with `scripts\<filename>`.

```powershell
cd C:\HydroMinority
.\venv\Scripts\Activate.ps1

python scripts\armA\classification\aggregate_classifiers.py
foreach ($seed in @(42,43,44,45,46)) {
    python scripts\armA\classification\compare_classifiers.py --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Classifier comparison failed: $seed" }
    python scripts\armA\classification\visualize_results.py --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Visualization failed: $seed" }
    python scripts\armA\background\compare_background_baseline.py --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Background comparison failed: $seed" }
}
python scripts\armA\background\aggregate_background_comparison.py
```

These regenerate analysis outputs; archive old tables first if needed. There is no reason to rerun training for this step. To reproduce the CPU background probe from the original images, explicitly run `train_background_baseline.py --seed <seed> --out <fresh-directory>` with corrected loading. The comparison script accepts `--background` for the parent directory containing `seed42` etc. Use fresh output paths for historical comparisons. To reproduce a classifier run (only when needed):

```powershell
python scripts\common\train_classifier.py `
  --model resnet50 --seed 42 `
  --coco data\processed\clean\unique_all.coco.json `
  --images data\raw\roboflow_export `
  --splits-dir data\processed\splits `
  --epochs 40 --patience 10 --batch-size 16 --lr 0.0001 `
  --out results\reproduction\armA\classification\resnet50\seed42
```

This example uses the current corrected loader and therefore is not an exact recreation of the historical seed 42 orientation behavior. Do not use `--amp` for the established FP32 configuration. Repeat for other models/seeds only if intentionally reproducing. Preserve historical configs and checkpoints.

## 9. Where to find the results

```text
results/
├── runs/armA/
│   ├── classification/<model>/seed<N>/
│   │   ├── config.json
│   │   ├── mixed_labels.json
│   │   ├── log.csv
│   │   ├── best.pt
│   │   ├── metrics.json
│   │   └── predictions.csv
│   └── background_only/seed<N>/
│       ├── coverage.csv
│       ├── metrics.json
│       ├── background_histogram_predictions.csv
│       └── majority_prior_predictions.csv
└── analysis/armA/
    ├── classification/
    │   ├── aggregate.csv
    │   ├── aggregate_per_class.csv
    │   ├── aggregate_per_crop.csv
    │   ├── paired_differences.csv
    │   ├── seed_coverage.csv
    │   └── figures/seed<N>/
    └── background_comparison/
        ├── seed<N>/
        │   ├── matched_comparison.csv
        │   ├── matched_per_class.csv
        │   ├── matched_confusion.csv
        │   ├── matched_predictions.csv
        │   ├── test_coverage_per_class.csv
        │   └── comparison_info.json
        └── aggregate/
            ├── aggregate_matched_comparison.csv
            ├── aggregate_matched_per_class.csv
            ├── aggregate_coverage.csv
            ├── background_paired_differences.csv
            ├── background_gap_summary.csv
            ├── aggregation_info.json
            └── figures/
```

Background aggregate figures: matched accuracy, macro-F1, fixed-six macro-F1, accuracy gap and per-class F1 heatmaps for all/natural/plain; PNG (300 DPI) and PDF. Prefer full-precision machine-readable outputs over rounded numbers in this README. For final paper work, preserve model configs, predictions, split manifests, confusion matrices and aggregate CSVs, not just plots.

## 10. Research conclusions and limitations

Supported by Arm A: strong background-label association in the dataset; predictive information outside annotated boxes across five seeds; mean plain-background accuracy advantage across all five architectures; class-specific difficulty, especially Bayam-Diseased and Pakcoy-Diseased. Both CNNs and transformers exhibit the observed accuracy pattern.

Not established: causal background reliance by any neural model; effectiveness of background removal/randomization; external-domain generalization; whether detection reduces background dependence; statistically significant superiority of a particular architecture. Plain/natural subsets differ in class composition and support, so accuracy differences alone are confounded. Probe coverage differs by subset. Repeated splits overlap, and seed changes affect both data split and training randomness. Class labels are majority-box labels rather than exhaustive image-level multilabel truth. Seed 42 has the preprocessing exception described above.

## 11. Resume point and remaining work

- [x] Clean/deduplicate dataset, build group-aware fixed splits and similarity purge.
- [x] Audit EXIF dimensions and visually review corrected overlays.
- [x] Train five classifiers on five seeds, aggregate results and compare architectures.
- [x] Train background-only probes on five seeds, compare on matched subsets and run aggregation.
- [ ] Archive exact software versions, code revision and full-precision aggregates; verify all output files and relocated paths.
- [ ] Arm A object detection: existing source implements Faster R-CNN only. Add/validate RetinaNet, FCOS and RT-DETR implementations. Start with smoke tests on the 8 GB GPU, then define comparable training and evaluation settings before launching full runs. Preserve per-object boxes, COCO-style AP and per-class/subset metrics. Do not assume identical model APIs or memory needs.
- [ ] Arm B: mask generation and QC; neutral background intervention; paired evaluation against Arm A.
- [ ] Arm C: leakage-safe training-only background replacement; paired evaluation against Arm A.
- [ ] Controlled background perturbation tests and attribution/Grad-CAM where appropriate; attribution alone does not establish causation.
- [ ] Final statistical analysis, robustness comparisons and manuscript.

Original planned neural experiment count: (5 classifiers + 4 detectors) × 5 seeds × 3 arms = 135 runs; 25/135 completed at this checkpoint. Background probes are separate. Do not mark Arm A as entirely complete until detection is finished.

### Before returning for final paper preparation

Verify seed coverage, file hashes/code version and dependency versions; use full-precision CSVs; decide whether to rerun historical seed 42 or report sensitivity excluding it; preserve all results from both historical and corrected runs. Avoid tuning intervention configurations on held-out test results. Compare within each seed and report subgroup support, not just headline accuracy.

Suggested environment record (run locally; not captured here):

```powershell
python --version
python -m pip freeze > requirements-armA-lock.txt
nvidia-smi
# If the project uses Git:
git rev-parse HEAD
git status --short
```

## 12. Record provenance

This checkpoint was assembled from the preprocessing discussion, inspected training and analysis script versions, the five classification CSV outputs and terminal logs for the five background probes/matched comparisons. The final background aggregation was reported complete but its generated files were not inspected. The local repository, actual relocated script layout, dependency lockfile and model checkpoints were not available for independent verification. Treat the saved run artifacts as the authoritative experimental record.



## Arm A — Object Detection

### Objective

The object detection experiments investigate whether explicit
localization supervision reduces background-associated performance
disparities in plant disease recognition.

Unlike image classification, object detection requires the model
to jointly identify the crop-condition class and localize the
annotated plant or leaf region using bounding boxes.

The experiments also examine whether background-associated
performance disparities persist across different detection
paradigms.

### Detection Architectures

| Architecture | Backbone | Detection Paradigm |
|---|---|---|
| Faster R-CNN | ResNet-50 FPN | Two-stage, anchor-based |
| RetinaNet | ResNet-50 FPN | Single-stage, anchor-based |
| FCOS | ResNet-50 FPN | Single-stage, anchor-free |
| RT-DETR-R18vd | ResNet-18 | Transformer-based, end-to-end |

All architectures were initialized using COCO-pretrained weights
and adapted to the six HydroMinority crop-condition classes.

### Training Configuration

| Parameter | Faster R-CNN / RetinaNet / FCOS | RT-DETR |
|---|---|---|
| Maximum epochs | 40 | 40 |
| Early stopping patience | 10 | 10 |
| Batch size | 2 | 2 |
| Optimizer | SGD | AdamW |
| Learning rate | 0.0025 | 0.0001 |
| Weight decay | 0.0005 | 0.0001 |
| Input resolution | Min 512, Max 640 | 640 x 640 |
| Precision | FP32 | FP32 |
| Gradient clipping | 1.0 | 1.0 |
| LR scheduling | Warmup + Cosine | Warmup + Cosine |
| Checkpoint selection | Natural validation mAP | Natural validation mAP |
| GPU | NVIDIA T1000 8 GB | NVIDIA T1000 8 GB |

RT-DETR was implemented separately using Hugging Face
Transformers 4.57.1 and the PekingU/rtdetr_r18vd checkpoint.

Batch sizes of 1, 2, 4 and 8 were evaluated through RT-DETR
smoke tests. Batch size 2 was selected based on observed
throughput, memory consumption and training stability.

Architecture-specific training configurations are retained
throughout the subsequent experimental arms.

### Experimental Coverage

All detection experiments reuse the existing leakage-controlled,
group-aware dataset splits.

| Architecture | Seeds | Completed Runs |
|---|---|---:|
| Faster R-CNN | 42, 44, 45, 46 | 4 |
| RetinaNet | 42–46 | 5 |
| FCOS | 42–46 | 5 |
| RT-DETR | 42–46 | 5 |
| **Total** | | **19** |

Faster R-CNN seed 43 was omitted due to computational and
execution constraints, independently of model performance.

Subsequent experimental arms will retain the same four seeds
for Faster R-CNN to enable matched comparisons.

Individual architecture summaries use all available seeds.
Comparisons involving all four architectures use the common
seeds 42, 44, 45 and 46.

### Evaluation Protocol

Detection performance is evaluated across three test subsets:

- **All:** Complete test dataset.
- **Natural:** Images containing natural or complex backgrounds.
- **Plain:** Images containing plain backgrounds.

Natural-background mAP@50:95 is the primary detection metric.

The following metrics are recorded:

- mAP@50:95
- mAP@50
- mAP@75
- mAR@100
- Per-class Average Precision (AP)
- Image-level accuracy
- Image-level macro-F1
- Fixed-six-class macro-F1
- Macro precision and recall
- Binary condition macro-F1
- Per-class image-level F1
- Class support
- No-detection count
- Training duration
- Best validation epoch
- Parameter count

Image-level predictions are derived from the highest-confidence
valid detection. These metrics evaluate crop-condition recognition
independently of bounding-box localization accuracy.

Binary condition metrics collapse the six crop-condition classes
into Healthy and Diseased categories.

Missing class AP values are retained as unavailable rather than
incorrectly interpreted as zero performance.

### Detection Results

#### Natural-Background Test Performance

Results are reported as means across available seeds.

| Architecture | mAP@50:95 (%) | mAP@50 (%) | mAP@75 (%) | mAR@100 (%) |
|---|---:|---:|---:|---:|
| Faster R-CNN | **29.43 ± 1.93** | **55.38** | 27.03 | 51.12 |
| FCOS | 27.69 ± 2.42 | 49.06 | **27.64** | **58.92** |
| RetinaNet | 20.58 ± 2.27 | 37.91 | 20.04 | 51.57 |
| RT-DETR | 20.59 ± 3.05 | 34.59 | 20.77 | 57.64 |

Reported variability represents sample standard deviation across
available dataset split seeds, not confidence intervals.

Faster R-CNN achieves the highest observed mean natural-background
mAP, while FCOS achieves competitive performance under stricter
localization requirements and the highest mean average recall.

RT-DETR and RetinaNet achieve nearly identical mean natural
detection mAP under their respective training configurations.

#### Image-Level Recognition Performance

| Architecture | Accuracy (%) | Macro-F1 (%) | Condition F1 (%) |
|---|---:|---:|---:|
| Faster R-CNN | **79.61** | **78.72** | **95.62** |
| FCOS | 75.10 | 75.96 | 94.48 |
| RetinaNet | 68.82 | 64.87 | 92.49 |
| RT-DETR | 64.54 | 63.56 | 89.33 |

Binary healthy-versus-diseased recognition consistently achieves
higher macro-F1 than combined six-class crop-condition recognition.

This indicates that crop differentiation contributes substantially
to image-level prediction errors.

High condition-recognition performance alone does not establish
reliable disease severity estimation or symptom-based learning.

### Background-Associated Performance Analysis

#### Natural vs Plain Background Detection

| Architecture | Natural mAP (%) | Plain mAP (%) | Gap (pp) |
|---|---:|---:|---:|
| Faster R-CNN | 29.43 | 54.85 | 25.42 |
| FCOS | 27.69 | 53.03 | 25.34 |
| RetinaNet | 20.58 | 51.41 | 30.83 |
| RT-DETR | 20.59 | 53.55 | 32.96 |
| **Architecture Average** | **24.57** | **53.21** | **28.64** |

All 19 detection experiments exhibit higher mAP on
plain-background images than on natural-background images.

The observed disparity persists across two-stage, single-stage,
anchor-based, anchor-free and transformer-based detectors.

These observations establish background-associated performance
differences but do not independently establish causal reliance
on background shortcuts.

#### Common-Class Background Comparison

The plain-background subsets contain limited representation of
certain diseased crop classes.

Consequently, conventional background-specific mAP comparisons
may average over different sets of supported classes.

To address this limitation, common-class mAP is calculated by
restricting both background-specific averages to classes with
valid AP values in both subsets within the same seed.

| Architecture | Original Gap (pp) | Common-Class Gap (pp) |
|---|---:|---:|
| Faster R-CNN | 25.42 | 25.23 |
| FCOS | 25.34 | 24.82 |
| RetinaNet | 30.83 | 30.32 |
| RT-DETR | 32.96 | 33.29 |

Substantial disparities remain after restricting evaluation to
common supported classes.

Differences in supported classes are therefore insufficient to
explain the observed background-associated performance gap.

However, common-class evaluation does not control for all
potential confounders, including object size, within-class
sample distributions, occlusion, lighting and scene complexity.

### Classification vs Detection

A central objective of HydroMinority is to investigate whether
localization supervision mitigates background-associated
performance disparities.

| Architecture | Type | Natural Image Macro-F1 (%) |
|---|---|---:|
| Swin-Tiny | Classification | 83.92 |
| ConvNeXt-Tiny | Classification | 82.92 |
| EfficientNet-B0 | Classification | 81.74 |
| ResNet-50 | Classification | 80.78 |
| Faster R-CNN | Detection | 78.72 |
| ViT-B16 | Classification | 78.48 |
| FCOS | Detection | 75.96 |
| RetinaNet | Detection | 64.87 |
| RT-DETR | Detection | 63.56 |

Classification and detection are compared using their common
image-level recognition metrics rather than directly comparing
classification accuracy against object detection mAP.

Explicit bounding-box supervision does not eliminate
background-associated performance disparities.

Although detectors are supervised to localize plant regions,
their feature extraction mechanisms can still incorporate
contextual information from the surrounding image.

This motivates controlled background interventions and
quantitative explainability experiments.

The current comparison does not isolate the causal effect
of localization supervision.

### Computational Efficiency

| Architecture | Parameters (M) | Mean Epoch Time (s) | Mean Training Time (min) |
|---|---:|---:|---:|
| Faster R-CNN | 41.32 | 347.11 | 179.21 |
| RetinaNet | 32.25 | 292.78 | 190.36 |
| FCOS | 32.07 | 297.24 | 110.88 |
| RT-DETR | 20.08 | 240.50 | 152.23 |

FCOS achieves approximately 94% of Faster R-CNN's observed
natural-background mAP while requiring approximately 38% less
training time per run.

RT-DETR has the lowest parameter count and fastest observed
mean epoch duration.

Training duration is influenced by both computational efficiency
and early stopping. It should not be interpreted as a direct
measure of inference latency.

### Detection Pipeline Execution

Run all commands from the project root with the virtual
environment activated.

#### Torchvision Detectors

```powershell
.\scripts\armA\detection\run_detection.ps1
```

#### RT-DETR

```powershell
.\scripts\armA\detection\run_rtdetr.ps1 -BatchSize 2
```

#### Results Extraction

```powershell
python scripts\armA\detection\compare_detectors.py
```

#### Statistical Aggregation

```powershell
python scripts\armA\detection\aggregate_detectors.py
```

#### Visualization

```powershell
python scripts\armA\detection\visualize_detection_results.py
```

### Detection Directory Structure

```text
scripts/
├── common/
│   ├── train_classifier.py
│   ├── train_detector.py
│   └── train_rtdetr.py
└── armA/
    ├── classification/
    ├── background/
    └── detection/
        ├── run_detection.ps1
        ├── run_rtdetr.ps1
        ├── compare_detectors.py
        ├── aggregate_detectors.py
        └── visualize_detection_results.py
```

### Detection Run Artifacts

```text
results/runs/armA/detection/
├── fasterrcnn/
├── retinanet/
├── fcos/
└── rtdetr/
```

Each completed experiment contains:

```text
seedXX/
├── best.pt
├── config.json
├── log.csv
├── metrics.json
└── test_predictions.jsonl
```

### Detection Analysis Artifacts

```text
results/analysis/armA/detection/
├── per_seed.csv
├── per_class.csv
├── background_gaps.csv
├── convergence.csv
├── aggregate_metrics.csv
├── aggregate_per_class.csv
├── aggregate_background_gaps.csv
├── aggregate_training.csv
├── paired_differences.csv
├── coverage.csv
└── figures/
```

Analysis scripts validate experimental coverage, extract
evaluation metrics, preserve missing class values, calculate
aggregate statistics and generate publication-quality figures.

---

## Arm A — Consolidated Findings

Arm A establishes the baseline behavior of plant disease
recognition models using the original HydroMinority images.

The primary observations are:

1. Background-associated features contain predictive information
   about crop-condition labels.

2. Swin-Tiny achieves the highest observed natural-background
   classification macro-F1.

3. Faster R-CNN achieves the highest observed natural-background
   object detection mAP.

4. FCOS provides a competitive detection performance and
   computational cost trade-off.

5. Background-associated performance disparities persist across
   CNNs, vision transformers and multiple object detection
   paradigms.

6. All 19 detection runs achieve higher mAP on plain-background
   images than on natural-background images.

7. Substantial background-associated disparities persist after
   restricting evaluation to common supported classes.

8. Explicit object localization supervision does not eliminate
   background-associated performance disparities.

9. Binary disease condition recognition achieves higher
   image-level macro-F1 than combined crop-condition recognition.

10. Architectural complexity and transformer-based mechanisms
    do not automatically guarantee stronger performance or
    background robustness.

These findings motivate the subsequent controlled interventions.

Arm A establishes evidence of background-label associations
and background-associated performance disparities, but does
not independently establish causal shortcut reliance.

---

## Explainable AI (Planned)

Quantitative explainability will be incorporated as a core
supporting component of the HydroMinority research framework.

The objective is to investigate whether model predictions
are primarily influenced by relevant plant characteristics
or potentially spurious contextual information.

### Proposed Explainability Methods

| Method | Application |
|---|---|
| Grad-CAM | Spatial attribution for image classifiers |
| Architecture-adapted Grad-CAM | Transformer-based classifiers |
| Occlusion Sensitivity | Model-agnostic perturbation analysis |
| D-RISE | Object detection explanations |

Existing trained checkpoints will be reused without requiring
additional architecture training.

Computationally expensive perturbation-based methods will
be evaluated on predetermined representative subsets.

### Proposed Quantitative Evaluation

- Foreground Attribution Ratio (FAR)
- Background Attribution Ratio (BAR)
- Area-normalized attribution enrichment
- Pointing Game
- Insertion and Deletion AUC
- Counterfactual confidence deviation
- Counterfactual class flip rate

Verified foreground segmentation masks will be used to
distinguish attribution inside and outside plant regions.

Attribution-based results will be interpreted alongside
controlled perturbation experiments and saliency sanity checks.

Explainability maps alone will not be treated as definitive
evidence of causal feature reliance.

---

## Disease Severity Estimation (Planned Add-on)

Disease severity estimation will be incorporated as a lightweight
application-level extension rather than a separate extensive
architecture benchmarking experiment.

The objective is to estimate the proportion of visible plant
tissue exhibiting disease-associated symptoms.

### Proposed Pipeline

```text
Input Image
    |
Plant / Leaf Detection
    |
SAM-assisted Foreground Segmentation
    |
HSV / LAB-based Symptom Segmentation
    |
Affected Tissue Area Calculation
    |
Severity Percentage and Visual Overlay
```

Severity is defined operationally as:

```text
Severity (%) = 100 * Symptomatic Tissue Pixels / Leaf Pixels
```

The initial implementation will use classical image processing
and existing detection checkpoints.

A single supervised segmentation model may be introduced
if classical symptom segmentation proves inadequate.

The estimated affected area will be validated against an
independently reviewed annotation subset.

Detection confidence and classification probabilities will
not be interpreted as measures of disease severity.

The extension estimates visible symptomatic tissue and
does not attempt to quantify internal infection, physiological
damage or future crop loss.

---

## Research Limitations

The following limitations are considered when interpreting
the experimental results:

- Limited dataset size and crop diversity.
- Background-associated class imbalance.
- Missing classes in certain plain-background subsets.
- Limited natural-background representation of some classes.
- Overlapping dataset split seeds.
- Omitted Faster R-CNN seed 43.
- Architecture-specific backbones and optimization settings.
- Seed-42 classification EXIF preprocessing inconsistency.
- Potential residual foreground information in background-only
  features extracted outside bounding boxes.
- Background-associated performance disparities do not
  independently establish causal shortcut reliance.
- Disease severity ground-truth annotations are not currently
  available.

Statistical summaries are descriptive. Overlapping dataset
splits are not treated as fully independent observations.

Controlled background interventions, matched evaluations
and quantitative explainability will be used to strengthen
the subsequent analysis.

---

## Experimental Progress

### Arm A — Original Images

- [x] Dataset cleaning and deduplication
- [x] Near-duplicate grouping
- [x] Leakage-controlled dataset splitting
- [x] Classification training across five architectures
- [x] Classification aggregation and visualization
- [x] Background-only baseline experiments
- [x] Matched background comparison
- [x] COCO annotation and bounding-box audit
- [x] Faster R-CNN training
- [x] RetinaNet training
- [x] FCOS training
- [x] RT-DETR training
- [x] Detection aggregation
- [x] Common-class background comparison
- [x] Detection visualization
- [x] Consolidated baseline analysis

### Arm B — Background Removal

- [ ] Foreground segmentation methodology
- [ ] SAM-assisted segmentation pilot
- [ ] Foreground mask generation
- [ ] Mask quality verification
- [ ] Neutral-background dataset generation
- [ ] Dataset and annotation consistency audit
- [ ] Classification experiments
- [ ] Object detection experiments
- [ ] Statistical aggregation and comparison with Arm A

### Arm C — Background Randomization

- [ ] Background randomization methodology
- [ ] Training-time background intervention
- [ ] Foreground preservation audit
- [ ] Classification experiments
- [ ] Object detection experiments
- [ ] Statistical aggregation
- [ ] Cross-arm robustness comparison

### Explainability and Robustness

- [ ] Classifier attribution analysis
- [ ] Detector attribution analysis
- [ ] Quantitative foreground/background attribution
- [ ] Occlusion sensitivity analysis
- [ ] Counterfactual background replacement
- [ ] Cross-arm explainability comparison

### Disease Severity Add-on

- [ ] Symptom segmentation methodology
- [ ] Lightweight severity estimation pipeline
- [ ] Independent annotation subset
- [ ] Severity estimation validation
- [ ] Application integration

### Final Research Deliverables

- [ ] Consolidated cross-arm statistical analysis
- [ ] Qualitative prediction error analysis
- [ ] Publication-quality comparative figures
- [ ] Research manuscript
- [ ] Reproducible experimental documentation

---

## Current Experiment Summary

| Component | Completed | Planned |
|---|---:|---:|
| Arm A Classification | 25 | 25 |
| Arm A Detection | 19 | 19 |
| Background-only Baselines | 5 | 5 |
| Arm B Classification | 0 | 25 |
| Arm B Detection | 0 | 19 |
| Arm C Classification | 0 | 25 |
| Arm C Detection | 0 | 19 |
| **Total** | **49** | **137** |

The revised experimental plan includes 132 neural network
training runs and five background-only machine learning
baseline experiments.

Explainability, segmentation preprocessing, counterfactual
evaluation and disease severity estimation are tracked
separately from the main training experiment count.

**Current Status: Arm A Completed — Arm B Foreground
Segmentation Pending.**
