# VisionRobust experimental report

**Status** Preliminary CPU pilot.

## Protocol

Each paired seed used 6,000 training images, 1,000 validation images, and 400 held-out test images per condition. Both variants trained for 6 epochs with width 16, batch size 128 and initial SGD learning rate 0.08. Training seeds were 42, 43. The corruption suite used seven families at five levels plus a clean reference.

## Paired results

| Model | Clean accuracy | Mean corruption accuracy |
| --- | ---: | ---: |
| Baseline | 57.38% | 44.13% |
| Augmented | 56.00% | 47.59% |
| Augmented minus baseline | -1.38 pp | +3.46 pp |

The relative changes were -2.40% on clean images and +7.84% across the corrupted conditions.

| Seed | Model | Clean accuracy | Mean corruption accuracy | Clean macro F1 | CPU median |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Baseline | 57.00% | 43.36% | 56.64% | 1.933 ms |
| 42 | Augmented | 55.75% | 47.74% | 54.86% | 1.252 ms |
| 43 | Baseline | 57.75% | 44.89% | 57.51% | 1.432 ms |
| 43 | Augmented | 56.25% | 47.44% | 55.38% | 1.374 ms |

## Results by corruption

| Corruption | Baseline | Augmented | Difference |
| --- | ---: | ---: | ---: |
| Gaussian noise | 48.15% | 51.32% | +3.18 pp |
| Gaussian blur | 37.35% | 47.30% | +9.95 pp |
| Motion blur | 33.48% | 42.50% | +9.03 pp |
| Rotation | 48.22% | 48.08% | -0.15 pp |
| Brightness variation | 52.80% | 50.58% | -2.22 pp |
| Contrast reduction | 34.33% | 40.05% | +5.72 pp |
| JPEG compression | 54.57% | 53.30% | -1.27 pp |

The condition-level files include precision, recall, F1, confidence, confusion matrices and relative and absolute changes. The latency file includes hardware, two-thread batch-one forward timing and warmup details.
See the [measured artifacts](../runs/pilot/summary.json) for the checksums and run metadata.

## Interpretation and limitations

The pilot measures the combined effect of all seven targeted augmentations at a short training budget. With two training seeds, it supports a descriptive comparison. The held-out test subset is small, and performance on other datasets or corruption families remains unmeasured. The experiment specified no clean-accuracy non-inferiority margin. Confidence is uncalibrated and Grad-CAM is qualitative.

The next experiment should run the full protocol, add ablations of individual augmentation families and test corruptions outside the training suite. Increasing the number of training seeds would improve estimates of run-to-run variability.

[Methodology](methodology.md) · [Model card](model-card.md)
