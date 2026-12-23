# B1 Week 3: host results (learning budget 175,104 B, 7 visitors, mean ± std across visitors)

Firmware learner compiled for the host (same C sources as the board). Built by `python/week3_report_b1.py` from `results/b1_week3_runs.jsonl` (`python week3_b1.py`). Learner recipe unless stated: 60 SGD steps, lr 0.0003, 4 new + 12 replayed samples per step, class-balanced draw, herding, imprint. Board measurements for these models are still to be taken (last section).

## 1. Intensity normalisation in the preprocessing (new base model `wide_norm_qat`)

Motivation: `results/b1_week3_gap.md`. Change: `b1_preprocess` scales the movement of each gesture to a fixed intensity (blob version 2, parameters in `models/wide_norm_qat/export.json`); the same plain CNN is trained on inputs normalised the same way (`train_base_robust.py --amp-norm --p-amp 0`). Parameters, MACs, flash blob and SRAM plan are unchanged.

| configuration | replay slots | trained params | balanced | old | taught | twist mirror |
|---|---|---|---|---|---|---|
| before: `wide_qat`, latent conv3, 4-bit (firmware default) | 749 | 5636 | 0.766 ± 0.062 | 0.872 ± 0.014 | 0.660 ± 0.121 | 0.159 ± 0.084 |
| after: `wide_norm_qat`, same learner configuration | 749 | 5636 | 0.796 ± 0.072 | 0.898 ± 0.012 | 0.695 ± 0.136 | 0.096 ± 0.125 |
| after, raw replay, 4-bit | 178 | 10412 | 0.845 ± 0.066 | 0.903 ± 0.017 | 0.786 ± 0.123 | 0.037 ± 0.037 |
| after, conv3 4-bit, 120 steps | 749 | 5636 | 0.821 ± 0.080 | 0.891 ± 0.018 | 0.751 ± 0.147 | 0.089 ± 0.153 |

Base gestures, int8, visitors: 0.912 -> 0.928.

Per visitor (balanced):

| configuration | C1 | J1 | J5 | M3 | S2 | U1 | Y3 |
|---|---|---|---|---|---|---|---|
| before, conv3 4-bit | 0.809 | 0.762 | 0.622 | 0.814 | 0.784 | 0.768 | 0.804 |
| after, conv3 4-bit | 0.834 | 0.847 | 0.628 | 0.835 | 0.778 | 0.833 | 0.819 |
| after, raw 4-bit | 0.872 | 0.875 | 0.687 | 0.876 | 0.838 | 0.891 | 0.873 |
| after, conv3 4-bit, 120 steps | 0.867 | 0.868 | 0.630 | 0.862 | 0.829 | 0.873 | 0.817 |

Base-model seed study (5 pre-training seeds each, conv3 4-bit, same learner; the models are not kept in the repo):

| pre-training | balanced per seed | mean ± std over seeds | old | taught |
|---|---|---|---|---|
| as before (no intensity normalisation) | 0.760 0.755 0.732 0.743 0.678 | 0.734 ± 0.030 | 0.848 | 0.619 |
| with intensity normalisation | 0.823 0.778 0.826 0.774 0.813 | 0.803 ± 0.022 | 0.898 | 0.708 |

The pre-training seed alone moves balanced accuracy by about ±0.03, so single-model differences below that are ties. Pre-training is not bit-reproducible between runs (multi-threaded float sums); `models/wide_norm_qat` is the seed-0 model that was evaluated here.

## 2. Split and replay bit-width, before and after

| split, bits | slots | `wide_qat` balanced | old / taught | `wide_norm_qat` balanced | old / taught | twist mirror (new) |
|---|---|---|---|---|---|---|
| raw, 8-bit | 90 | 0.771 ± 0.080 | 0.87 / 0.67 | 0.834 ± 0.071 | 0.90 / 0.77 | 0.058 |
| raw, 4-bit | 178 | 0.762 ± 0.085 | 0.88 / 0.65 | 0.845 ± 0.066 | 0.90 / 0.79 | 0.037 |
| conv1, 4-bit | 163 | 0.750 ± 0.083 | 0.87 / 0.63 | 0.818 ± 0.078 | 0.90 / 0.74 | 0.104 |
| conv2, 4-bit | 352 | 0.712 ± 0.052 | 0.87 / 0.55 | 0.799 ± 0.091 | 0.89 / 0.71 | 0.114 |
| conv3, 8-bit | 382 | 0.765 ± 0.062 | 0.87 / 0.66 | 0.796 ± 0.072 | 0.89 / 0.70 | 0.098 |
| conv3, 4-bit | 749 | 0.766 ± 0.062 | 0.87 / 0.66 | 0.796 ± 0.072 | 0.90 / 0.69 | 0.096 |
| conv3, 2-bit | 1465 | 0.754 ± 0.058 | 0.89 / 0.61 | 0.776 ± 0.064 | 0.91 / 0.64 | 0.082 |
| conv4, 4-bit | 795 | 0.710 ± 0.065 | 0.89 / 0.53 | 0.709 ± 0.049 | 0.91 / 0.50 | 0.092 |
| gap, 8-bit | 3247 | 0.711 ± 0.064 | 0.89 / 0.53 | 0.710 ± 0.049 | 0.91 / 0.51 | 0.091 |

## 3. Recipe around the default (`wide_norm_qat`, conv3, 4-bit)

| change | balanced | old | taught | twist mirror |
|---|---|---|---|---|
| default | 0.796 ± 0.072 | 0.898 ± 0.012 | 0.695 ± 0.136 | 0.096 ± 0.125 |
| imprint_margin 0.25 | 0.792 ± 0.072 | 0.900 ± 0.011 | 0.685 ± 0.138 | 0.092 ± 0.101 |
| steps 30 | 0.740 ± 0.055 | 0.907 ± 0.012 | 0.574 ± 0.102 | 0.108 ± 0.109 |
| steps 120 | 0.821 ± 0.080 | 0.891 ± 0.018 | 0.751 ± 0.147 | 0.089 ± 0.153 |
| steps 120, imprint_margin 0.25 | 0.820 ± 0.079 | 0.892 ± 0.017 | 0.749 ± 0.147 | 0.080 ± 0.146 |
| lr 0.001 | 0.811 ± 0.083 | 0.895 ± 0.017 | 0.727 ± 0.152 | 0.137 ± 0.167 |
| lr 0.0001 | 0.695 ± 0.051 | 0.914 ± 0.007 | 0.475 ± 0.097 | 0.089 ± 0.101 |
| b_new 8, b_rep 8 | 0.785 ± 0.087 | 0.842 ± 0.036 | 0.727 ± 0.143 | 0.096 ± 0.153 |
| aug 0 | 0.797 ± 0.071 | 0.896 ± 0.012 | 0.698 ± 0.136 | 0.096 ± 0.125 |
| policy 1 | 0.765 ± 0.064 | 0.906 ± 0.012 | 0.624 ± 0.119 | 0.096 ± 0.132 |
| evict 0 | 0.801 ± 0.072 | 0.893 ± 0.014 | 0.708 ± 0.136 | 0.095 ± 0.124 |

policy 1 = uniform replay draw (default 2 = class-balanced); evict 0 = random buffer selection (default 1 = herding).

## 4. Further compression: channel pruning + QAT, and narrow-in-full against wide-selective

| model | params | MACs | base acc int8 (visitors) | split, bits | slots | trained params | balanced | old | taught |
|---|---|---|---|---|---|---|---|---|---|
| wide_qat | 10412 | 102720 | 0.912 | raw, 8-bit | 90 | 10412 | 0.771 ± 0.080 | 0.875 ± 0.012 | 0.668 ± 0.157 |
| wide_qat | 10412 | 102720 | 0.912 | raw, 4-bit | 178 | 10412 | 0.762 ± 0.085 | 0.876 ± 0.012 | 0.648 ± 0.168 |
| wide_qat | 10412 | 102720 | 0.912 | conv3, 8-bit | 382 | 5636 | 0.765 ± 0.062 | 0.869 ± 0.014 | 0.662 ± 0.121 |
| wide_qat | 10412 | 102720 | 0.912 | conv3, 4-bit | 749 | 5636 | 0.766 ± 0.062 | 0.872 ± 0.014 | 0.660 ± 0.121 |
| wide_qat | 10412 | 102720 | 0.912 | gap, 8-bit | 3247 | 980 | 0.711 ± 0.064 | 0.893 ± 0.008 | 0.528 ± 0.129 |
| wide_norm_qat | 10412 | 102720 | 0.928 | raw, 8-bit | 90 | 10412 | 0.834 ± 0.071 | 0.897 ± 0.019 | 0.771 ± 0.130 |
| wide_norm_qat | 10412 | 102720 | 0.928 | raw, 4-bit | 178 | 10412 | 0.845 ± 0.066 | 0.903 ± 0.017 | 0.786 ± 0.123 |
| wide_norm_qat | 10412 | 102720 | 0.928 | conv3, 8-bit | 382 | 5636 | 0.796 ± 0.072 | 0.895 ± 0.013 | 0.697 ± 0.137 |
| wide_norm_qat | 10412 | 102720 | 0.928 | conv3, 4-bit | 749 | 5636 | 0.796 ± 0.072 | 0.898 ± 0.012 | 0.695 ± 0.136 |
| wide_norm_qat | 10412 | 102720 | 0.928 | gap, 8-bit | 3247 | 980 | 0.710 ± 0.049 | 0.913 ± 0.009 | 0.506 ± 0.092 |
| pruned67 | 4974 | 49728 | 0.911 | raw, 8-bit | 268 | 4974 | 0.713 ± 0.078 | 0.856 ± 0.013 | 0.570 ± 0.165 |
| pruned67 | 4974 | 49728 | 0.911 | raw, 4-bit | 529 | 4974 | 0.711 ± 0.077 | 0.859 ± 0.010 | 0.563 ± 0.162 |
| pruned67 | 4974 | 49728 | 0.911 | conv3, 8-bit | 801 | 2708 | 0.620 ± 0.073 | 0.760 ± 0.021 | 0.479 ± 0.143 |
| pruned67 | 4974 | 49728 | 0.911 | conv3, 4-bit | 1556 | 2708 | 0.619 ± 0.072 | 0.760 ± 0.021 | 0.478 ± 0.141 |
| pruned67 | 4974 | 49728 | 0.911 | gap, 8-bit | 4096 | 660 | 0.603 ± 0.067 | 0.784 ± 0.024 | 0.422 ± 0.130 |
| pruned67_norm | 4974 | 49728 | 0.927 | raw, 8-bit | 268 | 4974 | 0.782 ± 0.076 | 0.893 ± 0.012 | 0.670 ± 0.145 |
| pruned67_norm | 4974 | 49728 | 0.927 | raw, 4-bit | 529 | 4974 | 0.786 ± 0.072 | 0.894 ± 0.013 | 0.678 ± 0.138 |
| pruned67_norm | 4974 | 49728 | 0.927 | conv3, 8-bit | 801 | 2708 | 0.544 ± 0.054 | 0.761 ± 0.051 | 0.327 ± 0.063 |
| pruned67_norm | 4974 | 49728 | 0.927 | conv3, 4-bit | 1556 | 2708 | 0.546 ± 0.055 | 0.764 ± 0.050 | 0.327 ± 0.065 |
| pruned67_norm | 4974 | 49728 | 0.927 | gap, 8-bit | 4096 | 660 | 0.502 ± 0.056 | 0.746 ± 0.060 | 0.259 ± 0.053 |

`pruned67*`: L1 channel pruning of the wide model to widths 11-16-21-32, then 40 QAT epochs. `pruned67_norm` is pruned from `wide_norm_qat`.

## 5. Still to be measured on the board

Nothing in this file was run on the Nano. Needed for the final table, with the firmware rebuilt for each model (`python use_model.py <name>`, upload):
- `python device_check.py --model <name>`: flash, SRAM, per-layer and preprocessing time, host/board agreement on 150 recordings;
- `python device_protocol.py --model <name> --visitor C1 --split <s> --bits <b>`: training time per gesture, losses and predictions against the host;
- `python nano_dataset.py record` + `eval`, then `python live_demo.py --teach all`: live accuracy with gestures done at dataset intensity.
