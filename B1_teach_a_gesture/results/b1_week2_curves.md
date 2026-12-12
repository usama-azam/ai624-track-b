# B1 Week 2: accuracy after every taught gesture, per visitor, and twist confusion

Host runs of the firmware learner (bit-identical to the board), learning budget 175,104 B, 7 visitors (C1 J1 J5 M3 S2 U1 Y3), 5 examples per taught gesture, taught in the fixed order below. Accuracy is on every remaining recording of each visitor over all gestures known so far. Balanced = mean of old-gesture and taught-gesture accuracy. All rows use the float `wide` model except the deployed row (`wide_qat`, the quantisation-aware version flashed on the board); the no-replay rows have no buffer. Source: `results/b1_runs.jsonl`; built by `python/week2_report_b1.py`.

## 1. Balanced accuracy after each taught gesture (mean of 7 visitors)

| configuration | capacity | after circle_hor_cw | after circle_hor_ccw | after circle_ver_cw | after circle_ver_ccw | after twist_cw | after twist_ccw |
|---|---|---|---|---|---|---|---|
| No replay, train everything | 0 | 0.771 | 0.432 | 0.256 | 0.183 | 0.139 | 0.118 |
| No replay, head only | 0 | 0.813 | 0.632 | 0.618 | 0.567 | 0.538 | 0.486 |
| Raw replay, float32 | 22 | 0.907 | 0.772 | 0.762 | 0.770 | 0.755 | 0.758 |
| Raw replay, int8 | 90 | 0.905 | 0.782 | 0.759 | 0.770 | 0.757 | 0.772 |
| Latent conv3, float32 | 95 | 0.714 | 0.697 | 0.669 | 0.699 | 0.679 | 0.684 |
| Latent conv3, 8-bit | 382 | 0.712 | 0.696 | 0.668 | 0.697 | 0.677 | 0.684 |
| Latent conv3, 4-bit | 749 | 0.712 | 0.699 | 0.669 | 0.696 | 0.676 | 0.681 |
| Latent gap, 8-bit | 3247 | 0.668 | 0.655 | 0.629 | 0.657 | 0.644 | 0.633 |
| Deployed: wide_qat, conv3, 4-bit | 749 | 0.794 | 0.734 | 0.717 | 0.745 | 0.761 | 0.766 |

### Old vs taught accuracy after each gesture

| configuration | circle_hor_cw | circle_hor_ccw | circle_ver_cw | circle_ver_ccw | twist_cw | twist_ccw |
|---|---|---|---|---|---|---|
| No replay, train everything | 0.54 / 1.00 | 0.36 / 0.50 | 0.15 / 0.36 | 0.10 / 0.27 | 0.05 / 0.22 | 0.05 / 0.19 |
| No replay, head only | 0.78 / 0.84 | 0.75 / 0.52 | 0.69 / 0.54 | 0.66 / 0.47 | 0.57 / 0.51 | 0.51 / 0.46 |
| Raw replay, float32 | 0.87 / 0.94 | 0.86 / 0.68 | 0.85 / 0.68 | 0.84 / 0.70 | 0.83 / 0.68 | 0.83 / 0.68 |
| Raw replay, int8 | 0.88 / 0.93 | 0.88 / 0.68 | 0.88 / 0.64 | 0.87 / 0.67 | 0.87 / 0.64 | 0.87 / 0.67 |
| Latent conv3, float32 | 0.88 / 0.55 | 0.88 / 0.52 | 0.87 / 0.47 | 0.87 / 0.53 | 0.85 / 0.51 | 0.84 / 0.53 |
| Latent conv3, 8-bit | 0.88 / 0.54 | 0.88 / 0.51 | 0.87 / 0.47 | 0.87 / 0.53 | 0.85 / 0.50 | 0.84 / 0.53 |
| Latent conv3, 4-bit | 0.88 / 0.54 | 0.88 / 0.52 | 0.87 / 0.47 | 0.87 / 0.52 | 0.85 / 0.50 | 0.84 / 0.52 |
| Latent gap, 8-bit | 0.89 / 0.45 | 0.88 / 0.43 | 0.88 / 0.38 | 0.88 / 0.44 | 0.87 / 0.42 | 0.87 / 0.40 |
| Deployed: wide_qat, conv3, 4-bit | 0.91 / 0.68 | 0.90 / 0.57 | 0.88 / 0.55 | 0.88 / 0.61 | 0.87 / 0.65 | 0.87 / 0.66 |

Each cell is old / taught accuracy after that gesture was added.

## 2. Final results per visitor (after all six gestures)

| configuration | C1 | J1 | J5 | M3 | S2 | U1 | Y3 | mean ± std | old | taught |
|---|---|---|---|---|---|---|---|---|---|---|
| No replay, train everything | 0.097 | 0.133 | 0.095 | 0.102 | 0.187 | 0.122 | 0.093 | **0.118 ± 0.031** | 0.050 ± 0.032 | 0.187 ± 0.034 |
| No replay, head only | 0.515 | 0.498 | 0.424 | 0.556 | 0.488 | 0.483 | 0.438 | **0.486 ± 0.041** | 0.514 ± 0.086 | 0.458 ± 0.097 |
| Raw replay, float32 | 0.823 | 0.736 | 0.556 | 0.862 | 0.825 | 0.780 | 0.721 | **0.758 ± 0.095** | 0.832 ± 0.032 | 0.683 ± 0.161 |
| Raw replay, int8 | 0.816 | 0.761 | 0.570 | 0.882 | 0.801 | 0.772 | 0.806 | **0.772 ± 0.090** | 0.871 ± 0.017 | 0.674 ± 0.171 |
| Latent conv3, float32 | 0.680 | 0.676 | 0.539 | 0.760 | 0.728 | 0.697 | 0.706 | **0.684 ± 0.065** | 0.836 ± 0.019 | 0.531 ± 0.120 |
| Latent conv3, 8-bit | 0.683 | 0.673 | 0.544 | 0.762 | 0.725 | 0.690 | 0.708 | **0.684 ± 0.063** | 0.840 ± 0.017 | 0.527 ± 0.119 |
| Latent conv3, 4-bit | 0.679 | 0.668 | 0.542 | 0.764 | 0.722 | 0.686 | 0.705 | **0.681 ± 0.064** | 0.840 ± 0.018 | 0.521 ± 0.119 |
| Latent gap, 8-bit | 0.643 | 0.602 | 0.520 | 0.704 | 0.651 | 0.636 | 0.678 | **0.633 ± 0.055** | 0.865 ± 0.012 | 0.401 ± 0.105 |
| Deployed: wide_qat, conv3, 4-bit | 0.809 | 0.762 | 0.622 | 0.814 | 0.784 | 0.768 | 0.804 | **0.766 ± 0.062** | 0.872 ± 0.014 | 0.660 ± 0.121 |

## 3. Twist mirror confusion (share of twist recordings labelled as the other twist)

| configuration | mirror confusion | twist_cw acc | twist_ccw acc |
|---|---|---|---|
| No replay, train everything | 0.500 ± 0.000 | 0.00 | 1.00 |
| No replay, head only | 0.240 ± 0.118 | 0.51 | 0.97 |
| Raw replay, float32 | 0.182 ± 0.166 | 0.55 | 0.97 |
| Raw replay, int8 | 0.099 ± 0.081 | 0.68 | 0.97 |
| Latent conv3, float32 | 0.062 ± 0.038 | 0.57 | 0.59 |
| Latent conv3, 8-bit | 0.060 ± 0.039 | 0.56 | 0.59 |
| Latent conv3, 4-bit | 0.060 ± 0.039 | 0.56 | 0.58 |
| Latent gap, 8-bit | 0.049 ± 0.038 | 0.38 | 0.43 |
| Deployed: wide_qat, conv3, 4-bit | 0.159 ± 0.084 | 0.58 | 0.91 |
| Policy: conv3, uniform draw, random buffer | 0.059 ± 0.036 | 0.50 | 0.58 |
| Policy: conv3, uniform draw, herding buffer | 0.060 ± 0.037 | 0.51 | 0.58 |
| Policy: conv3, class-balanced draw, random buffer | 0.060 ± 0.038 | 0.56 | 0.58 |
| Policy: conv3, class-balanced draw, herding buffer | 0.060 ± 0.039 | 0.56 | 0.59 |
| Policy: conv4, uniform draw, random buffer | 0.052 ± 0.031 | 0.35 | 0.44 |
| Policy: conv4, uniform draw, herding buffer | 0.046 ± 0.033 | 0.37 | 0.45 |
| Policy: conv4, class-balanced draw, random buffer | 0.051 ± 0.037 | 0.39 | 0.42 |
| Policy: conv4, class-balanced draw, herding buffer | 0.049 ± 0.040 | 0.39 | 0.43 |
| Policy: gap, uniform draw, random buffer | 0.049 ± 0.034 | 0.35 | 0.45 |
| Policy: gap, uniform draw, herding buffer | 0.049 ± 0.032 | 0.35 | 0.45 |
| Policy: gap, class-balanced draw, random buffer | 0.051 ± 0.037 | 0.39 | 0.43 |
| Policy: gap, class-balanced draw, herding buffer | 0.049 ± 0.038 | 0.38 | 0.43 |
| Bits: raw, 8-bit | 0.099 ± 0.081 | 0.68 | 0.97 |
| Bits: raw, 4-bit | 0.080 ± 0.073 | 0.69 | 0.96 |
| Bits: raw, 2-bit | 0.045 ± 0.027 | 0.75 | 0.91 |
| Bits: conv1, 8-bit | 0.084 ± 0.024 | 0.68 | 0.94 |
| Bits: conv1, 4-bit | 0.087 ± 0.031 | 0.66 | 0.92 |
| Bits: conv1, 2-bit | 0.091 ± 0.033 | 0.66 | 0.94 |
| Bits: conv2, 8-bit | 0.081 ± 0.046 | 0.69 | 0.90 |
| Bits: conv2, 4-bit | 0.081 ± 0.050 | 0.69 | 0.89 |
| Bits: conv2, 2-bit | 0.086 ± 0.048 | 0.70 | 0.89 |
| Bits: conv3, 8-bit | 0.060 ± 0.039 | 0.56 | 0.59 |
| Bits: conv3, 4-bit | 0.060 ± 0.039 | 0.56 | 0.58 |
| Bits: conv3, 2-bit | 0.052 ± 0.039 | 0.42 | 0.54 |
| Bits: conv4, 8-bit | 0.049 ± 0.040 | 0.39 | 0.43 |
| Bits: conv4, 4-bit | 0.049 ± 0.038 | 0.38 | 0.42 |
| Bits: conv4, 2-bit | 0.055 ± 0.031 | 0.42 | 0.42 |
| Bits: gap, 8-bit | 0.049 ± 0.038 | 0.38 | 0.43 |
| Bits: gap, 4-bit | 0.048 ± 0.039 | 0.39 | 0.43 |
| Bits: gap, 2-bit | 0.051 ± 0.037 | 0.40 | 0.42 |

## 4. Why conv3, 4-bit, class-balanced draw

- **Split:** with the deployed `wide_qat` model, conv3 at 4 bits (0.766 ± 0.062) ties raw replay at 8 bits (0.771 ± 0.080): the gap is far inside the visitor spread. conv3 stores 749 samples instead of 90, and only the layers after conv3 (5636 of 10,412 parameters) are trained, so training memory and time on the board are smaller.
- **Policy:** with the conv3/conv4/gap buffers, drawing replay samples class-balanced beats uniform drawing by about 3 balanced-accuracy points (conv3 8-bit: 0.685 vs 0.652; gap: 0.636 vs 0.603) and lifts twist_cw from 0.50 to 0.56 at conv3. Herding and random buffer selection tie (within 0.004), so herding is kept because it is deterministic.
- **Bits:** 4-bit latents double the buffer against 8 bits at no measurable cost (conv3: 0.681 vs 0.684); 2 bits loses 3 points at conv3 (0.650) because the taught gestures drop from 0.52 to 0.43.
- **Twists:** the twist pair is the weak spot of every replay configuration. With the deployed model twist_ccw is recognised 91 % of the time but twist_cw only 58 %, and 16 % of twist recordings are given the other twist's label. Latent splits (conv3 and later) have less mirror confusion but also lower twist accuracy overall: their frozen early layers do not separate the two roll directions, so errors spread to other gestures instead.
