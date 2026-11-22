# B1 host results (learning budget 98304 B)

All numbers: firmware learner compiled for the host, 7 visitors, mean ± std across visitors.

## Memory wall (learning memory with an empty replay buffer, float32 SGD+momentum)

| split | trainable params | weights | grads | momentum | activations | new raw | total | fits |
|---|---|---|---|---|---|---|---|---|
| raw | 10412 | 41648 | 41648 | 41648 | 12320 | 3072 | 140336 | yes |
| conv1 | 9916 | 39664 | 39664 | 39664 | 10784 | 3072 | 132848 | yes |
| conv2 | 7972 | 31888 | 31888 | 31888 | 7712 | 3072 | 106448 | yes |
| conv3 | 5636 | 22544 | 22544 | 22544 | 6176 | 3072 | 76880 | yes |
| conv4 | 980 | 3920 | 3920 | 3920 | 5152 | 3072 | 19984 | yes |
| gap | 980 | 3920 | 3920 | 3920 | 1120 | 3072 | 15952 | yes |

## Task 2 — forgetting without replay (unbounded budget, host only)

| trainable from | balanced | old | taught | mirror conf. |
|---|---|---|---|---|
| raw | 0.118 ± 0.031 | 0.050 ± 0.032 | 0.187 ± 0.034 | 0.500 ± 0.000 |
| conv1 | 0.107 ± 0.015 | 0.039 ± 0.017 | 0.174 ± 0.018 | 0.500 ± 0.000 |
| conv2 | 0.145 ± 0.020 | 0.085 ± 0.027 | 0.205 ± 0.036 | 0.487 ± 0.032 |
| conv3 | 0.373 ± 0.036 | 0.342 ± 0.082 | 0.403 ± 0.085 | 0.348 ± 0.125 |
| conv4 | 0.487 ± 0.041 | 0.516 ± 0.085 | 0.458 ± 0.097 | 0.237 ± 0.116 |
| gap | 0.486 ± 0.041 | 0.514 ± 0.086 | 0.458 ± 0.097 | 0.240 ± 0.118 |

## Task 3 — raw vs latent replay (float32 storage, class-balanced draw, herding)

| split | capacity | balanced | old | taught |
|---|---|---|---|---|
| raw | - | does not fit | does not fit | does not fit |
| conv1 | - | does not fit | does not fit | does not fit |
| conv2 | - | does not fit | does not fit | does not fit |
| conv3 | 20 | 0.686 ± 0.065 | 0.823 ± 0.022 | 0.549 ± 0.122 |
| conv4 | 50 | 0.636 ± 0.057 | 0.859 ± 0.013 | 0.412 ± 0.109 |
| gap | 426 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.402 ± 0.105 |
| raw (int8 input) | - | does not fit | does not fit | does not fit |

### Replay policies (int8 latents)

| split | draw | buffer selection | balanced | old | taught |
|---|---|---|---|---|---|
| conv3 | uniform | random | 0.690 ± 0.068 | 0.843 ± 0.015 | 0.537 ± 0.128 |
| conv3 | uniform | herding | 0.688 ± 0.068 | 0.828 ± 0.018 | 0.548 ± 0.130 |
| conv3 | class-balanced | random | 0.688 ± 0.066 | 0.840 ± 0.017 | 0.535 ± 0.126 |
| conv3 | class-balanced | herding | 0.685 ± 0.065 | 0.838 ± 0.019 | 0.532 ± 0.120 |
| conv4 | uniform | random | 0.615 ± 0.052 | 0.870 ± 0.012 | 0.360 ± 0.101 |
| conv4 | uniform | herding | 0.618 ± 0.053 | 0.867 ± 0.013 | 0.368 ± 0.102 |
| conv4 | class-balanced | random | 0.632 ± 0.058 | 0.865 ± 0.012 | 0.399 ± 0.112 |
| conv4 | class-balanced | herding | 0.634 ± 0.057 | 0.864 ± 0.013 | 0.403 ± 0.108 |
| gap | uniform | random | 0.603 ± 0.052 | 0.871 ± 0.013 | 0.335 ± 0.100 |
| gap | uniform | herding | 0.603 ± 0.053 | 0.870 ± 0.013 | 0.335 ± 0.101 |
| gap | class-balanced | random | 0.636 ± 0.060 | 0.863 ± 0.013 | 0.409 ± 0.116 |
| gap | class-balanced | herding | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.401 ± 0.105 |

## Task 4a — replay quantisation

| split | bits | entry bytes | capacity | balanced | old | taught |
|---|---|---|---|---|---|---|
| raw | 32 | 1537 | - | does not fit | does not fit | does not fit |
| conv1 | 32 | 2049 | - | does not fit | does not fit | does not fit |
| conv2 | 32 | 1537 | - | does not fit | does not fit | does not fit |
| conv3 | 32 | 1025 | 20 | 0.686 ± 0.065 | 0.823 ± 0.022 | 0.549 ± 0.122 |
| conv4 | 32 | 1537 | 50 | 0.636 ± 0.057 | 0.859 ± 0.013 | 0.412 ± 0.109 |
| gap | 32 | 193 | 426 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.402 ± 0.105 |
| raw | 8 | 385 | - | does not fit | does not fit | does not fit |
| conv1 | 8 | 513 | - | does not fit | does not fit | does not fit |
| conv2 | 8 | 385 | - | does not fit | does not fit | does not fit |
| conv3 | 8 | 257 | 83 | 0.685 ± 0.065 | 0.838 ± 0.019 | 0.532 ± 0.120 |
| conv4 | 8 | 385 | 203 | 0.634 ± 0.057 | 0.864 ± 0.013 | 0.403 ± 0.108 |
| gap | 8 | 49 | 1680 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.401 ± 0.105 |
| raw | 4 | 195 | - | does not fit | does not fit | does not fit |
| conv1 | 4 | 259 | - | does not fit | does not fit | does not fit |
| conv2 | 4 | 195 | - | does not fit | does not fit | does not fit |
| conv3 | 4 | 131 | 163 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| conv4 | 4 | 195 | 401 | 0.633 ± 0.055 | 0.866 ± 0.012 | 0.401 ± 0.106 |
| gap | 4 | 27 | 3049 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.401 ± 0.105 |
| raw | 2 | 99 | - | does not fit | does not fit | does not fit |
| conv1 | 2 | 131 | - | does not fit | does not fit | does not fit |
| conv2 | 2 | 99 | - | does not fit | does not fit | does not fit |
| conv3 | 2 | 67 | 319 | 0.652 ± 0.058 | 0.870 ± 0.013 | 0.435 ± 0.112 |
| conv4 | 2 | 99 | 791 | 0.641 ± 0.057 | 0.859 ± 0.013 | 0.422 ± 0.109 |
| gap | 2 | 15 | 4096 | 0.635 ± 0.057 | 0.864 ± 0.013 | 0.405 ± 0.108 |

## Task 4b — pruning + QAT vs selective training of the wide net (same budget)

| model | split | bits | trainable params | capacity | balanced | old | taught |
|---|---|---|---|---|---|---|---|
| wide | raw | 8 | 10412 | - | does not fit | does not fit | does not fit |
| wide | raw | 4 | 10412 | - | does not fit | does not fit | does not fit |
| wide | conv3 | 8 | 5636 | 83 | 0.685 ± 0.065 | 0.838 ± 0.019 | 0.532 ± 0.120 |
| wide | conv3 | 4 | 5636 | 163 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| wide | gap | 8 | 980 | 1680 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.401 ± 0.105 |
| wide | gap | 4 | 980 | 3049 | 0.633 ± 0.055 | 0.865 ± 0.012 | 0.401 ± 0.105 |
| pruned67 | raw | 8 | 4974 | 68 | 0.692 ± 0.083 | 0.810 ± 0.014 | 0.574 ± 0.171 |
| pruned67 | raw | 4 | 4974 | 135 | 0.694 ± 0.074 | 0.833 ± 0.016 | 0.556 ± 0.161 |
| pruned67 | conv3 | 8 | 2708 | 346 | 0.619 ± 0.071 | 0.760 ± 0.022 | 0.478 ± 0.143 |
| pruned67 | conv3 | 4 | 2708 | 673 | 0.619 ± 0.072 | 0.760 ± 0.021 | 0.478 ± 0.141 |
| pruned67 | gap | 8 | 660 | 2621 | 0.603 ± 0.067 | 0.784 ± 0.024 | 0.422 ± 0.130 |
| pruned67 | gap | 4 | 660 | 4096 | 0.604 ± 0.067 | 0.785 ± 0.023 | 0.422 ± 0.130 |
| wide_qat | raw | 8 | 10412 | - | does not fit | does not fit | does not fit |
| wide_qat | raw | 4 | 10412 | - | does not fit | does not fit | does not fit |
| wide_qat | conv3 | 8 | 5636 | 83 | 0.765 ± 0.062 | 0.862 ± 0.017 | 0.668 ± 0.122 |
| wide_qat | conv3 | 4 | 5636 | 163 | 0.765 ± 0.062 | 0.867 ± 0.016 | 0.663 ± 0.122 |
| wide_qat | gap | 8 | 980 | 1680 | 0.711 ± 0.064 | 0.893 ± 0.008 | 0.528 ± 0.129 |
| wide_qat | gap | 4 | 980 | 3049 | 0.711 ± 0.064 | 0.894 ± 0.008 | 0.528 ± 0.129 |

## Recipe ablations (split conv3, 4-bit)

| knob | value | balanced | old | taught |
|---|---|---|---|---|
| lr | 0.001 | 0.669 ± 0.065 | 0.814 ± 0.029 | 0.525 ± 0.128 |
| lr | 0.0003 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| lr | 0.0001 | 0.604 ± 0.059 | 0.870 ± 0.013 | 0.337 ± 0.115 |
| steps | 30 | 0.636 ± 0.064 | 0.861 ± 0.013 | 0.410 ± 0.124 |
| steps | 60 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| steps | 120 | 0.696 ± 0.070 | 0.822 ± 0.022 | 0.570 ± 0.138 |
| aug | 0 | 0.684 ± 0.067 | 0.835 ± 0.017 | 0.533 ± 0.126 |
| aug | 1 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| imprint | 0 | 0.537 ± 0.014 | 0.899 ± 0.002 | 0.175 ± 0.029 |
| imprint | 1 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| b_rep | 4 | 0.645 ± 0.058 | 0.743 ± 0.040 | 0.547 ± 0.108 |
| b_rep | 12 | 0.682 ± 0.064 | 0.840 ± 0.019 | 0.524 ± 0.119 |
| b_rep | 24 | 0.655 ± 0.062 | 0.864 ± 0.012 | 0.447 ± 0.119 |
