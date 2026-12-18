# Scalability Evaluation

The evaluation examines computational cost across three sensor networks and forecasting accuracy across horizons. Additional experiments assess sensitivity to the embedding-field configuration and reuse across downstream architectures.

## Network size and computational cost

Stage I learns the embedding field offline and saves a weekly template for a given sensor network. Stage II retrieves that template during forecasting. The table reports Stage II costs and the storage required for the saved template. See the [computational efficiency benchmark](../README.md#computational-efficiency) for the Stage I pretraining measurements.

| Dataset | Sensors | Stage II predictor parameters | Stage II training, 100 iterations (s) | Stage II full-test-set inference (s) | Inference GPU memory (MiB) | Weekly template storage (MB) | Inference time reduction vs. fastest baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PEMS08 | 170 | 96,641 | 1.090 | 12.659 | 762 | 87.7 | 46.833% |
| METR-LA | 207 | 99,009 | 1.678 | 19.635 | 822 | 106.8 | 67.731% |
| PEMS-BAY | 325 | 106,561 | 2.463 | 25.178 | 1,004 | 167.7 | 68.419% |

The Stage II training batch size is 8, and inference uses batch size 1. From PEMS08 to PEMS-BAY, the sensor count grows by about 91.2% and the predictor parameter count grows by about 10.3%. The increase in parameter count reflects the per-node input mapping. The test sets differ in size, so their total inference times include the effect of different numbers of forecast windows, as well as differences across networks.

**Scaling of the main operations.** Let N be the number of sensors, Pₛ the Stage I support length, P the historical input length, Q the forecast length, and d the hidden dimension. The following are operation counts at fixed batch size and layer count.

| Stage | Operation | Cost |
| --- | --- | --- |
| I | Dense graph aggregation over the support window | O(Pₛ N² d) |
| I | Per-node temporal self-attention | O(N Pₛ² d) |
| I | Local temporal convolution with fixed kernel size | O(N Pₛ d²) |
| II | Per-node encoder and decoder temporal attention | O(N [P² + (P + Q)²] d) |
| II | Weekly template prior lookup | O(N (P + Q) d) |

The dense graph aggregation term is quadratic in N and is incurred in offline Stage I. Stage II attention and prior lookup scale linearly in N for fixed window lengths and embedding dimensions. Weekly template storage also grows linearly with N when the embedding dimension and weekly time grid are fixed.

## Forecast horizon and task coverage

STEFF-TFormer generates the 48 forecast steps in parallel in a single forward pass. On these five-minute benchmarks, horizons 6, 12, 24, and 48 correspond to 30, 60, 120, and 240 minutes. At horizon 48, the model achieves the lowest MAE, RMSE, and MAPE among the compared models on all three benchmarks. Relative to the best baseline for each metric, the reductions in MAE, RMSE, and MAPE are 4.38%, 4.49%, and 4.61% on METR-LA and 4.51%, 7.42%, and 13.64% on PEMS-BAY. METR-LA and PEMS-BAY evaluate traffic speed, and PEMS08 evaluates traffic flow.

## Implementation and validation

In the reported experiments, each dataset is split chronologically into training (70%), validation (10%), and test (20%) subsets. Both stages fit model weights on the training split. Stage I also constructs the weekly template embedding field from the training split. Stage II uses the fixed field during training and evaluation.

At the end of each Stage II epoch, the held-out validation loss is used to update the best checkpoint and adjust the learning rate when progress plateaus. The reported runs used an early-stopping patience of 10 epochs without improvement. The checkpoint with the lowest validation loss is evaluated on the test split after training. Hyperparameter selection for the reported configuration uses validation performance. The METR-LA test-set sensitivity results below characterize the effect of varying individual settings after configuration selection.

All baseline models use 48 input steps and 48 prediction steps, the same data splits, and the same evaluation metrics. Baselines are tuned independently for each dataset. When a previously reported configuration is available for the target dataset, it serves as the starting point for validation-based tuning. Otherwise, a broader search is conducted. Candidate weights are fitted on the training split, the configuration and checkpoint are selected on the validation split, and the test split is reserved for final evaluation.

| Stage | Setting | Reported value |
| --- | --- | --- |
| I | Support period, valid period, and sliding stride | 288, 1, and 1 time steps |
| I | Hidden dimension and embedding dimension | 128 and 64 |
| I | Graph–Time–Precision blocks and temporal attention heads | 4 and 4 |
| I | Random temporal masking probability | 0.25 |
| I | Consistency and batch uniformity loss weights | 0.02 and 0.005 |
| I | Optimizer, initial learning rate, and weight decay | Adam, 0.001, and 0.0001 |
| II | Historical input length and forecast horizon | 48 time steps each |
| II | TemporalFormer hidden dimension and attention heads | 64 and 8 |
| II | Training batch size in the reported experiments | 8 |
| II | Optimizer and initial learning rate | Adam and 0.001 |

The Stage I valid period is the target interval used for period conditioning within the training split. The held-out validation split is used for downstream model selection. To reproduce the training-split protocol with [AlphaTraffic.py](../AlphaTraffic.py), supply only the training-period observations to `--x_path`. For Stage II, set `--batch_size 8` explicitly. The current [main.py](../main.py) training function uses an Adam weight decay of `1e-5`.

For reproduction, the current [main.py](../main.py) entry point passes an early-stopping patience of 50. Set its `early_stop_patience` argument to 10 to match the reported runs. The random masking probability in Stage I is controlled by `drop_prob` in `make_student_mask` in [AlphaTraffic.py](../AlphaTraffic.py). The `--dropout` option controls dropout in the network layers.

## Investigated hyperparameter values (Table R12)

| Stage I setting | Investigated values | Reported configuration |
| --- | --- | ---: |
| Support-period length (Pₛ) | 144, 288, 432 | 288 |
| Valid-period length (Pᵥ) | 1, 3, 6 | 1 |
| Embedding dimension (dₑ) | 32, 64, 128 | 64 |
| Number of encoder blocks (L) | 2, 4, 6 | 4 |
| Random temporal masking probability | 0.10, 0.25, 0.40 | 0.25 |
| Consistency loss weight (λ<sub>con</sub>) | 0.01, 0.02, 0.04 | 0.02 |
| Batch uniformity loss weight (λ<sub>uni</sub>) | 0.0025, 0.005, 0.01 | 0.005 |

<a id="configuration-sensitivity-on-metr-la-table-r11"></a>

## Configuration sensitivity on METR-LA (Table R13)

Each alternative varies one Stage I setting around the reported configuration. The resulting field is used to train and evaluate the downstream predictor under the same protocol. The support-length, embedding-dimension, and encoder-depth rows also appear in the scalability analysis (Table R11).

Each horizon reports **MAE / RMSE / MAPE (%)**. Bold and underlined values mark the best and second-best results, respectively, for each metric and horizon. Predictor parameter counts are included for the configurations reported in Table R11.

| Configuration | Predictor parameters | Horizon 6 | Horizon 12 | Horizon 24 | Horizon 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| STEFF-TFormer (reported configuration) | 99,009 | **3.140** / **6.462** / **8.544** | <ins>3.489</ins> / <ins>7.369</ins> / **9.969** | **3.687** / 7.853 / <ins>10.725</ins> | <ins>3.779</ins> / 8.034 / <ins>10.959</ins> |
| Pₛ = 144 | 99,009 | 3.201 / 6.659 / 8.758 | 3.514 / 7.476 / <ins>10.006</ins> | <ins>3.689</ins> / 7.884 / **10.636** | **3.773** / 8.040 / **10.838** |
| Pₛ = 432 | 99,009 | 3.210 / 6.594 / 8.903 | 3.534 / 7.430 / 10.258 | 3.712 / 7.858 / 10.961 | 3.803 / 8.046 / 11.295 |
| Pᵥ = 3 | — | 3.207 / <ins>6.554</ins> / 9.186 | 3.520 / **7.353** / 10.373 | 3.706 / **7.776** / 10.985 | 3.803 / **7.963** / 11.252 |
| Pᵥ = 6 | — | 3.226 / 6.589 / 9.150 | 3.557 / 7.415 / 10.406 | 3.738 / 7.821 / 11.067 | 3.828 / 7.992 / 11.317 |
| dₑ = 32 | 101,121 | 3.177 / 6.602 / 8.707 | 3.513 / 7.471 / 10.077 | 3.713 / 7.955 / 10.861 | 3.810 / 8.145 / 11.147 |
| dₑ = 128 | 107,265 | 3.215 / 6.646 / 9.205 | 3.523 / 7.414 / 10.396 | 3.713 / 7.848 / 11.065 | 3.805 / 8.018 / 11.262 |
| L = 2 | 99,009 | 3.194 / 6.602 / 9.128 | 3.516 / 7.411 / 10.342 | 3.705 / 7.839 / 11.005 | 3.792 / 7.994 / 11.246 |
| L = 6 | 99,009 | 3.265 / 6.667 / 9.261 | 3.571 / 7.438 / 10.437 | 3.733 / <ins>7.805</ins> / 10.971 | 3.813 / <ins>7.968</ins> / 11.191 |
| Masking probability = 0.10 | — | 3.188 / 6.640 / 9.149 | 3.517 / 7.449 / 10.382 | 3.718 / 7.886 / 11.071 | 3.809 / 8.042 / 11.310 |
| Masking probability = 0.40 | — | 3.215 / 6.647 / 9.040 | 3.540 / 7.464 / 10.270 | 3.722 / 7.866 / 10.921 | 3.807 / 8.014 / 11.182 |
| λ<sub>con</sub> = 0.01 | — | 3.234 / 6.673 / 9.302 | 3.551 / 7.475 / 10.456 | 3.726 / 7.879 / 11.052 | 3.809 / 8.035 / 11.283 |
| λ<sub>con</sub> = 0.04 | — | 3.189 / 6.566 / 8.944 | 3.521 / 7.409 / 10.217 | 3.713 / 7.837 / 10.918 | 3.801 / 7.999 / 11.214 |
| λ<sub>uni</sub> = 0.0025 | — | 3.255 / 6.677 / 9.157 | 3.582 / 7.512 / 10.477 | 3.758 / 7.934 / 11.155 | 3.851 / 8.116 / 11.448 |
| λ<sub>uni</sub> = 0.01 | — | <ins>3.144</ins> / 6.600 / <ins>8.674</ins> | **3.482** / 7.443 / 10.069 | 3.694 / 7.932 / 10.874 | 3.804 / 8.145 / 11.181 |

Across the 15 configurations, 48-step MAE ranges from 3.773 to 3.851. The reported configuration has the lowest MAE at horizons 6 and 24 and the lowest RMSE at horizons 6 and 12. The best values at horizon 48 vary by metric. Reducing dₑ from 64 to 32 halves weekly template storage, with 48-step MAE changing from 3.779 to 3.810. With dₑ set to 32 or 128, a linear projection maps the embeddings to the predictor's 64-dimensional input, accounting for the additional predictor parameters.

## Reuse across forecasting architectures

In the cross-architecture evaluation, the same weekly template field was reused without retraining across 14 forecasting backbones on the same sensor network. Most backbones improved over their corresponding versions without the field, and the gains generally became more pronounced at longer horizons.
