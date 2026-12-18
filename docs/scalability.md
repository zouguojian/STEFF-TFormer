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

The table lists the settings reported for the two stages. The training split is used to fit the models and construct the weekly template embedding field. The template is held fixed during downstream training and evaluation. Stage II uses validation loss to schedule learning-rate reductions, stop training, and select the checkpoint with the lowest validation loss. The test split is reserved for final evaluation.

| Stage | Setting | Reported value |
| --- | --- | --- |
| I | Support period, valid period, and sliding stride | 288, 1, and 1 time steps |
| I | Hidden dimension and embedding dimension | 128 and 64 |
| I | Graph–Time–Precision blocks and temporal attention heads | 4 and 4 |
| I | Consistency and batch uniformity loss weights | 0.02 and 0.005 |
| I | Optimizer, initial learning rate, and weight decay | Adam, 0.001, and 0.0001 |
| II | Historical input length and forecast horizon | 48 time steps each |
| II | TemporalFormer hidden dimension and attention heads | 64 and 8 |
| II | Training batch size in the reported experiments | 8 |
| II | Optimizer and initial learning rate | Adam and 0.001 |

The Stage I valid period is the target interval used for period conditioning within the training split. The held-out validation split is used for downstream model selection. To reproduce the training-split protocol with [AlphaTraffic.py](../AlphaTraffic.py), supply only the training-period observations to `--x_path`. For Stage II, set `--batch_size 8` explicitly. The current [main.py](../main.py) training function uses an Adam weight decay of `1e-5`.

The tested values and corresponding forecasting metrics for the three Stage I settings varied on METR-LA appear in the next section.

## Configuration sensitivity on METR-LA (Table R11)

Each experiment varies one Stage I setting: the support-period length (Pₛ = 144, 288, or 432), the embedding dimension (dₑ = 32, 64, or 128), or the number of Graph–Time–Precision encoder layers (L = 2, 4, or 6). The resulting field is used to train the downstream predictor under the same procedure.

Each horizon column reports **MAE / RMSE / MAPE (%)**.

| Configuration | Predictor parameters | Horizon 6 | Horizon 12 | Horizon 24 | Horizon 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default (Pₛ = 288, dₑ = 64, L = 4) | 99,009 | 3.140 / 6.462 / 8.544 | 3.489 / 7.369 / 9.969 | 3.687 / 7.853 / 10.725 | 3.779 / 8.034 / 10.959 |
| Pₛ = 144 | 99,009 | 3.201 / 6.659 / 8.758 | 3.514 / 7.476 / 10.006 | 3.689 / 7.884 / 10.636 | 3.773 / 8.040 / 10.838 |
| Pₛ = 432 | 99,009 | 3.210 / 6.594 / 8.903 | 3.534 / 7.430 / 10.258 | 3.712 / 7.858 / 10.961 | 3.803 / 8.046 / 11.295 |
| dₑ = 32 | 101,121 | 3.177 / 6.602 / 8.707 | 3.513 / 7.471 / 10.077 | 3.713 / 7.955 / 10.861 | 3.810 / 8.145 / 11.147 |
| dₑ = 128 | 107,265 | 3.215 / 6.646 / 9.205 | 3.523 / 7.414 / 10.396 | 3.713 / 7.848 / 11.065 | 3.805 / 8.018 / 11.262 |
| L = 2 | 99,009 | 3.194 / 6.602 / 9.128 | 3.516 / 7.411 / 10.342 | 3.705 / 7.839 / 11.005 | 3.792 / 7.994 / 11.246 |
| L = 6 | 99,009 | 3.265 / 6.667 / 9.261 | 3.571 / 7.438 / 10.437 | 3.733 / 7.805 / 10.971 | 3.813 / 7.968 / 11.191 |

Across the evaluated configurations, 48-step MAE ranges from 3.773 to 3.813. Reducing dₑ from 64 to 32 halves weekly template storage, with 48-step MAE changing from 3.779 to 3.810. Reducing L from 4 to 2 changes 48-step MAE from 3.779 to 3.792. With dₑ set to 32 or 128, a linear projection maps the embeddings to the predictor's 64-dimensional input, accounting for the additional predictor parameters in those configurations.

## Reuse across forecasting architectures

In the cross-architecture evaluation, the same weekly template field was reused without retraining across 14 forecasting backbones on the same sensor network. Most backbones improved over their corresponding versions without the field, and the gains generally became more pronounced at longer horizons.
