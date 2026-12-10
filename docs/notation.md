# Key Terms and Notation

This glossary summarizes the terminology and notation used in the STEFF-TFormer manuscript. Stage I learns the embedding fields. Stage II uses the weekly template field to guide traffic forecasting.

## Key terms

| Term | Definition |
| --- | --- |
| Spatiotemporal Embedding Field | A reusable latent representation of traffic states across sensor nodes and queried intervals. It comprises the dynamic embedding field and the weekly template embedding field. |
| Dynamic embedding field | Chronologically ordered node-wise embeddings that describe the evolution of network-wide traffic states. |
| Weekly template embedding field | Node-wise embeddings averaged by day of the week and intra-day time slot to provide reusable periodic priors. |
| STEFF | Spatiotemporal Embedding Field Foundation, the Stage-I component that learns the embedding fields. |
| TemporalFormer | The Stage-II encoder–decoder that combines historical observations with priors retrieved from the weekly template embedding field. |
| STEFF-TFormer | The complete two-stage framework combining STEFF with prior-guided TemporalFormer. |

## Mathematical notation

| Symbol | Definition |
| --- | --- |
| $\mathrm{A}$ | Adjacency matrix of the sensor network, $\mathrm{A}\in\mathbb{R}^{N\times N}$. |
| $T, N, D$ | Number of time samples, sensor nodes, and input features, respectively. |
| $P_s, P_v$ | Number of time steps in the preceding support period and the queried valid period, respectively. |
| $P, Q$ | Number of historical input steps and future prediction steps in downstream forecasting, respectively. |
| $d_e$ | Dimension of each node-wise embedding. |
| $\mathcal{Q}, T_q$ | Ordered set of queried intervals and the number of intervals in that set, $T_q=\lvert\mathcal{Q}\rvert$. |
| $S$ | Number of intra-day time slots. |
| $\pi_t^{val}$ | Descriptor of the temporal position and duration of the valid period for query $t$. |
| $\mathcal{Z}_t$ | Node-wise embeddings for query $t$, $\mathcal{Z}_t\in\mathbb{R}^{N\times d_e}$. |
| $\mathcal{E}^{dyn}$ | Dynamic embedding field, $\mathcal{E}^{dyn}\in\mathbb{R}^{T_q\times N\times d_e}$. |
| $\mathcal{E}^{week}$ | Weekly template embedding field, $\mathcal{E}^{week}\in\mathbb{R}^{7\times S\times N\times d_e}$. Its axes index day of the week, intra-day time slot, sensor node, and embedding dimension. |
| $\mathcal{P}_t^{his},\,\mathcal{P}_t^{fut}$ | Historical and future prior sequences retrieved from $\mathcal{E}^{week}$ for forecast instance $t$, respectively. |

In the manuscript, *weekly template prior* refers to embeddings retrieved from $\mathcal{E}^{week}$ for use in Stage II.
