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
| A | Adjacency matrix of the sensor network, with shape N × N. |
| T, N, D | Number of time samples, sensor nodes, and input features, respectively. |
| P<sub>s</sub>, P<sub>v</sub> | Number of time steps in the preceding support period and the queried valid period, respectively. |
| P, Q | Number of historical input steps and future prediction steps in downstream forecasting, respectively. |
| d<sub>e</sub> | Dimension of each node-wise embedding. |
| 𝒬, T<sub>q</sub> | Ordered set of queried intervals and the number of intervals in that set, respectively. |
| S | Number of intra-day time slots. |
| π<sub>t</sub><sup>val</sup> | Descriptor of the temporal position and duration of the valid period for query t. |
| 𝒵<sub>t</sub> | Matrix of node-wise embeddings for query t, with shape N × d<sub>e</sub>. |
| ℰ<sup>dyn</sup> | Dynamic embedding field, with shape T<sub>q</sub> × N × d<sub>e</sub>. |
| ℰ<sup>week</sup> | Weekly template embedding field, with shape 7 × S × N × d<sub>e</sub>. The axes index day of the week, intra-day time slot, sensor node, and embedding dimension. |
| 𝒫<sub>t</sub><sup>his</sup>, 𝒫<sub>t</sub><sup>fut</sup> | Historical and future prior sequences retrieved from ℰ<sup>week</sup> for forecast instance t, respectively. |

In the manuscript, *weekly template prior* refers to embeddings retrieved from ℰ<sup>week</sup> for use in Stage II.
