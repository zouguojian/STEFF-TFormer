# Quantitative Analysis of the Weekly Template Embedding Field

We examine how distances between weekly template embeddings relate to differences in observed traffic speed across sensors at a fixed time and across time slots at a fixed sensor.

## Spatial analysis (Table R9)

For each of the two slots used in the spatial visualization (Monday 07:30 and Friday 18:00), we evaluate all 21,321 unordered pairs of the 207 METR-LA sensors. For each pair, the traffic-speed difference is the absolute difference between the sensors' mean speeds at the specified day of the week and time slot in the training period. The embedding distance is the Euclidean distance between their corresponding 64-dimensional weekly template embeddings.

Within each slot, we independently min–max normalize the speed differences and embedding distances. We sort the pairs by normalized speed difference, divide them into ten groups (G1–G10), and report the mean of each normalized quantity per group.

**Table R9.** Spatial association between traffic-speed differences and embedding distances (normalized group means).

| Group | Mon. 07:30 speed difference | Mon. 07:30 embedding distance | Fri. 18:00 speed difference | Fri. 18:00 embedding distance |
| :--- | ---: | ---: | ---: | ---: |
| G1 | 0.0148 | 0.3931 | 0.0242 | 0.3886 |
| G2 | 0.0459 | 0.4129 | 0.0749 | 0.4023 |
| G3 | 0.0826 | 0.4372 | 0.1293 | 0.4195 |
| G4 | 0.1289 | 0.4123 | 0.1864 | 0.4318 |
| G5 | 0.1960 | 0.4398 | 0.2497 | 0.4724 |
| G6 | 0.2838 | 0.4764 | 0.3205 | 0.5089 |
| G7 | 0.3750 | 0.5296 | 0.3968 | 0.5577 |
| G8 | 0.4753 | 0.5875 | 0.4858 | 0.6176 |
| G9 | 0.5875 | 0.6448 | 0.5968 | 0.6792 |
| G10 | 0.7649 | 0.7458 | 0.7704 | 0.7791 |

## Temporal analysis (Table R10)

We use the same representative sensor as in the temporal visualization. For Monday and Wednesday, we form all 41,328 unordered pairs of the 288 five-minute slots within each day. For each pair, we compute the absolute difference between the training-period mean speeds for the two slots and the Euclidean distance between their template embeddings. We apply the same independent normalization and grouping procedure separately for each day.

**Table R10.** Temporal association between traffic-speed differences and embedding distances (normalized group means).

| Group | Monday speed difference | Monday embedding distance | Wednesday speed difference | Wednesday embedding distance |
| :--- | ---: | ---: | ---: | ---: |
| G1 | 0.0102 | 0.0942 | 0.0121 | 0.1251 |
| G2 | 0.0363 | 0.1159 | 0.0389 | 0.1448 |
| G3 | 0.0858 | 0.1698 | 0.0766 | 0.1899 |
| G4 | 0.1474 | 0.1955 | 0.1287 | 0.2276 |
| G5 | 0.1861 | 0.2354 | 0.1776 | 0.2388 |
| G6 | 0.2212 | 0.2753 | 0.2180 | 0.2634 |
| G7 | 0.2862 | 0.3292 | 0.2563 | 0.2973 |
| G8 | 0.3633 | 0.4178 | 0.3180 | 0.3665 |
| G9 | 0.4613 | 0.5028 | 0.4264 | 0.4485 |
| G10 | 0.6386 | 0.6628 | 0.6199 | 0.6550 |

## Main findings

- **Across sensors:** The mean embedding distance generally rises with the difference in observed speed. It increases at every group boundary on Friday and shows one local decrease on Monday (G3 to G4). From G1 to G10, it rises from 0.3931 to 0.7458 on Monday and from 0.3886 to 0.7791 on Friday.
- **Across time slots:** The mean embedding distance increases monotonically across the ten groups on both days, rising from 0.0942 to 0.6628 on Monday and from 0.1251 to 0.6550 on Wednesday.
- **Interpretation:** These grouped trends support that weekly template distances reflect observed speed differences across sensors at a fixed weekly slot and across slots for the same sensor. They complement the spatial and temporal visualizations for the evaluated slots and sensor.
