# Priming, plateaus and anti-Hebbian learning on MNIST

Result (2026-12-25, UTC): priming is the useful one. With it, learned wiring beats matched random wiring
by 1.4 to 4 points, and the gradient-free readout improves by about 7 points on layer 1. Plateaus add
little. Anti-Hebbian learning for the runner-up hurts. Three layers still do not beat one wide layer.

All runs use label-free competition (`Compete`). Test accuracy (%), mean of 4 seeds; most standard
deviations are 0.05 to 0.6. Each cell is count readout (no gradients) / softmax readout.

| Condition | Layer 1 | Layer 2 | Layer 3 | All three | One wide layer |
|---|---|---|---|---|---|
| Compete (8 seeds, from mnist_layers.md) | 78.9 / 97.07 | 77.8 / 96.60 | 61.3 / 95.15 | 76.9 / 97.34 | 79.1 / 97.48 |
| + priming | 86.1 / 97.03 | 82.8 / 97.07 | 82.1 / 95.47 | 84.4 / 97.27 | 86.4 / 97.42 |
| + plateau | 78.9 / 97.03 | 78.0 / 96.69 | 60.8 / 95.12 | 76.8 / 97.35 | 79.1 / 97.44 |
| + anti | 81.0 / 96.67 | 72.1 / 95.61 | 25.4 / 40.96 | 77.5 / 96.70 | 81.3 / 97.26 |
| + plateau + priming | 87.1 / 96.96 | 82.8 / 96.80 | 82.6 / 95.12 | 85.0 / 97.12 | 87.5 / 97.36 |
| + anti + priming | 84.9 / 95.92 | 82.5 / 96.02 | 81.1 / 94.12 | 83.9 / 96.43 | 85.5 / 97.07 |
| + anti + plateau | 81.0 / 96.67 | 72.4 / 95.56 | 26.9 / 44.45 | 77.3 / 96.67 | 81.3 / 97.26 |
| + all three | 84.9 / 96.10 | 82.2 / 96.10 | 80.5 / 94.11 | 83.5 / 96.42 | 85.5 / 97.06 |

Controls:

| Condition | Layer 1 | Layer 2 | Layer 3 | All three | One wide layer |
|---|---|---|---|---|---|
| Fixed random + priming | 83.1 / 95.58 | 81.7 / 94.62 | 79.8 / 91.83 | 83.3 / 95.47 | 83.7 / 96.80 |
| Random moves + priming | 83.5 / 95.01 | 81.6 / 94.52 | 79.8 / 91.23 | 83.1 / 95.12 | 84.6 / 96.56 |
| Random moves + plateau | 80.1 / 96.33 | 74.7 / 95.88 | 58.2 / 94.01 | 73.8 / 96.69 | 81.0 / 97.08 |
| Random moves + anti | 79.7 / 96.29 | 73.3 / 95.84 | 52.4 / 87.49 | 75.1 / 96.48 | 80.2 / 97.08 |
| Random moves + plateau + priming | 78.9 / 95.78 | 82.1 / 94.80 | 80.5 / 91.95 | 81.6 / 95.80 | 79.4 / 96.65 |
| Random moves + all three | 83.7 / 95.59 | 80.7 / 95.00 | 80.0 / 91.83 | 82.8 / 95.50 | 84.4 / 96.67 |

Raw pixels score 84.27 with the count readout and 91.81 with softmax.

## What each switch does

- **priming**: per image, each location shifts its temperature until about a target share of its kernels
  fires (5, 10, 20 or 40%, tuned). It is a function of the input, so it also applies when reading.
- **plateau**: the best match learns from half its threshold, even if it does not fire.
- **anti**: if the second-best kernel at a location fires, it is inhibited and searches.

## Reading the results

- Priming alone does not raise the best softmax score. It helps because layer 1 fires about 12% of its
  kernels instead of 46%, and layer 2 now matches layer 1.
- Upper layers still move only about 0 to 2 connections per kernel, so they learn very little.
- Priming and plateaus were the author's ideas; how they are implemented here is one choice of many.
  Only one anti-Hebbian schedule was tried.
- Settings were tuned per condition on training images, by softmax score, as in mnist_layers.md.

## Run

    cargo run --release --example mnist_layers -- <mnist dir> 4 Compete+priming Off+priming CompeteRandom+priming
