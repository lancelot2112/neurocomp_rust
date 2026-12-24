# MNIST rewiring test

Result (2026-12-24): as driven here, the rewiring rule makes features worse than leaving the
random masks alone, and worse than moving connections at random.

Test accuracy (%), 1,000 kernels, mean +/- standard deviation over 5 seeds:

| Condition | Count readout (no gradients) | Softmax readout |
|---|---|---|
| Rule | 74.92 +/- 1.46 | 93.13 +/- 0.61 |
| Shuffled (rule, random teacher) | 74.39 +/- 2.23 | 92.84 +/- 0.59 |
| Random moves | 80.97 +/- 1.00 | 94.93 +/- 0.24 |
| Off (fixed random masks) | 80.09 +/- 0.69 | 95.53 +/- 0.23 |
| Balanced (search on 1 in 9 inhibited images) | 81.92 +/- 0.57 | 95.35 +/- 0.27 |
| StrengthenOnly | 78.58 +/- 0.94 | 95.49 +/- 0.08 |
| Compete (no labels) | 75.62 +/- 1.72 | 93.53 +/- 0.30 |
| Raw pixels, no kernels | 84.27 | 91.81 |

Accuracy against the number of images used for rewiring (4 connections, threshold 1, 4 seeds):

| Images | Rule: count / softmax | Balanced: count / softmax |
|---|---|---|
| 0 | 78.54 / 95.51 | 78.54 / 95.51 |
| 100 | 77.00 / 93.56 | 80.70 / 95.75 |
| 1,000 | 78.29 / 93.69 | 81.77 / 95.50 |
| 10,000 | 75.32 / 93.51 | 81.92 / 95.32 |
| 60,000 | 75.24 / 93.26 | 81.94 / 95.40 |

## Setup

- 28x28 images, pixel on at 128 or more, cut into 36 overlapping 8x8 patches (one `u64` each).
- Each kernel has one mask on one patch, a fixed connection count and a fixed threshold.
- The learning step is `SimpleKernel::try_fire`, unmodified. Using the label as `inhibit` is a
  choice made for this test; the crate does not define how labels enter.
- Connections and threshold were tuned per condition on 10,000 held-out training images, then
  retrained on all 60,000 and scored once per seed on the 10,000 test images.
- Balanced, StrengthenOnly and Compete were added after the first small run showed the rule losing.
- Every condition's best setting had the fewest connections in the grid (4).

## Run

    cargo run --release --example mnist_rewiring -- <mnist dir> 1000 5
    cargo run --release --example mnist_rewiring -- <mnist dir> 1000 4 curve
