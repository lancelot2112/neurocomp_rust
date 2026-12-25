# Shifted and rotated MNIST

Result (2026-12-25, UTC): on digits shifted by up to 4 pixels and rotated by up to 30 degrees, three stacked
layers beat one wide layer when priming is off (86.72 against 84.07). Learned wiring beats random wiring.
With priming, the wide layer is still ahead, and it ties the best stacked score.

Shift and rotation together. Test accuracy (%), softmax readout, mean +/- standard deviation, 4 seeds:

| Condition | Layer 1 | Layer 2 | Layer 3 | All three (6,400) | One wide layer (6,912) |
|---|---|---|---|---|---|
| Off | 79.00 +/- 0.41 | 81.03 +/- 0.26 | 74.70 +/- 0.43 | 85.53 +/- 0.31 | 83.58 +/- 0.31 |
| CompeteRandom | 77.50 +/- 0.30 | 80.26 +/- 0.24 | 77.17 +/- 0.38 | 85.19 +/- 0.19 | 83.02 +/- 0.30 |
| Compete | 80.49 +/- 0.28 | 82.56 +/- 0.23 | 76.21 +/- 0.31 | 86.72 +/- 0.34 | 84.07 +/- 0.19 |
| Off+priming | 74.01 +/- 0.63 | 68.90 +/- 0.51 | 60.88 +/- 0.85 | 78.29 +/- 0.49 | 81.34 +/- 0.40 |
| CompeteRandom+priming | 71.89 +/- 0.70 | 68.24 +/- 0.48 | 59.04 +/- 0.54 | 77.42 +/- 0.50 | 80.21 +/- 0.51 |
| Compete+priming | 82.32 +/- 0.27 | 79.38 +/- 0.41 | 71.41 +/- 0.37 | 86.02 +/- 0.08 | 86.86 +/- 0.16 |
| Compete+plateau+priming | 82.28 +/- 0.31 | 79.16 +/- 0.82 | 71.73 +/- 0.63 | 86.09 +/- 0.05 | 86.81 +/- 0.34 |
| Compete+priming1 (layer 1 only) | 82.32 +/- 0.27 | 79.72 +/- 0.32 | 72.66 +/- 0.29 | 86.31 +/- 0.06 | 86.86 +/- 0.16 |

Raw pixels: 44.84 softmax, 42.18 count. The count readout stays at 30 to 48% for every condition, so the
gradient-free readout fails on this task.

Stacked against wide, softmax readout:

| Images | Off | Compete | Compete+priming1 |
|---|---|---|---|
| Shift only | 90.74 / 90.54 | 91.81 / 90.86 | 91.00 / 91.47 |
| Rotate only | 95.19 / 95.45 | 95.60 / 95.79 | 95.64 / 95.79 |
| Both | 85.53 / 83.58 | 86.72 / 84.07 | 86.31 / 86.86 |

Depth helps most when shift and rotation are combined, and even fixed random wiring gains from it.

Each image is moved once, at random. Test images get their own random moves.

    cargo run --release --example mnist_layers -- <mnist dir> 4 shift=4 rotate=30 Off Compete Compete+priming
