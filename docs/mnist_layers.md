# Connection memory and stacked layers on MNIST

Result (2026-12-25, UTC): connections with a strength, trained by competition instead of labels, give a
small but repeatable gain over random connections. Stacking layers does not yet beat one wider layer.

Test accuracy (%) with the softmax readout, mean +/- standard deviation over 8 seeds:

| Kernels read | Off (fixed random) | CompeteRandom (random moves) | Compete |
|---|---|---|---|
| Layer 1 (2,304) | 96.75 +/- 0.10 | 96.42 +/- 0.17 | 97.07 +/- 0.07 |
| Layer 2 (2,048) | 96.42 +/- 0.07 | 95.96 +/- 0.19 | 96.60 +/- 0.11 |
| Layer 3 (2,048) | 94.65 +/- 0.28 | 93.98 +/- 0.18 | 95.15 +/- 0.20 |
| All three layers (6,400) | 97.02 +/- 0.10 | 96.75 +/- 0.13 | 97.34 +/- 0.11 |
| One wide layer (6,912) | 97.33 +/- 0.06 | 97.11 +/- 0.09 | 97.48 +/- 0.08 |

With the gradient-free count readout, Compete does not help on layer 1 (78.94 against 78.94 for Off).

First run, 3 seeds, softmax readout, label-driven conditions:

| Kernels read | Off | Random | NoMemory | Memory | Shuffled labels |
|---|---|---|---|---|---|
| Layer 1 | 96.67 | 96.72 | 96.59 | 96.25 | 96.72 |
| Layer 2 | 96.40 | 95.66 | 91.93 | 96.38 | 96.20 |
| Layer 3 | 94.63 | 90.50 | 74.91 | 93.84 | 93.58 |
| All three | 96.96 | 96.87 | 96.43 | 96.98 | 97.03 |

- Without memory, each layer is much worse than the one below. Memory stops that collapse.
- Labels add nothing: Memory with shuffled labels scores about the same.

## Limits

- The competing kernels hardly move: about 1 move per kernel in layer 1, under 1 above it. The chosen
  layer 2 setting needs all 4 of 4 connections active to fire, so a firing kernel has no unused
  connection to move and cannot learn. The upper layers are therefore close to random.
- CompeteRandom and the wide-layer comparison were added after the first run looked promising.
- The softmax readout is trained with gradients. Only the kernels learn without them.
- Settings were tuned per condition on 20,000 training and 10,000 held-out training images. Final runs
  train on all 60,000 and score on the 10,000 test images.

## Run

    cargo run --release --example mnist_layers -- <mnist dir> 3
    cargo run --release --example mnist_layers -- <mnist dir> 8 Off Compete CompeteRandom
