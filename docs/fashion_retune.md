# Retuning on Fashion-MNIST

## Plan, committed before scoring

Question: did learned wiring fail on Fashion-MNIST in `confirmation.md` because the settings came from digits?

- **Images:** Fashion-MNIST, shifted by up to 4 pixels and rotated by up to 30 degrees, as before.
- **Tuning:** the same grid for every condition, on the 60,000 training images only: learn from 20,000, score on
  10,000 held out. Accuracy here varies more between seeds than on digits, so each setting is averaged over 3 seeds.
- **Final score:** once per condition on the 10,000 test images, with 8 new seeds, 200 to 207. These test images
  were scored once before with the digit settings. No setting was chosen from that.
- **Claims and pass mark:** the three claims of `confirmation.md`, same confidence interval rule. Claim 3, learned
  wiring beats random moves, answers the question.
- `Off` is added for description only.

## Results (2026-12-25, UTC)

None of the claims passes. Retuning did not fix it, so the digit settings were not the main cause.

| Stacked `Compete+separate` against | Mean paired difference, 95% confidence interval | Seeds won |
|---|---|---|
| Claim 1: stacked Compete | +0.16 [-0.26, +0.57] | 5 of 8 |
| Claim 2: wide Compete+separate+priming | -0.27 [-1.18, +0.63] | 4 of 8 |
| Claim 3: stacked CompeteRandom+separate | -0.44 [-1.17, +0.29] | 3 of 8 |

Accuracy (%), softmax readout, mean +/- standard deviation over 8 seeds:

| Condition | Layer 1 | Moves per kernel, layer 1 | Stacked | Wide |
|---|---|---|---|---|
| Compete+separate | 61.95 +/- 0.81 | 4 | 65.33 +/- 0.95 | 64.34 +/- 0.77 |
| Compete | 61.64 +/- 0.87 | 0 | 65.17 +/- 1.05 | 63.85 +/- 0.79 |
| Compete+separate+priming | 62.64 +/- 0.65 | 112 | 63.46 +/- 0.54 | 65.60 +/- 0.41 |
| CompeteRandom+separate | 61.60 +/- 0.81 | 5 | 65.77 +/- 0.52 | 64.10 +/- 0.64 |
| Off | 61.26 +/- 0.81 | 0 | 65.07 +/- 1.08 | 63.74 +/- 0.84 |

Raw pixels, softmax: 48.36.

A likely reason, not tested: clothing is mostly filled shapes. The best-matching kernel often has every
connection on already, so the rule has nothing to move. Without priming, kernels move at most about 4 times in
60,000 images, and every condition stays close to fixed random wiring.

    cargo run --release --example mnist_layers -- <fashion dir> 8 shift=4 rotate=30 first_seed=200 tune_seeds=3 Compete+separate CompeteRandom+separate Compete Compete+separate+priming Off
