# Confirming the stacked result on fresh images

## Plan, committed before any of these test images were scored

Code, conditions and settings are those of `separating_patterns.md`. Settings are picked by the same tuning on
the same MNIST training images, so nothing is retuned.

- **Primary test:** the 50,000 QMNIST test digits that are not in the MNIST test set, shifted by up to 4 pixels
  and rotated by up to 30 degrees. Training images are the MNIST training images, as before.
- **Second dataset:** Fashion-MNIST with the same shift and rotation, trained on its own 60,000 images with the
  settings tuned on MNIST digits.
- **Seeds:** 8 new ones, 100 to 107. Comparisons are paired by seed. Softmax readout.
- **Claim 1:** stacked `Compete+separate` beats stacked `Compete`.
- **Claim 2:** stacked `Compete+separate` beats the best wide layer so far, `Compete+separate+priming`.
- **Claim 3:** stacked `Compete+separate` beats its random control, stacked `CompeteRandom+separate`.
- **Pass mark:** the 95% confidence interval of the mean paired difference (t, 7 degrees of freedom) is above 0.
  The primary test decides. Fashion-MNIST shows whether it carries over to another kind of image.

## Results (2026-12-25, UTC)

All three claims pass on fresh digits. None passes on Fashion-MNIST.

Mean paired difference in accuracy points for stacked `Compete+separate`, with 95% confidence interval:

| Against | 50,000 fresh digits | Fashion-MNIST |
|---|---|---|
| Claim 1: stacked Compete | +0.63 [+0.52, +0.74], 8 of 8 seeds | +0.12 [-0.21, +0.45], 4 of 8 |
| Claim 2: wide Compete+separate+priming | +0.98 [+0.83, +1.14], 8 of 8 seeds | +0.68 [-0.36, +1.72], 6 of 8 |
| Claim 3: stacked CompeteRandom+separate | +2.29 [+2.11, +2.47], 8 of 8 seeds | -0.16 [-0.43, +0.12], 2 of 8 |

Accuracy (%), mean +/- standard deviation over 8 seeds:

| Condition | Fresh digits: stacked | wide | Fashion-MNIST: stacked | wide |
|---|---|---|---|---|
| Compete+separate | 87.08 +/- 0.15 | 83.55 +/- 0.57 | 64.71 +/- 1.41 | 63.95 +/- 1.35 |
| Compete | 86.45 +/- 0.26 | 83.73 +/- 0.53 | 64.59 +/- 1.29 | 63.87 +/- 1.35 |
| Compete+separate+priming | 83.88 +/- 0.28 | 86.10 +/- 0.19 | 62.04 +/- 0.57 | 64.03 +/- 0.51 |
| CompeteRandom+separate | 84.79 +/- 0.30 | 81.85 +/- 0.52 | 64.87 +/- 1.30 | 63.96 +/- 0.87 |

Raw pixels, softmax: 44.22 on fresh digits, 48.36 on Fashion-MNIST.

On Fashion-MNIST, learned wiring does no better than random moves. Those images have more than twice as many
pixels on (229 against 102), and the settings were tuned on digits. This run cannot say whether the settings
or the rule is the cause.

The fresh digits come from the same source as MNIST, so they confirm the result for digits, not for images in
general. The author confirmed that only the runner-up should change, because the winner already gets a Hebbian
update. That is the version tested here.

## Run

QMNIST: convert images 10,000 onward of `qmnist-test-*` to the MNIST file names, next to the MNIST training files.

    cargo run --release --example mnist_layers -- <qmnist dir> 8 shift=4 rotate=30 first_seed=100 Compete+separate Compete Compete+separate+priming CompeteRandom+separate
    cargo run --release --example mnist_layers -- <fashion dir> 8 shift=4 rotate=30 first_seed=100 tune=<mnist dir> Compete+separate Compete Compete+separate+priming CompeteRandom+separate
