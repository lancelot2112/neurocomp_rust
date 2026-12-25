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
