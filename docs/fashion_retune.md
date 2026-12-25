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
