# Separating overlapping patterns

Result (2026-12-25, UTC): an anti-Hebbian rule that weakens only what the runner-up shares with the winner
makes kernels more selective, where the earlier `anti` rule destroyed them. It gives the best stacked score
so far on shifted and rotated digits: 87.61, against 86.72 without it.

The rule is `MemoryKernel::separate`. When the second-best kernel also fires:

1. Its active connections that the winner also has lose 1 strength.
2. One that reaches zero moves to a bit that was in the last input this kernel won but is missing now.

Its other connections are left alone. This is one reading of "let kernels see overlapping patterns and
still tell them apart".

## Overlapping patterns

Eight patterns of 20 bits share a core. `identified` is how often the pattern can be named from which kernels
fire (chance 12.5%). `selective` is the share of kernels in use that respond to exactly one pattern. Mean +/-
standard deviation, 20 seeds. Search is the earlier `anti` rule. Random is Separate with random moves.

    patterns share 10 of 20 bits, kernels fire at 4 of 8
      None      identified  78.9 +/- 10.6   selective  55.9 +/- 13.7   on core  16.6
      Search    identified  53.0 +/- 32.6   selective  65.0 +/- 43.2   on core   6.5
      Blind     identified  69.9 +/- 14.8   selective  85.8 +/- 12.7   on core   8.3
      Separate  identified  81.6 +/- 12.1   selective  91.6 +/-  9.3   on core  11.7
      Random    identified  64.5 +/- 19.3   selective  80.9 +/- 20.0   on core  11.1
    patterns share 10 of 20 bits, kernels fire at 6 of 8
      None      identified  70.8 +/- 24.4   selective  82.6 +/- 12.7   on core  16.6
      Search    identified  63.6 +/- 40.5   selective  64.6 +/- 45.4   on core  15.4
      Blind     identified  66.7 +/- 33.5   selective  76.1 +/- 31.2   on core  15.4
      Separate  identified  65.5 +/- 33.1   selective  73.2 +/- 34.6   on core  15.4
      Random    identified  63.6 +/- 36.9   selective  69.0 +/- 39.0   on core  15.7
    patterns share 14 of 20 bits, kernels fire at 4 of 8
      None      identified  90.4 +/-  5.4   selective  36.1 +/- 10.1   on core  28.1
      Search    identified  21.9 +/- 22.7   selective  15.0 +/- 36.6   on core   4.1
      Blind     identified  61.6 +/- 17.0   selective  54.6 +/- 18.7   on core  14.5
      Separate  identified  83.2 +/- 12.0   selective  61.1 +/- 18.4   on core  19.1
      Random    identified  65.3 +/- 15.2   selective  59.7 +/- 21.5   on core  17.0
    patterns share 14 of 20 bits, kernels fire at 6 of 8
      None      identified  61.8 +/- 17.9   selective  64.2 +/- 15.2   on core  28.1
      Search    identified  43.0 +/- 34.0   selective  50.2 +/- 42.3   on core  22.1
      Blind     identified  45.4 +/- 28.5   selective  60.8 +/- 32.3   on core  22.3
      Separate  identified  51.0 +/- 25.1   selective  72.0 +/- 19.3   on core  23.6
      Random    identified  40.8 +/- 30.8   selective  49.1 +/- 40.4   on core  23.8
    patterns share 17 of 20 bits, kernels fire at 4 of 8
      None      identified  92.7 +/-  2.4   selective  13.0 +/-  4.7   on core  46.5
      Search    identified  12.5 +/-  0.1   selective   0.0 +/-  0.0   on core   3.3
      Blind     identified  83.1 +/-  7.0   selective  43.4 +/- 13.1   on core  26.5
      Separate  identified  93.9 +/-  2.5   selective  40.6 +/- 11.0   on core  33.1
      Random    identified  73.8 +/- 10.6   selective  49.6 +/- 12.9   on core  24.5
    patterns share 17 of 20 bits, kernels fire at 6 of 8
      None      identified  46.4 +/- 11.5   selective  23.4 +/- 13.3   on core  46.5
      Search    identified  13.7 +/-  3.6   selective   5.0 +/- 15.4   on core  24.6
      Blind     identified  26.3 +/- 11.4   selective  23.8 +/- 27.7   on core  31.2
      Separate  identified  31.8 +/- 12.6   selective  31.3 +/- 26.5   on core  33.4
      Random    identified  17.4 +/-  6.5   selective  15.8 +/- 25.1   on core  32.2

- At the lower threshold, Separate raises selectivity in every case (13 to 41% at the highest overlap) and
  identifies patterns about as well as no rule at all: better by 1 to 3 points twice, worse by 7 once.
- At the higher threshold every rule, Separate included, identifies patterns worse than no rule. Kernels that
  give up shared connections can stop firing.

## Digits

Test accuracy (%), softmax readout, mean +/- standard deviation, 4 seeds:

| Condition | Shifted and rotated: stacked | wide | Original: stacked | wide |
|---|---|---|---|---|
| Compete | 86.72 +/- 0.34 | 84.07 +/- 0.19 | 97.34 +/- 0.11 (8 seeds) | 97.48 +/- 0.08 (8 seeds) |
| Compete+anti | 86.55 +/- 0.18 | 84.13 +/- 0.33 | 96.70 +/- 0.14 | 97.26 +/- 0.10 |
| Compete+blind | 86.64 +/- 0.32 | 84.06 +/- 0.19 | not run | not run |
| Compete+separate | 87.61 +/- 0.25 | 84.20 +/- 0.20 | 97.37 +/- 0.07 | 97.53 +/- 0.09 |
| CompeteRandom+separate | 85.31 +/- 0.26 | 82.56 +/- 0.37 | 96.49 +/- 0.24 | 97.03 +/- 0.11 |
| Compete+priming | 86.02 +/- 0.08 | 86.86 +/- 0.16 | 97.27 +/- 0.10 | 97.42 +/- 0.08 |
| Compete+anti+priming | 80.11 +/- 0.50 | 82.38 +/- 0.54 | 96.43 +/- 0.12 | 97.07 +/- 0.06 |
| Compete+separate+priming | 84.59 +/- 0.29 | 87.05 +/- 0.32 | 97.24 +/- 0.14 | 97.55 +/- 0.03 |
| CompeteRandom+separate+priming | 77.50 +/- 0.06 | 79.54 +/- 0.42 | 95.57 +/- 0.22 | 96.45 +/- 0.05 |

- The destination matters: `blind` weakens the same connections but moves them at random, and gains nothing.
- Separate does not combine well with priming in the stack.
- Many conditions have now been compared on the same test images, so the 0.6 point lead of the best stack over
  the best wide layer needs a fresh confirmation.

## Run

    cargo run --release --example overlap
    cargo run --release --example mnist_layers -- <mnist dir> 4 shift=4 rotate=30 Compete Compete+separate CompeteRandom+separate
