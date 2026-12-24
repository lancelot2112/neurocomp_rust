//! Does the SimpleKernel rewiring rule learn useful features on MNIST?
//!
//! One layer of `SimpleKernel`s looks at 8x8 binary patches. The learning rule is
//! the crate's own `SimpleKernel::try_fire`, unmodified. Each kernel is assigned a
//! digit; the label acts as the teacher through the existing `inhibit` input:
//!   - image shows the kernel's digit     -> not inhibited -> STRENGTHEN
//!   - image shows any other digit        -> inhibited     -> SEARCH
//!
//! All conditions share the same starting masks, sizes and readouts:
//!   Rule            the rule as above
//!   Shuffled        the same rule, but the teacher signal is random (no label information)
//!   Random          when a kernel fires, one connection moves at random, ignoring activity
//!   Off             masks never change
//! Variants of how the same rule is driven, to diagnose the result:
//!   Balanced        SEARCH is applied to 1 in 9 inhibited images, since 9 of 10 digits inhibit
//!   StrengthenOnly  other digits are ignored, so SEARCH never happens
//!   Compete         no labels: in each patch the best-matching kernel strengthens, the rest that fire search
//!
//! Usage: cargo run --release --example mnist_rewiring -- <mnist dir> [kernels] [seeds] [curve]
//! `curve` instead shows accuracy against the number of images used for rewiring.
//! The directory must hold the four uncompressed MNIST idx files.

use neurocomp::bitvec::BitVector;
use neurocomp::kernel::{KernelContext, KernelOp, KernelTrait, SimpleKernel};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const CLASSES: usize = 10;
const SIDE: usize = 28;
const PATCHES_PER_SIDE: usize = 6; // 8x8 patches, stride 4
const PATCHES: usize = PATCHES_PER_SIDE * PATCHES_PER_SIDE;
const PIXEL_ON: u8 = 128;
const VALIDATION: usize = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Condition {
    Rule,
    Shuffled,
    Random,
    Off,
    Balanced,
    StrengthenOnly,
    Compete,
}
const CONDITIONS: [Condition; 7] = [
    Condition::Rule,
    Condition::Shuffled,
    Condition::Random,
    Condition::Off,
    Condition::Balanced,
    Condition::StrengthenOnly,
    Condition::Compete,
];

struct Example {
    patches: BitVector, // one 64-bit word per 8x8 patch
    pixels: Vec<u16>,   // indices of pixels that are on, for the raw-pixel reference
    label: usize,
}

fn read_idx(path: &str, header: usize) -> Vec<u8> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    bytes[header..].to_vec()
}

fn load(dir: &str, prefix: &str) -> Vec<Example> {
    let images = read_idx(&format!("{dir}/{prefix}-images-idx3-ubyte"), 16);
    let labels = read_idx(&format!("{dir}/{prefix}-labels-idx1-ubyte"), 8);
    assert_eq!(images.len(), labels.len() * SIDE * SIDE);
    images
        .chunks(SIDE * SIDE)
        .zip(labels)
        .map(|(img, label)| {
            let mut words = vec![0u64; PATCHES];
            for (p, word) in words.iter_mut().enumerate() {
                let (top, left) = (p / PATCHES_PER_SIDE * 4, p % PATCHES_PER_SIDE * 4);
                for b in 0..64 {
                    if img[(top + b / 8) * SIDE + left + b % 8] >= PIXEL_ON {
                        *word |= 1 << b;
                    }
                }
            }
            let pixels = (0..SIDE * SIDE).filter(|&i| img[i] >= PIXEL_ON).map(|i| i as u16).collect();
            Example { patches: BitVector::from_words(words), pixels, label: label as usize }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    connections: usize,
    threshold: usize,
}

struct Layer {
    kernels: Vec<SimpleKernel>, // kernel k belongs to digit k % CLASSES
    moves: usize,
}

fn new_layer(size: usize, cfg: Config, rng: &mut StdRng) -> Layer {
    let kernels = (0..size)
        .map(|_| {
            let mut bits: Vec<usize> = (0..64).collect();
            bits.shuffle(rng);
            SimpleKernel::new(
                BitVector::from_bits(&bits[..cfg.connections], 64),
                rng.gen_range(0..PATCHES),
                BitVector::from_bits(&[0], 64),
                0,
                cfg.threshold,
                KernelOp::Or,
            )
        })
        .collect();
    Layer { kernels, moves: 0 }
}

fn nth_set_bit(mut w: u64, n: u32) -> u64 {
    for _ in 0..n {
        w &= w - 1;
    }
    w & w.wrapping_neg()
}

fn train(layer: &mut Layer, data: &[Example], cond: Condition, rng: &mut StdRng) {
    if cond == Condition::Off {
        return;
    }
    let clear = BitVector::new(64, Some(0));
    let inhibited = BitVector::new(64, Some(u64::MAX));
    let mut order: Vec<usize> = (0..data.len()).collect();
    order.shuffle(rng);
    let mut out = BitVector::new(64, Some(0));
    for i in order {
        let ex = &data[i];
        let teacher = if cond == Condition::Shuffled { rng.gen_range(0..CLASSES) } else { ex.label };
        // Compete: best-matching kernel per patch, ties broken at random.
        let mut winner = [(0usize, 0u32, 0usize); PATCHES];
        if cond == Condition::Compete {
            for (k, kernel) in layer.kernels.iter().enumerate() {
                let count = (ex.patches.word(kernel.input_idx) & kernel.input_mask.word(0)).count_ones() as usize;
                let best = &mut winner[kernel.input_idx];
                *best = (*best).max((count, rng.gen_range(1..u32::MAX), k));
            }
        }
        for (k, kernel) in layer.kernels.iter_mut().enumerate() {
            let own_digit = match cond {
                Condition::Compete => winner[kernel.input_idx].2 == k,
                _ => k % CLASSES == teacher,
            };
            let skip = match cond {
                Condition::Balanced => !own_digit && rng.gen_range(0..CLASSES - 1) != 0,
                Condition::StrengthenOnly => !own_digit,
                _ => false,
            };
            if skip {
                continue;
            }
            let before = kernel.input_mask.word(0);
            if cond == Condition::Random {
                let x = ex.patches.word(kernel.input_idx);
                if ((x & before).count_ones() as usize) < kernel.threshold {
                    continue;
                }
                // Move only when the real rule would also have had a legal move.
                let (src, dst) = if own_digit { (!x & before, x & !before) } else { (x & before, !x & !before) };
                if src == 0 || dst == 0 {
                    continue;
                }
                let from = nth_set_bit(before, rng.gen_range(0..before.count_ones()));
                let to = nth_set_bit(!before, rng.gen_range(0..64 - before.count_ones()));
                kernel.input_mask.as_words_mut()[0] = (before & !from) | to;
            } else {
                let inhibit = if own_digit { &clear } else { &inhibited };
                let ctx = KernelContext { input: &ex.patches, inhibit, temperature: 0, phase: 0 };
                kernel.try_fire(&ctx, &mut out, rng);
            }
            layer.moves += (kernel.input_mask.word(0) != before) as usize;
        }
    }
}

/// Indices of the kernels that fire. Learning is not involved.
fn features(layer: &Layer, data: &[Example]) -> Vec<Vec<u16>> {
    data.iter()
        .map(|ex| {
            (0..layer.kernels.len())
                .filter(|&k| {
                    let kernel = &layer.kernels[k];
                    ex.patches.mask_and_count(kernel.input_idx, &kernel.input_mask, |a, m| a & m) >= kernel.threshold
                })
                .map(|k| k as u16)
                .collect()
        })
        .collect()
}

fn argmax(scores: &[f32]) -> usize {
    (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap()
}

/// Accuracy (%) of a linear score per class: bias[c] + sum of weights of active features.
fn linear_accuracy(w: &[f32], bias: &[f32], feats: &[Vec<u16>], labels: &[usize]) -> f64 {
    let hits = feats
        .iter()
        .zip(labels)
        .filter(|(f, label)| {
            let mut s = bias.to_vec();
            for &k in f.iter() {
                for c in 0..CLASSES {
                    s[c] += w[k as usize * CLASSES + c];
                }
            }
            argmax(&s) == **label
        })
        .count();
    100.0 * hits as f64 / labels.len() as f64
}

/// Gradient-free readout: count how often each feature fires per digit (Bernoulli naive Bayes).
fn count_readout(n: usize, feats: &[Vec<u16>], labels: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let mut counts = vec![0f32; n * CLASSES];
    let mut totals = vec![0f32; CLASSES];
    for (f, &label) in feats.iter().zip(labels) {
        totals[label] += 1.0;
        for &k in f {
            counts[k as usize * CLASSES + label] += 1.0;
        }
    }
    let mut w = vec![0f32; n * CLASSES];
    let mut bias: Vec<f32> = totals.iter().map(|t| (t / labels.len() as f32).ln()).collect();
    for k in 0..n {
        for c in 0..CLASSES {
            let p = (counts[k * CLASSES + c] + 1.0) / (totals[c] + 2.0);
            w[k * CLASSES + c] = (p / (1.0 - p)).ln();
            bias[c] += (1.0 - p).ln();
        }
    }
    (w, bias)
}

/// Gradient readout: softmax regression by SGD. Only this layer uses gradients.
fn softmax_readout(n: usize, feats: &[Vec<u16>], labels: &[usize], rng: &mut StdRng) -> (Vec<f32>, Vec<f32>) {
    let mut w = vec![0f32; n * CLASSES];
    let mut bias = vec![0f32; CLASSES];
    let mut order: Vec<usize> = (0..labels.len()).collect();
    for epoch in 0..8 {
        let lr = 0.01 / (1.0 + epoch as f32);
        order.shuffle(rng);
        for &i in &order {
            let mut s = bias.clone();
            for &k in &feats[i] {
                for c in 0..CLASSES {
                    s[c] += w[k as usize * CLASSES + c];
                }
            }
            let max = s.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = s.iter().map(|v| (v - max).exp()).sum();
            for c in 0..CLASSES {
                s[c] = lr * ((s[c] - max).exp() / z - (c == labels[i]) as u8 as f32);
                bias[c] -= s[c];
            }
            for &k in &feats[i] {
                for c in 0..CLASSES {
                    w[k as usize * CLASSES + c] -= s[c];
                }
            }
        }
    }
    (w, bias)
}

#[derive(Clone, Copy, Debug, Default)]
struct Scores {
    count: f64,
    softmax: f64,
    firing: f64, // % of kernels active per evaluated image
    moves: f64,  // rewirings per kernel
}

fn labels(data: &[Example]) -> Vec<usize> {
    data.iter().map(|e| e.label).collect()
}

/// `rewire_on` limits how many images the masks learn from; the readouts always use all of `train_set`.
fn run(train_set: &[Example], rewire_on: usize, eval_set: &[Example], size: usize, cfg: Config, cond: Condition, seed: u64) -> Scores {
    // Same seed -> same starting masks in every condition.
    let mut layer = new_layer(size, cfg, &mut StdRng::seed_from_u64(seed));
    let mut rng = StdRng::seed_from_u64(seed ^ 0x9E37_79B9);
    train(&mut layer, &train_set[..rewire_on], cond, &mut rng);

    let (ftr, fev) = (features(&layer, train_set), features(&layer, eval_set));
    let (ltr, lev) = (labels(train_set), labels(eval_set));
    let (cw, cb) = count_readout(size, &ftr, &ltr);
    let (sw, sb) = softmax_readout(size, &ftr, &ltr, &mut rng);
    Scores {
        count: linear_accuracy(&cw, &cb, &fev, &lev),
        softmax: linear_accuracy(&sw, &sb, &fev, &lev),
        firing: 100.0 * fev.iter().map(|f| f.len()).sum::<usize>() as f64 / (size * fev.len()) as f64,
        moves: layer.moves as f64 / size as f64,
    }
}

fn parallel<T: Sync, R: Send>(jobs: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(job) = jobs.get(i) else { break };
                let r = f(job);
                results.lock().unwrap().push((i, r));
            });
        }
    });
    let mut r = results.into_inner().unwrap();
    r.sort_by_key(|(i, _)| *i);
    r.into_iter().map(|(_, r)| r).collect()
}

fn mean_sd(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64;
    (m, var.sqrt())
}

/// How accuracy changes with the number of images the masks learn from, at one fixed setting.
fn learning_curve(train_set: &[Example], test_set: &[Example], size: usize, seeds: u64) {
    let cfg = Config { connections: 4, threshold: 1 };
    for cond in [Condition::Rule, Condition::Balanced] {
        for images in [0, 100, 1000, 10_000, 60_000] {
            let ids: Vec<u64> = (0..seeds).collect();
            let runs = parallel(&ids, |&seed| run(train_set, images, test_set, size, cfg, cond, seed));
            let (count, _) = mean_sd(&runs.iter().map(|s| s.count).collect::<Vec<_>>());
            let (softmax, _) = mean_sd(&runs.iter().map(|s| s.softmax).collect::<Vec<_>>());
            let (moves, _) = mean_sd(&runs.iter().map(|s| s.moves).collect::<Vec<_>>());
            println!("{cond:?} after {images} images: count {count:.2} softmax {softmax:.2} moves/kernel {moves:.0}");
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: mnist_rewiring <mnist dir> [kernels] [seeds]");
    let size: usize = args.get(2).map_or(1000, |s| s.parse().unwrap());
    let seeds: u64 = args.get(3).map_or(5, |s| s.parse().unwrap());
    let train_set = load(dir, "train");
    let test_set = load(dir, "t10k");
    let (fit, validation) = train_set.split_at(train_set.len() - VALIDATION);

    if args.get(4).is_some_and(|a| a == "curve") {
        return learning_curve(&train_set, &test_set, size, seeds);
    }

    // Raw-pixel reference with the same two readouts.
    let px = |d: &[Example]| d.iter().map(|e| e.pixels.clone()).collect::<Vec<_>>();
    let (ptr, pte) = (px(&train_set), px(&test_set));
    let (ltr, lte) = (labels(&train_set), labels(&test_set));
    let (cw, cb) = count_readout(SIDE * SIDE, &ptr, &ltr);
    let (sw, sb) = softmax_readout(SIDE * SIDE, &ptr, &ltr, &mut StdRng::seed_from_u64(0));
    println!("raw pixels  count {:.2}  softmax {:.2}", linear_accuracy(&cw, &cb, &pte, &lte), linear_accuracy(&sw, &sb, &pte, &lte));

    // Tune every condition over the same grid, on validation images only.
    let mut jobs = Vec::new();
    for cond in CONDITIONS {
        for connections in [4, 8, 12, 16] {
            for percent in [25, 37, 50] {
                let cfg = Config { connections, threshold: (connections * percent + 50) / 100 };
                if !jobs.iter().any(|&(c, g)| c == cond && g == cfg) {
                    jobs.push((cond, cfg));
                }
            }
        }
    }
    let tuned = parallel(&jobs, |&(cond, cfg)| run(fit, fit.len(), validation, size, cfg, cond, 1000));
    for ((cond, cfg), s) in jobs.iter().zip(&tuned) {
        println!("tune {cond:?} connections {} threshold {} -> count {:.2} softmax {:.2} firing {:.1}% moves {:.0}",
            cfg.connections, cfg.threshold, s.count, s.softmax, s.firing, s.moves);
    }

    // Final: best setting per condition and readout, fresh seeds, full training set, test images.
    for (name, pick) in [("count", (|s: &Scores| s.count) as fn(&Scores) -> f64), ("softmax", |s: &Scores| s.softmax)] {
        println!("\n{name} readout, {size} kernels, {seeds} seeds, test accuracy");
        for cond in CONDITIONS {
            let best = (0..jobs.len())
                .filter(|&i| jobs[i].0 == cond)
                .max_by(|&a, &b| pick(&tuned[a]).total_cmp(&pick(&tuned[b])))
                .unwrap();
            let cfg = jobs[best].1;
            let ids: Vec<u64> = (0..seeds).collect();
            let runs = parallel(&ids, |&seed| run(&train_set, train_set.len(), &test_set, size, cfg, cond, seed));
            let (m, sd) = mean_sd(&runs.iter().map(pick).collect::<Vec<_>>());
            let (fire, _) = mean_sd(&runs.iter().map(|s| s.firing).collect::<Vec<_>>());
            let (moves, _) = mean_sd(&runs.iter().map(|s| s.moves).collect::<Vec<_>>());
            println!("{cond:?}: {m:.2} +/- {sd:.2}  (connections {}, threshold {}, firing {fire:.1}%, moves/kernel {moves:.0})",
                cfg.connections, cfg.threshold);
        }
    }
}
