//! Do stacked layers of kernels with connection strengths learn better features on MNIST?
//!
//! Every layer is a grid of locations. Each location holds many kernels that all read the same
//! context: a square neighborhood of locations in the layer below (layer 1 reads 8x8 pixels).
//! Layers are trained one at a time, bottom up, then frozen. A simple readout then guesses the
//! digit from the kernels that fire.
//!
//! Conditions (same starting masks, sizes, tuning grid and readouts):
//!   Off       masks never change
//!   Random    MemoryKernel, but each move picks a random connection and a random destination
//!   NoMemory  the original rule: every firing moves a connection, no strengths
//!   Memory    MemoryKernel; the label says strengthen (own digit) or search (others, 1 in 9)
//!   Shuffled  Memory with random labels
//!   Compete   MemoryKernel, no labels: the best match at each location strengthens
//!   CompeteRandom  Compete's schedule, but each move is random (the control for Compete)
//!
//! Compete, CompeteRandom and Off also take switches, for example `Compete+anti+plateau+priming`:
//!   anti      the runner-up at each location is inhibited, so if it fires it searches
//!   separate  the runner-up, if it fires, gives up only connections it shares with the winner and
//!             moves them to what is missing from the image but was in the last image it won
//!   blind     like separate, but the connections move to random inactive inputs
//!   plateau   the best match learns from half its threshold, even if it does not fire
//!   priming   each location shifts its temperature, per image, until about the target share of its
//!             kernels fires. It also applies when the layer is only being read
//!   priming1  priming in layer 1 only
//!
//! "one wide layer" is three independent copies of layer 1 read together. It has slightly more
//! kernels than the three stacked layers, so it separates the value of depth from that of size.
//!
//! `shift=4` moves every digit by up to 4 pixels each way and `rotate=30` turns it by up to 30
//! degrees either way. Each image is moved once, at random, in both training and test images.
//! `tune=DIR` picks the settings on the training images in DIR instead. `first_seed=N` starts the
//! final runs at seed N. Tuning never reads test images. It uses seed 1000, or
//! averages each setting over seeds 1000 to 1000+N-1 with `tune_seeds=N`.
//! `preview` prints a few of the resulting digits and stops.
//!
//! Usage: cargo run --release --example mnist_layers -- <mnist dir> <seeds> [shift=N] [rotate=N] [tune=DIR] [tune_seeds=N] [first_seed=N] [preview] [condition ...]

use neurocomp::bitvec::BitVector;
use neurocomp::kernel::{KernelContext, KernelTrait, MemoryKernel};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const CLASSES: usize = 10;
const SIDE: usize = 28;
const PIXEL_ON: u8 = 128;
const TUNE_FIT: usize = 20_000;
const TUNE_EVAL: usize = 10_000;

/// Grid side, words of kernels per location, and side of the neighborhood read in the layer below.
struct Shape {
    side: usize,
    words: usize,
    reads: usize,
}
const PATCHES: Shape = Shape { side: 6, words: 1, reads: 0 }; // 8x8 pixel patches, stride 4
const LAYERS: [Shape; 3] = [
    Shape { side: 6, words: 1, reads: 1 }, // 2304 kernels
    Shape { side: 4, words: 2, reads: 3 }, // 2048 kernels
    Shape { side: 2, words: 8, reads: 3 }, // 2048 kernels
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Learner {
    Off,
    Random,
    NoMemory,
    Memory,
    Shuffled,
    Compete,
    CompeteRandom,
}
const LEARNERS: [Learner; 7] = [
    Learner::Off,
    Learner::Random,
    Learner::NoMemory,
    Learner::Memory,
    Learner::Shuffled,
    Learner::Compete,
    Learner::CompeteRandom,
];

#[derive(Clone, Copy)]
struct Condition {
    learner: Learner,
    anti: bool,
    separate: bool,
    blind: bool,
    plateau: bool,
    priming: bool,
    priming_first_only: bool,
}

impl Condition {
    fn at(self, depth: usize) -> Condition {
        Condition { priming: self.priming || self.priming_first_only && depth == 0, ..self }
    }

    fn parse(name: &str) -> Condition {
        let mut parts = name.split('+');
        let first = parts.next().unwrap();
        let learner = *LEARNERS.iter().find(|l| format!("{l:?}") == first).unwrap_or_else(|| panic!("unknown condition {first}"));
        let mut cond = Condition { learner, anti: false, separate: false, blind: false, plateau: false, priming: false, priming_first_only: false };
        for switch in parts {
            match switch {
                "anti" => cond.anti = true,
                "separate" => cond.separate = true,
                "blind" => cond.blind = true,
                "plateau" => cond.plateau = true,
                "priming" => cond.priming = true,
                "priming1" => cond.priming_first_only = true,
                _ => panic!("unknown switch {switch}"),
            }
        }
        cond
    }
}

#[derive(Clone, Copy, Debug)]
struct Config {
    connections: usize,
    threshold: usize,
    gain: u8,
    /// Priming only: number of kernels per 100 that should fire at each location.
    target: usize,
}

/// Temperature that makes at least `target` percent of the kernels fire, or as many as match at all.
fn primed_temperature(counts: &[usize], cfg: Config) -> i16 {
    let wanted = (counts.len() * cfg.target).div_ceil(100);
    let level = (1..=cfg.connections).rev().find(|&t| counts.iter().filter(|&&c| c >= t).count() >= wanted).unwrap_or(1);
    cfg.threshold as i16 - level as i16
}

/// Bits for every image, `words` u64s each.
#[derive(Clone)]
struct Bits {
    words: usize,
    data: Vec<u64>,
}

impl Bits {
    fn row(&self, i: usize) -> &[u64] {
        &self.data[i * self.words..(i + 1) * self.words]
    }
    fn len(&self) -> usize {
        self.data.len() / self.words
    }
    fn slice(&self, from: usize, to: usize) -> Bits {
        Bits { words: self.words, data: self.data[from * self.words..to * self.words].to_vec() }
    }
    fn beside(parts: &[&Bits]) -> Bits {
        let mut data = Vec::new();
        for i in 0..parts[0].len() {
            parts.iter().for_each(|p| data.extend_from_slice(p.row(i)));
        }
        Bits { words: parts.iter().map(|p| p.words).sum(), data }
    }
}

struct Set {
    pixels: Bits,
    patches: Bits,
    labels: Vec<usize>,
}

/// Rotates about the image center, then shifts. Bilinear sampling; anything outside is blank.
fn warp(img: &[u8], degrees: f32, dx: f32, dy: f32) -> Vec<u8> {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let center = (SIDE as f32 - 1.0) / 2.0;
    let at = |x: i32, y: i32| {
        let inside = (0..SIDE as i32).contains(&x) && (0..SIDE as i32).contains(&y);
        if inside { img[y as usize * SIDE + x as usize] as f32 } else { 0.0 }
    };
    (0..SIDE * SIDE)
        .map(|i| {
            let (x, y) = ((i % SIDE) as f32 - center - dx, (i / SIDE) as f32 - center - dy);
            let (sx, sy) = (cos * x + sin * y + center, -sin * x + cos * y + center);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let (x0, y0) = (x0 as i32, y0 as i32);
            let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1, y0) * fx;
            let bottom = at(x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
            (top * (1.0 - fy) + bottom * fy).round() as u8
        })
        .collect()
}

fn load(dir: &str, prefix: &str, shift: i32, rotate: f32) -> Set {
    let read = |kind: &str, header: usize| {
        let path = format!("{dir}/{prefix}-{kind}-ubyte");
        std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))[header..].to_vec()
    };
    let images = read("images-idx3", 16);
    let labels: Vec<usize> = read("labels-idx1", 8).into_iter().map(usize::from).collect();
    let mut rng = StdRng::seed_from_u64(prefix.len() as u64); // different for "train" and "t10k"
    let words = PATCHES.side * PATCHES.side;
    let mut data = vec![0u64; labels.len() * words];
    let pixel_words = (SIDE * SIDE).div_ceil(64);
    let mut pixels = vec![0u64; labels.len() * pixel_words];
    for (n, (img, row)) in images.chunks(SIDE * SIDE).zip(data.chunks_mut(words)).enumerate() {
        let (degrees, dx, dy) = (rng.gen_range(-1.0..=1.0f32) * rotate, rng.gen_range(-shift..=shift), rng.gen_range(-shift..=shift));
        let img = warp(img, degrees, dx as f32, dy as f32);
        for (i, _) in img.iter().enumerate().filter(|(_, v)| **v >= PIXEL_ON) {
            pixels[n * pixel_words + i / 64] |= 1 << (i % 64);
        }
        for (p, word) in row.iter_mut().enumerate() {
            let (top, left) = (p / PATCHES.side * 4, p % PATCHES.side * 4);
            for b in 0..64 {
                if img[(top + b / 8) * SIDE + left + b % 8] >= PIXEL_ON {
                    *word |= 1 << b;
                }
            }
        }
    }
    Set { pixels: Bits { words: pixel_words, data: pixels }, patches: Bits { words, data }, labels }
}

/// The words of the layer below that one location reads.
fn context_words(shape: &Shape, below: &Shape, location: usize) -> Vec<usize> {
    let (top, left) = (location / shape.side, location % shape.side);
    let mut words = Vec::new();
    for r in top..top + shape.reads {
        for c in left..left + shape.reads {
            let first = (r * below.side + c) * below.words;
            words.extend(first..first + below.words);
        }
    }
    words
}

fn gather(row: &[u64], words: &[usize]) -> BitVector {
    BitVector::from_words(words.iter().map(|&w| row[w]).collect())
}

struct Trained {
    kernels: Vec<MemoryKernel>,
    moves: usize,
}

fn train_location(kernels: usize, context: &[usize], input: &Bits, labels: &[usize], cfg: Config, cond: Condition, seed: u64) -> Trained {
    // Starting masks depend only on the seed, so every condition starts from the same ones.
    let mut rng = StdRng::seed_from_u64(seed);
    let bits = context.len() * 64;
    let mut units: Vec<MemoryKernel> = (0..kernels)
        .map(|_| {
            let mask = BitVector::from_bits(&rand::seq::index::sample(&mut rng, bits, cfg.connections).into_vec(), bits);
            let mut unit = MemoryKernel::new(mask, 0, BitVector::from_bits(&[0], 64), 0, cfg.threshold, cfg.gain);
            if cond.plateau {
                unit.plateau = cfg.threshold.div_ceil(2);
            }
            unit
        })
        .collect();
    let mut moves = 0;
    if cond.learner == Learner::Off {
        return Trained { kernels: units, moves };
    }
    let clear = BitVector::new(64, Some(0));
    let inhibited = BitVector::new(64, Some(u64::MAX));
    let mut out = BitVector::new(64, Some(0));
    let mut wins = vec![0u32; kernels];
    let mut last_won: Vec<Option<BitVector>> = vec![None; kernels];
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.shuffle(&mut rng);
    for i in order {
        let x = gather(input.row(i), context);
        let teacher = if cond.learner == Learner::Shuffled { rng.gen_range(0..CLASSES) } else { labels[i] };
        let competing = matches!(cond.learner, Learner::Compete | Learner::CompeteRandom);
        let counts: Vec<usize> = units.iter().map(|u| u.count(&x)).collect();
        let temperature = if cond.priming { primed_temperature(&counts, cfg) } else { 0 };
        // Compete: best match, ties going to the kernel that has won least. Then the runner-up.
        let score = |k: usize| (counts[k], std::cmp::Reverse(wins[k]));
        let winner = (0..kernels).max_by_key(|&k| score(k)).unwrap();
        let runner_up = (0..kernels).filter(|&k| k != winner).max_by_key(|&k| score(k)).unwrap();
        let learners = if !competing { 0..kernels } else { 0..1 + (cond.anti || cond.separate || cond.blind) as usize };
        for n in learners {
            let k = if competing { [winner, runner_up][n] } else { n };
            let strengthen = if competing { n == 0 } else { k % CLASSES == teacher };
            let skip = !competing && !strengthen && rng.gen_range(0..CLASSES - 1) != 0;
            let level = counts[k] as i64 + temperature as i64;
            // Near misses learn only by strengthening; a runner-up must really fire to be pushed away.
            let needed = if strengthen { units[k].plateau } else { cfg.threshold };
            if skip || level < needed as i64 {
                continue;
            }
            let winner_mask = units[winner].input_mask.clone();
            let unit = &mut units[k];
            wins[k] += 1;
            let before = unit.input_mask.clone();
            if cond.learner == Learner::NoMemory {
                if strengthen {
                    x.mask_move_random_connected_and_not_set(0, &mut unit.input_mask, &mut rng);
                } else {
                    x.mask_move_random_connected_and_set(0, &mut unit.input_mask, &mut rng);
                }
            } else if competing && !strengthen && (cond.separate || cond.blind) {
                if cond.blind || last_won[k].is_some() {
                    unit.separate(&x, &winner_mask, last_won[k].as_ref().filter(|_| cond.separate), &mut rng);
                }
            } else {
                let inhibit = if strengthen { &clear } else { &inhibited };
                unit.try_fire(&KernelContext { input: &x, inhibit, temperature, phase: 0 }, &mut out, &mut rng);
            }
            if strengthen && cond.separate {
                last_won[k] = Some(x.clone());
            }
            if unit.input_mask.as_words() == before.as_words() {
                continue;
            }
            moves += 1;
            if matches!(cond.learner, Learner::Random | Learner::CompeteRandom) {
                // Undo the rule's move and make a random one instead.
                let changed = |now: bool| (0..bits).find(|&b| before.bit_get(b) != unit.input_mask.bit_get(b) && unit.input_mask.bit_get(b) == now).unwrap();
                let (from, to) = (changed(false), changed(true));
                unit.move_connection(to, from);
                let mut pick = |connected: bool| loop {
                    let b = rng.gen_range(0..bits);
                    if before.bit_get(b) == connected {
                        break b;
                    }
                };
                let (from, to) = (pick(true), pick(false));
                unit.move_connection(from, to);
            }
        }
    }
    Trained { kernels: units, moves }
}

/// Trains one layer and returns its output for each input set, plus moves per kernel.
fn layer(depth: usize, input: &Bits, labels: &[usize], apply_to: &[&Bits], cfg: Config, cond: Condition, seed: u64) -> (Vec<Bits>, f64) {
    let cond = cond.at(depth);
    let shape = &LAYERS[depth];
    let below = if depth == 0 { &PATCHES } else { &LAYERS[depth - 1] };
    let locations = shape.side * shape.side;
    let per_location = shape.words * 64;
    let mut outputs: Vec<Bits> = apply_to
        .iter()
        .map(|b| Bits { words: locations * shape.words, data: vec![0; b.len() * locations * shape.words] })
        .collect();
    let mut moves = 0;
    for location in 0..locations {
        let context = context_words(shape, below, location);
        let location_seed = seed * 1_000_003 + (depth * 100 + location) as u64;
        let trained = train_location(per_location, &context, input, labels, cfg, cond, location_seed);
        moves += trained.moves;
        for (set, out) in apply_to.iter().zip(&mut outputs) {
            for i in 0..set.len() {
                let x = gather(set.row(i), &context);
                let counts: Vec<usize> = trained.kernels.iter().map(|u| u.count(&x)).collect();
                let temperature = if cond.priming { primed_temperature(&counts, cfg) } else { 0 };
                for (k, &count) in counts.iter().enumerate() {
                    if count as i64 + temperature as i64 >= cfg.threshold as i64 {
                        out.data[i * out.words + location * shape.words + k / 64] |= 1 << (k % 64);
                    }
                }
            }
        }
    }
    (outputs, moves as f64 / (locations * per_location) as f64)
}

fn for_each_bit(row: &[u64], mut f: impl FnMut(usize)) {
    for (w, &word) in row.iter().enumerate() {
        let mut left = word;
        while left != 0 {
            f(w * 64 + left.trailing_zeros() as usize);
            left &= left - 1;
        }
    }
}

type Linear = (Vec<[f32; CLASSES]>, [f32; CLASSES]);

fn scores((w, bias): &Linear, row: &[u64]) -> [f32; CLASSES] {
    let mut s = *bias;
    for_each_bit(row, |k| (0..CLASSES).for_each(|c| s[c] += w[k][c]));
    s
}

fn accuracy(model: &Linear, x: &Bits, labels: &[usize]) -> f64 {
    let hits = (0..x.len())
        .filter(|&i| {
            let s = scores(model, x.row(i));
            (0..CLASSES).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == labels[i]
        })
        .count();
    100.0 * hits as f64 / x.len() as f64
}

/// No gradients: how often each kernel fires per digit (naive Bayes).
fn count_readout(x: &Bits, labels: &[usize]) -> Linear {
    let mut w = vec![[0f32; CLASSES]; x.words * 64];
    let mut totals = [0f32; CLASSES];
    for i in 0..x.len() {
        totals[labels[i]] += 1.0;
        for_each_bit(x.row(i), |k| w[k][labels[i]] += 1.0);
    }
    let mut bias = totals.map(|t| (t / x.len() as f32).ln());
    for row in &mut w {
        for c in 0..CLASSES {
            let p = (row[c] + 1.0) / (totals[c] + 2.0);
            row[c] = (p / (1.0 - p)).ln();
            bias[c] += (1.0 - p).ln();
        }
    }
    (w, bias)
}

/// Softmax regression by SGD. Only this readout uses gradients.
fn softmax_readout(x: &Bits, labels: &[usize], epochs: usize, seed: u64) -> Linear {
    let mut model: Linear = (vec![[0f32; CLASSES]; x.words * 64], [0f32; CLASSES]);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..x.len()).collect();
    let start = 10.0 / (x.words * 64) as f32;
    for epoch in 0..epochs {
        let lr = start / (1.0 + epoch as f32);
        order.shuffle(&mut rng);
        for &i in &order {
            let mut s = scores(&model, x.row(i));
            let max = s.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = s.iter().map(|v| (v - max).exp()).sum();
            for c in 0..CLASSES {
                s[c] = lr * ((s[c] - max).exp() / z - (c == labels[i]) as u8 as f32);
                model.1[c] -= s[c];
            }
            let w = &mut model.0;
            for_each_bit(x.row(i), |k| (0..CLASSES).for_each(|c| w[k][c] -= s[c]));
        }
    }
    model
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

fn firing(x: &Bits) -> f64 {
    100.0 * x.data.iter().map(|w| w.count_ones() as usize).sum::<usize>() as f64 / (x.data.len() * 64) as f64
}

/// Picks each layer's setting bottom up on held-out training images (softmax readout of that layer).
fn tune(train: &Set, name: &str, cond: Condition, seeds: u64) -> Vec<Config> {
    let fit_labels = &train.labels[..TUNE_FIT];
    let eval_labels = &train.labels[train.labels.len() - TUNE_EVAL..];
    let mut fit = train.patches.slice(0, TUNE_FIT);
    let mut eval = train.patches.slice(train.labels.len() - TUNE_EVAL, train.labels.len());
    let mut chosen = Vec::new();
    for depth in 0..LAYERS.len() {
        let mut grid = Vec::new();
        for connections in [4, 8, 16] {
            for step in 0..4 {
                let gains: &[u8] = if matches!(cond.learner, Learner::Off | Learner::NoMemory) { &[1] } else { &[1, 3] };
                let (threshold, target) = if cond.at(depth).priming { (connections / 2, [5, 10, 20, 40][step]) } else { (connections * (step + 1) / 4, 0) };
                grid.extend(gains.iter().map(|&gain| Config { connections, threshold, gain, target }));
            }
        }
        let jobs: Vec<(Config, u64)> = grid.iter().flat_map(|&cfg| (0..seeds).map(move |s| (cfg, s))).collect();
        let each = parallel(&jobs, |&(cfg, s)| {
            let (out, _) = layer(depth, &fit, fit_labels, &[&fit, &eval], cfg, cond, 1000 + s);
            accuracy(&softmax_readout(&out[0], fit_labels, 3, s), &out[1], eval_labels)
        });
        let accs: Vec<f64> = each.chunks(seeds as usize).map(|c| c.iter().sum::<f64>() / seeds as f64).collect();
        let best = (0..grid.len()).max_by(|&a, &b| accs[a].total_cmp(&accs[b])).unwrap();
        println!("  {name} layer {}: {:?} validation {:.2} (range {:.2} to {:.2})", depth + 1, grid[best], accs[best],
            accs.iter().cloned().fold(f64::MAX, f64::min), accs[best]);
        chosen.push(grid[best]);
        let mut out = layer(depth, &fit, fit_labels, &[&fit, &eval], grid[best], cond, 1000).0;
        eval = out.pop().unwrap();
        fit = out.pop().unwrap();
    }
    chosen
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: mnist_layers <mnist dir> <seeds> [condition ...]");
    let seeds: u64 = args.get(2).map_or(3, |s| s.parse().unwrap());
    let option = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)).map_or(0, |v| v.parse::<i32>().unwrap());
    let (shift, rotate) = (option("shift="), option("rotate=") as f32);
    let (train, test) = (load(dir, "train", shift, rotate), load(dir, "t10k", shift, rotate));
    let tune_dir = args.iter().find_map(|a| a.strip_prefix("tune="));
    let tuning = tune_dir.map(|d| load(d, "train", shift, rotate));
    let first_seed = option("first_seed=") as u64;
    println!("shift up to {shift} pixels, rotate up to {rotate} degrees");
    let on = |x: &Bits| x.data.iter().map(|w| w.count_ones() as f64).sum::<f64>() / x.len() as f64;
    println!("pixels on per image: train {:.1}, test {:.1}", on(&train.pixels), on(&test.pixels));
    if args.iter().any(|a| a == "preview") {
        for y in (0..SIDE).step_by(2) {
            let cell = |n: usize, x: usize| train.pixels.row(n)[(y * SIDE + x) / 64] >> ((y * SIDE + x) % 64) & 1 == 1;
            println!("{}", (0..5).map(|n| (0..SIDE).map(|x| if cell(n, x) { '#' } else { '.' }).collect::<String>()).collect::<Vec<_>>().join("  "));
        }
        return;
    }
    let raw = |m: Linear| accuracy(&m, &test.pixels, &test.labels);
    println!("raw pixels: count {:.2}  softmax {:.2}", raw(count_readout(&train.pixels, &train.labels)), raw(softmax_readout(&train.pixels, &train.labels, 8, 0)));

    let given: Vec<String> = args.iter().skip(3).filter(|a| !a.contains('=')).cloned().collect();
    let names = if !given.is_empty() { given } else { LEARNERS.iter().map(|l| format!("{l:?}")).collect() };
    for name in names {
        let cond = Condition::parse(&name);
        let configs = tune(tuning.as_ref().unwrap_or(&train), &name, cond, (option("tune_seeds=") as u64).max(1));
        let ids: Vec<u64> = (first_seed..first_seed + seeds).collect();
        // Per seed: (count, softmax) for each layer alone, then for all layers read together.
        let runs = parallel(&ids, |&seed| {
            let (mut tr, mut te) = (vec![train.patches.clone()], vec![test.patches.clone()]);
            let mut stats = Vec::new();
            for (depth, &cfg) in configs.iter().enumerate() {
                let (mut out, moves) = layer(depth, &tr[depth], &train.labels, &[&tr[depth], &te[depth]], cfg, cond, seed);
                te.push(out.pop().unwrap());
                tr.push(out.pop().unwrap());
                stats.push((firing(&te[depth + 1]), moves));
            }
            let read = |a: &Bits, b: &Bits| {
                (accuracy(&count_readout(a, &train.labels), b, &test.labels), accuracy(&softmax_readout(a, &train.labels, 8, seed), b, &test.labels))
            };
            let mut results: Vec<(f64, f64)> = (1..tr.len()).map(|d| read(&tr[d], &te[d])).collect();
            results.push(read(&Bits::beside(&tr[1..].iter().collect::<Vec<_>>()), &Bits::beside(&te[1..].iter().collect::<Vec<_>>())));
            let (mut wide_tr, mut wide_te) = (vec![tr[1].clone()], vec![te[1].clone()]);
            for copy in 1..3 {
                let mut out = layer(0, &tr[0], &train.labels, &[&tr[0], &te[0]], configs[0], cond, seed + 500 * copy).0;
                wide_te.push(out.pop().unwrap());
                wide_tr.push(out.pop().unwrap());
            }
            results.push(read(&Bits::beside(&wide_tr.iter().collect::<Vec<_>>()), &Bits::beside(&wide_te.iter().collect::<Vec<_>>())));
            (results, stats)
        });
        let rows = ["layer 1", "layer 2", "layer 3", "all layers", "one wide layer"];
        for (i, row) in rows.iter().enumerate() {
            let (cm, cs) = mean_sd(&runs.iter().map(|r| r.0[i].0).collect::<Vec<_>>());
            let (sm, ss) = mean_sd(&runs.iter().map(|r| r.0[i].1).collect::<Vec<_>>());
            let extra = runs[0].1.get(i).map_or(String::new(), |(f, m)| format!("  firing {f:.0}%, moves/kernel {m:.0}"));
            if i >= LAYERS.len() {
                let each: Vec<String> = runs.iter().map(|r| format!("{:.3}", r.0[i].1)).collect();
                println!("{name} {row} per seed, softmax: {}", each.join(" "));
            }
            println!("{name} {row}: count {cm:.2} +/- {cs:.2}  softmax {sm:.2} +/- {ss:.2}{extra}");
        }
    }
}
