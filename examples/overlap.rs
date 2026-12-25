//! Can kernels tell overlapping patterns apart?
//!
//! Eight patterns of 20 bits (out of 256) share a common core, so they differ only in the rest.
//! One group of 32 kernels competes for noisy copies of them, without labels. Afterwards we ask:
//!   identified   how often the pattern can be named from which kernels fire (chance is 12.5%)
//!   selective    share of the kernels in use that respond to exactly one of the clean patterns
//!   own core     share of connections that sit on the shared core
//!
//! Rules for the runner-up when it fires: none, search (weaken everything active), blind (weaken only
//! what it shares with the winner, move to a random inactive bit), separate (same, but move to what
//! its own last pattern had and this one lacks), random (separate's schedule, random moves).
//!
//! Usage: cargo run --release --example overlap

use neurocomp::bitvec::BitVector;
use neurocomp::kernel::{KernelContext, KernelTrait, MemoryKernel};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const BITS: usize = 256;
const ON: usize = 20;
const PATTERNS: usize = 8;
const KERNELS: usize = 32;
const CONNECTIONS: usize = 8;
const STEPS: usize = 8_000;
const SEEDS: u64 = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    None,
    Search,
    Blind,
    Separate,
    Random,
}

/// Each bit of the pattern drops out 5% of the time; about five random bits switch on.
fn noisy(pattern: &[usize], rng: &mut StdRng) -> BitVector {
    let mut x = BitVector::new(BITS, Some(0));
    pattern.iter().filter(|_| !rng.gen_bool(0.05)).for_each(|&b| x.bit_set(b));
    (0..BITS).filter(|_| rng.gen_bool(0.02)).for_each(|b| x.bit_set(b));
    x
}

fn run(shared: usize, rule: Rule, threshold: usize, seed: u64) -> [f64; 3] {
    let mut rng = StdRng::seed_from_u64(seed);
    let bits = rand::seq::index::sample(&mut rng, BITS, shared + PATTERNS * (ON - shared)).into_vec();
    let core = &bits[..shared];
    let patterns: Vec<Vec<usize>> = bits[shared..].chunks(ON - shared).map(|own| [core, own].concat()).collect();
    let mut units: Vec<MemoryKernel> = (0..KERNELS)
        .map(|_| {
            // Start on the patterns' bits, so kernels fire from the beginning.
            let mask: Vec<usize> = rand::seq::index::sample(&mut rng, bits.len(), CONNECTIONS).iter().map(|i| bits[i]).collect();
            let mut unit = MemoryKernel::new(BitVector::from_bits(&mask, BITS), 0, BitVector::from_bits(&[0], 64), 0, threshold, 1);
            unit.plateau = 1;
            unit
        })
        .collect();
    let (clear, inhibited) = (BitVector::new(64, Some(0)), BitVector::new(64, Some(u64::MAX)));
    let mut out = BitVector::new(64, Some(0));
    let mut wins = vec![0u32; KERNELS];
    let mut last_won: Vec<Option<BitVector>> = vec![None; KERNELS];
    for _ in 0..STEPS {
        let x = noisy(&patterns[rng.gen_range(0..PATTERNS)], &mut rng);
        let score = |k: usize, units: &[MemoryKernel]| (units[k].count(&x), std::cmp::Reverse(wins[k]));
        let winner = (0..KERNELS).max_by_key(|&k| score(k, &units)).unwrap();
        let second = (0..KERNELS).filter(|&k| k != winner).max_by_key(|&k| score(k, &units)).unwrap();
        wins[winner] += 1;
        let winner_mask = units[winner].input_mask.clone();
        units[winner].try_fire(&KernelContext { input: &x, inhibit: &clear, temperature: 0, phase: 0 }, &mut out, &mut rng);
        last_won[winner] = Some(x.clone());
        if rule == Rule::None || !units[second].fires(&x) {
            continue;
        }
        let unit = &mut units[second];
        let before = unit.input_mask.clone();
        match rule {
            Rule::Search => {
                unit.try_fire(&KernelContext { input: &x, inhibit: &inhibited, temperature: 0, phase: 0 }, &mut out, &mut rng);
            }
            Rule::Blind => unit.separate(&x, &winner_mask, None, &mut rng),
            _ => {
                if let Some(own) = &last_won[second] {
                    unit.separate(&x, &winner_mask, Some(own), &mut rng);
                }
            }
        }
        if rule == Rule::Random && unit.input_mask.as_words() != before.as_words() {
            let changed = |on: bool| (0..BITS).find(|&b| before.bit_get(b) != unit.input_mask.bit_get(b) && unit.input_mask.bit_get(b) == on).unwrap();
            let (from, to) = (changed(false), changed(true));
            unit.move_connection(to, from);
            let mut pick = |on: bool| loop {
                let b = rng.gen_range(0..BITS);
                if before.bit_get(b) == on {
                    break b;
                }
            };
            let (from, to) = (pick(true), pick(false));
            unit.move_connection(from, to);
        }
    }

    // Name the pattern from the kernels that fire: naive Bayes on 200 noisy copies of each.
    let mut rate = vec![[1.0f64; KERNELS]; PATTERNS];
    for (p, row) in rate.iter_mut().enumerate() {
        for _ in 0..200 {
            let x = noisy(&patterns[p], &mut rng);
            (0..KERNELS).filter(|&k| units[k].fires(&x)).for_each(|k| row[k] += 1.0);
        }
        row.iter_mut().for_each(|r| *r /= 202.0);
    }
    let mut hits = 0;
    for p in 0..PATTERNS {
        for _ in 0..200 {
            let x = noisy(&patterns[p], &mut rng);
            let fired: Vec<bool> = units.iter().map(|u| u.fires(&x)).collect();
            let score = |q: usize| (0..KERNELS).map(|k| if fired[k] { rate[q][k].ln() } else { (1.0 - rate[q][k]).ln() }).sum::<f64>();
            hits += ((0..PATTERNS).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap() == p) as usize;
        }
    }
    let responds: Vec<usize> = units
        .iter()
        .map(|u| patterns.iter().filter(|p| u.fires(&BitVector::from_bits(p, BITS))).count())
        .collect();
    let used = responds.iter().filter(|&&n| n > 0).count().max(1);
    let on_core: usize = units.iter().map(|u| core.iter().filter(|&&b| u.input_mask.bit_get(b)).count()).sum();
    [
        100.0 * hits as f64 / (PATTERNS * 200) as f64,
        100.0 * responds.iter().filter(|&&n| n == 1).count() as f64 / used as f64,
        100.0 * on_core as f64 / (KERNELS * CONNECTIONS) as f64,
    ]
}

fn main() {
    for shared in [10, 14, 17] {
        for threshold in [4, 6] {
            println!("patterns share {shared} of {ON} bits, kernels fire at {threshold} of {CONNECTIONS}");
            for rule in [Rule::None, Rule::Search, Rule::Blind, Rule::Separate, Rule::Random] {
                let runs: Vec<[f64; 3]> = (0..SEEDS).map(|s| run(shared, rule, threshold, s)).collect();
                let stat = |i: usize| {
                    let m = runs.iter().map(|r| r[i]).sum::<f64>() / SEEDS as f64;
                    let sd = (runs.iter().map(|r| (r[i] - m).powi(2)).sum::<f64>() / (SEEDS - 1) as f64).sqrt();
                    (m, sd)
                };
                let (id, sel, core) = (stat(0), stat(1), stat(2));
                println!("  {:<9} identified {:5.1} +/- {:4.1}   selective {:5.1} +/- {:4.1}   on core {:5.1}", format!("{rule:?}"), id.0, id.1, sel.0, sel.1, core.0);
            }
        }
    }
}
