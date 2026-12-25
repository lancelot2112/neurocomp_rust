use crate::bitvec::BitVector;
use crate::kernel::class::{KernelContext, KernelTrait};

/// A dendrite kernel whose connections have a strength, so useful ones resist being moved.
///
/// It fires like `SimpleKernel`: when popcount(input & input_mask) >= threshold.
/// A positive temperature lowers that threshold and a negative one raises it.
///
/// It learns when the count reaches `plateau`. By default that equals the threshold, so only firing
/// kernels learn. A lower plateau lets a kernel that came close learn without firing.
/// When it learns, every connection's strength changes and at most one connection moves:
/// - STRENGTHEN (not inhibited): active connections gain, inactive ones lose 1. A connection
///   at zero moves to a random ACTIVE + UNCONNECTED bit.
/// - SEARCH (inhibited): active connections lose 1. A connection at zero moves to a random
///   INACTIVE + UNCONNECTED bit.
pub struct MemoryKernel {
    pub input_mask: BitVector,
    pub input_idx: usize, // word index in input where input_mask[0] lands
    pub output_mask: BitVector,
    pub output_idx: usize,
    pub threshold: usize,
    pub plateau: usize,
    pub gain: u8,
    strength: Vec<u8>, // one per input_mask bit; meaningful only where the mask is set
}

impl MemoryKernel {
    pub const MAX_STRENGTH: u8 = 15;
    pub const NEW_STRENGTH: u8 = 4;

    pub fn new(input_mask: BitVector, input_idx: usize, output_mask: BitVector, output_idx: usize, threshold: usize, gain: u8) -> Self {
        let strength = vec![Self::NEW_STRENGTH; input_mask.word_len() * 64];
        Self { input_mask, input_idx, output_mask, output_idx, threshold, plateau: threshold, gain, strength }
    }

    pub fn strength(&self, bit: usize) -> u8 {
        self.strength[bit]
    }

    pub fn count(&self, input: &BitVector) -> usize {
        input.mask_and_count(self.input_idx, &self.input_mask, |a, m| a & m)
    }

    pub fn fires(&self, input: &BitVector) -> bool {
        self.count(input) >= self.threshold
    }

    /// Move one connection. The new connection starts at `NEW_STRENGTH`.
    pub fn move_connection(&mut self, from: usize, to: usize) {
        self.input_mask.bit_clear(from);
        self.input_mask.bit_set(to);
        self.strength[to] = Self::NEW_STRENGTH;
    }

    /// Anti-Hebbian step for a kernel that fired although `winner` matched the input better.
    ///
    /// Only the active connections it shares with the winner lose 1. One that reaches zero moves to a
    /// bit that belongs to this kernel's `own` pattern but is absent from the current input, so the
    /// kernel comes to rely on what makes the two patterns different. `own` is the input it last won.
    /// Without `own`, the connection moves to a random inactive bit.
    pub fn separate<R: rand::Rng + ?Sized>(&mut self, input: &BitVector, winner: &BitVector, own: Option<&BitVector>, rng: &mut R) {
        let (mut spent, mut ties) = (None, 0);
        for w in 0..self.input_mask.word_len() {
            let mut shared = self.input_mask.word(w) & winner.word(w) & input.word(self.input_idx + w);
            while shared != 0 {
                let bit = w * 64 + shared.trailing_zeros() as usize;
                shared &= shared - 1;
                self.strength[bit] = self.strength[bit].saturating_sub(1);
                if self.strength[bit] == 0 {
                    ties += 1;
                    if rng.gen_range(0..ties) == 0 {
                        spent = Some(bit);
                    }
                }
            }
        }
        let Some(from) = spent else { return };
        let missing = |w: usize| {
            let own = own.map_or(u64::MAX, |o| o.word(self.input_idx + w));
            own & !input.word(self.input_idx + w) & !self.input_mask.word(w)
        };
        if let Some(to) = Self::random_bit(self.input_mask.word_len(), missing, rng) {
            self.move_connection(from, to);
        }
    }

    /// Update strengths and return the connection that ran out, if any (random among ties).
    fn update_strengths<R: rand::Rng + ?Sized>(&mut self, input: &BitVector, inhibited: bool, rng: &mut R) -> Option<usize> {
        let (mut spent, mut ties) = (None, 0);
        for w in 0..self.input_mask.word_len() {
            let active = input.word(self.input_idx + w);
            let mut left = self.input_mask.word(w);
            while left != 0 {
                let bit = left.trailing_zeros() as usize;
                left &= left - 1;
                let on = active >> bit & 1 == 1;
                let s = &mut self.strength[w * 64 + bit];
                match (inhibited, on) {
                    (false, true) => *s = s.saturating_add(self.gain).min(Self::MAX_STRENGTH),
                    (false, false) | (true, true) => *s = s.saturating_sub(1),
                    (true, false) => continue,
                }
                if *s == 0 {
                    ties += 1;
                    if rng.gen_range(0..ties) == 0 {
                        spent = Some(w * 64 + bit);
                    }
                }
            }
        }
        spent
    }

    /// A random unconnected bit whose activity matches `active`.
    fn pick_target<R: rand::Rng + ?Sized>(&self, input: &BitVector, active: bool, rng: &mut R) -> Option<usize> {
        let candidates = |w: usize| {
            let a = input.word(self.input_idx + w);
            (if active { a } else { !a }) & !self.input_mask.word(w)
        };
        Self::random_bit(self.input_mask.word_len(), candidates, rng)
    }

    /// A random set bit across `words` words, each given by `word(w)`.
    fn random_bit<R: rand::Rng + ?Sized>(words: usize, word: impl Fn(usize) -> u64, rng: &mut R) -> Option<usize> {
        let total: usize = (0..words).map(|w| word(w).count_ones() as usize).sum();
        if total == 0 {
            return None;
        }
        let mut n = rng.gen_range(0..total);
        for w in 0..words {
            let mut c = word(w);
            let ones = c.count_ones() as usize;
            if n < ones {
                for _ in 0..n {
                    c &= c - 1;
                }
                return Some(w * 64 + c.trailing_zeros() as usize);
            }
            n -= ones;
        }
        None
    }
}

impl KernelTrait for MemoryKernel {
    fn try_fire<R: rand::Rng + ?Sized>(&mut self, ctx: &KernelContext, out: &mut BitVector, rng: &mut R) -> bool {
        let count = self.count(ctx.input) as i64 + ctx.temperature as i64;
        if count < self.plateau.min(self.threshold) as i64 {
            return false;
        }
        let inhibited = ctx.inhibit.bit_get(self.input_idx);
        if let Some(from) = self.update_strengths(ctx.input, inhibited, rng) {
            if let Some(to) = self.pick_target(ctx.input, !inhibited, rng) {
                self.move_connection(from, to);
            }
        }
        let fired = !inhibited && count >= self.threshold as i64;
        if fired {
            out.mask_mut_or(self.output_idx, &self.output_mask);
        }
        fired
    }

    fn word_range(&self) -> (usize, usize) {
        (self.output_idx, self.output_idx + self.output_mask.word_len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn fire(k: &mut MemoryKernel, input: u64, inhibited: bool, rng: &mut StdRng) -> bool {
        let input = BitVector::from_words(vec![input]);
        let inhibit = BitVector::new(64, Some(if inhibited { u64::MAX } else { 0 }));
        let mut out = BitVector::new(64, Some(0));
        k.try_fire(&KernelContext { input: &input, inhibit: &inhibit, temperature: 0, phase: 0 }, &mut out, rng)
    }

    fn kernel(mask: u64) -> MemoryKernel {
        MemoryKernel::new(BitVector::from_words(vec![mask]), 0, BitVector::from_words(vec![1]), 0, 1, 1)
    }

    #[test]
    fn an_unused_connection_moves_only_after_its_strength_runs_out() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut k = kernel(0b11);
        for _ in 0..MemoryKernel::NEW_STRENGTH - 1 {
            assert!(fire(&mut k, 0b1101, false, &mut rng));
            assert_eq!(k.input_mask.word(0), 0b11);
        }
        fire(&mut k, 0b1101, false, &mut rng);
        let mask = k.input_mask.word(0);
        assert!(mask == 0b101 || mask == 0b1001, "moved to an active bit, got {mask:b}");
        assert_eq!(k.strength(0), 2 * MemoryKernel::NEW_STRENGTH);
    }

    #[test]
    fn a_strong_connection_survives_a_few_searches_then_leaves_the_active_input() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut k = kernel(0b1);
        for _ in 0..100 {
            fire(&mut k, 0b1, false, &mut rng);
        }
        for _ in 0..MemoryKernel::MAX_STRENGTH - 1 {
            assert!(!fire(&mut k, 0b1, true, &mut rng));
            assert_eq!(k.input_mask.word(0), 0b1);
        }
        fire(&mut k, 0b1, true, &mut rng);
        assert_eq!(k.input_mask.word(0) & 0b1, 0);
        assert_eq!(k.input_mask.count_ones(), 1);
    }

    #[test]
    fn a_plateau_lets_a_near_miss_learn_without_firing() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut k = kernel(0b11);
        k.threshold = 2;
        k.plateau = 1;
        for _ in 0..MemoryKernel::NEW_STRENGTH {
            assert!(!fire(&mut k, 0b1101, false, &mut rng));
        }
        assert!(fire(&mut k, 0b1101, false, &mut rng), "learned the pattern, so it now fires");
    }

    #[test]
    fn temperature_shifts_the_threshold() {
        let mut rng = StdRng::seed_from_u64(5);
        let input = BitVector::from_words(vec![0b1]);
        let inhibit = BitVector::new(64, Some(0));
        let mut out = BitVector::new(64, Some(0));
        let mut k = kernel(0b11);
        for (threshold, temperature, expected) in [(2, 0, false), (2, 1, true), (1, 0, true), (1, -1, false)] {
            k.threshold = threshold;
            k.plateau = threshold;
            let ctx = KernelContext { input: &input, inhibit: &inhibit, temperature, phase: 0 };
            assert_eq!(k.try_fire(&ctx, &mut out, &mut rng), expected);
        }
    }

    #[test]
    fn separating_moves_only_shared_connections_onto_the_difference() {
        // Own pattern: bits 0-3. Current input: bits 0,1,4,5. The patterns share bits 0 and 1.
        let mut rng = StdRng::seed_from_u64(6);
        let (own, input, winner) = (
            BitVector::from_words(vec![0b001111]),
            BitVector::from_words(vec![0b110011]),
            BitVector::from_words(vec![0b110011]),
        );
        let mut k = kernel(0b0011);
        for _ in 0..2 * MemoryKernel::NEW_STRENGTH {
            k.separate(&input, &winner, Some(&own), &mut rng);
        }
        assert_eq!(k.input_mask.word(0), 0b1100, "both shared connections moved to the bits only its own pattern has");

        // Connections the winner does not have are left alone.
        let mut k = kernel(0b0011);
        for _ in 0..50 {
            k.separate(&input, &BitVector::from_words(vec![0b110000]), Some(&own), &mut rng);
        }
        assert_eq!((k.input_mask.word(0), k.strength(0)), (0b0011, MemoryKernel::NEW_STRENGTH));
    }

    #[test]
    fn nothing_changes_below_threshold() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut k = kernel(0b1);
        assert!(!fire(&mut k, 0b10, false, &mut rng));
        assert_eq!((k.input_mask.word(0), k.strength(0)), (0b1, MemoryKernel::NEW_STRENGTH));
    }
}
