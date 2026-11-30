//! The spot check: compute random parts of a committed trace again.
//!
//! One check is a random pair of a stage and a position. The verifier opens
//! the input of that stage at each position up to the pair, computes the
//! stage with the engine, and compares the block of 16 positions that holds
//! the pair. The stages are the embedding of the tokens, each layer, and the
//! output: the last norm, and for a greedy receipt the choice of each token.

use std::ops::Range;

use fornace_engine::Engine;
use sha2::{Digest, Sha256};

use crate::trace::{BLOCK, Commitment, Trace, Tree};
use crate::{Settings, check::Tolerance};

/// The largest relative error (L2) of one row. The pilot found 0 with fused
/// attention, and 8.1e-7 with naive attention. The pilot was one machine.
pub const ROW_TOLERANCE: f64 = 1e-5;

/// One pair to check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    /// 0 is the embedding, 1 to the number of layers is a layer, and the
    /// next one is the output.
    pub stage: usize,
    pub position: usize,
}

/// The result of one pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairResult {
    pub pair: Pair,
    /// The bytes that the signer sent for it.
    pub bytes: usize,
    /// The largest relative error of a row in the block. Infinite if an
    /// opening is not in the trace.
    pub error: f64,
    /// The greedy tokens of the block that were checked.
    pub tokens: usize,
    /// The greedy tokens of the block that are too far from the choice.
    pub token_failures: usize,
    pub ms: f64,
}

/// `n` random pairs, with repeats, from `seed`. A signer must not know the
/// seed before it makes the receipt.
pub fn pairs(seed: &[u8; 32], n: usize, commitment: &Commitment) -> Vec<Pair> {
    (0..n as u64)
        .map(|i| {
            let mut h = Sha256::new();
            h.update(seed);
            h.update(i.to_le_bytes());
            let hash = h.finalize();
            let word = |at: usize| u64::from_le_bytes(hash[at..at + 8].try_into().unwrap());
            Pair {
                stage: (word(0) % commitment.stages) as usize,
                position: (word(8) % commitment.positions) as usize,
            }
        })
        .collect()
}

/// What a spot check has.
pub struct Spot<'a> {
    pub trace: &'a Trace,
    pub tree: &'a Tree,
    pub commitment: &'a Commitment,
    pub prompt: &'a [u32],
    pub output: &'a [u32],
    pub settings: &'a Settings,
    pub tolerance: Tolerance,
}

impl Spot<'_> {
    /// Checks one pair. The trace and the tree act as the signer: this uses
    /// only their openings, and checks each against the commitment.
    pub fn check(&self, engine: &mut Engine, pair: Pair) -> anyhow::Result<PairResult> {
        let start = std::time::Instant::now();
        let hidden = self.commitment.hidden as usize;
        let block = pair.position / BLOCK;
        let positions = self.commitment.positions as usize;
        let rows = block * BLOCK..positions.min((block + 1) * BLOCK);
        let layers = self.commitment.stages as usize - 2;
        let mut result = PairResult {
            pair,
            bytes: 0,
            error: f64::INFINITY,
            tokens: 0,
            token_failures: 0,
            ms: 0.0,
        };
        let mut bytes = 0;
        // The values of blocks of a stage, or `None` if one does not open.
        let mut open = |stage: usize, blocks: Range<usize>| -> Option<Vec<f32>> {
            let mut values = Vec::new();
            for b in blocks {
                let opening = self.trace.open(self.tree, stage, b);
                bytes += opening.bytes();
                if !opening.verify(self.commitment, stage as u64, b as u64) {
                    return None;
                }
                values.extend(opening.values);
            }
            Some(values)
        };
        let this_block = block..block + 1;
        if pair.stage == 0 {
            if let Some(claimed) = open(0, this_block) {
                let ids = [self.prompt, self.output].concat();
                let computed = engine.embed(&ids[rows])?;
                result.error = row_error(&computed, &claimed, hidden);
            }
        } else if pair.stage <= layers {
            let input = open(pair.stage - 1, 0..block + 1);
            let claimed = open(pair.stage, this_block);
            if let (Some(input), Some(claimed)) = (input, claimed) {
                let computed = engine.run_layer(pair.stage - 1, &input, hidden)?;
                let computed = &computed[rows.start * hidden..];
                result.error = row_error(computed, &claimed, hidden);
            }
        } else {
            let input = open(layers, this_block.clone());
            let claimed = open(layers + 1, this_block);
            if let (Some(input), Some(claimed)) = (input, claimed) {
                let outputs = engine.output(&input, hidden)?;
                let computed: Vec<f32> = outputs.iter().flat_map(|o| o.norm.clone()).collect();
                result.error = row_error(&computed, &claimed, hidden);
                if self.settings.temperature.is_none() {
                    for (position, out) in rows.zip(&outputs) {
                        if let Some(fails) = self.token_fails(position, &out.logits) {
                            result.tokens += 1;
                            result.token_failures += usize::from(fails);
                        }
                    }
                }
            }
        }
        result.bytes = bytes;
        result.ms = start.elapsed().as_secs_f64() * 1e3;
        Ok(result)
    }

    /// The logits at `position` choose another token than the claimed one.
    /// `None` if no claimed token comes after it.
    fn token_fails(&self, position: usize, logits: &[f32]) -> Option<bool> {
        let index = position.checked_sub(self.prompt.len() - 1)?;
        let &claimed = self.output.get(index)?;
        let values = penalised(
            logits,
            &self.output[..index],
            self.settings.repeat_penalty,
            self.settings.repeat_last_n as usize,
        );
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // Not `>`: a margin that is not a number is a failure.
        let within = f64::from(max - values[claimed as usize]) <= self.tolerance.margin;
        Some(!within)
    }
}

/// The repeat penalty of the engine (`apply_repeat_penalty` of Candle): one
/// time for each different token in the last `window` tokens of `context`.
fn penalised(logits: &[f32], context: &[u32], penalty: f32, window: usize) -> Vec<f32> {
    let mut values = logits.to_vec();
    let start = context.len().saturating_sub(window);
    let mut seen: Vec<u32> = context[start..].to_vec();
    seen.sort_unstable();
    seen.dedup();
    for token in seen {
        let v = &mut values[token as usize];
        *v = if *v >= 0.0 {
            *v / penalty
        } else {
            *v * penalty
        };
    }
    values
}

/// The largest relative error (L2) of a row. Infinite if a value is not
/// finite.
fn row_error(computed: &[f32], claimed: &[f32], hidden: usize) -> f64 {
    if computed.len() != claimed.len() || claimed.iter().any(|v| !v.is_finite()) {
        return f64::INFINITY;
    }
    let rows = computed.chunks(hidden).zip(claimed.chunks(hidden));
    rows.map(|(a, b)| {
        let sum = |it: &mut dyn Iterator<Item = f64>| it.map(|v| v * v).sum::<f64>().sqrt();
        let diff = sum(&mut a.iter().zip(b).map(|(x, y)| f64::from(*x) - f64::from(*y)));
        let size = sum(&mut a.iter().map(|x| f64::from(*x)));
        match diff {
            0.0 => 0.0,
            d if d.is_finite() => d / size,
            _ => f64::INFINITY,
        }
    })
    .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_cover_each_stage_and_stay_in_the_trace() {
        let commitment = Commitment {
            stages: 26,
            positions: 100,
            hidden: 4,
            root: [0; 32],
        };
        let all = pairs(&[7; 32], 2000, &commitment);
        assert!(all.iter().all(|p| p.stage < 26 && p.position < 100));
        for stage in 0..26 {
            assert!(all.iter().any(|p| p.stage == stage));
        }
        assert_eq!(all, pairs(&[7; 32], 2000, &commitment));
        assert_ne!(all, pairs(&[8; 32], 2000, &commitment));
    }

    #[test]
    fn the_penalty_divides_positive_and_multiplies_negative_logits_once() {
        let values = penalised(&[2.0, -2.0, 4.0, 1.0], &[3, 0, 0, 1], 2.0, 3);
        assert_eq!(values, [1.0, -4.0, 4.0, 1.0]);
    }

    #[test]
    fn the_error_is_of_the_worst_row() {
        assert_eq!(
            row_error(&[1.0, 0.0, 3.0, 4.0], &[1.0, 0.0, 3.0, 4.0], 2),
            0.0
        );
        assert_eq!(
            row_error(&[1.0, 0.0, 3.0, 4.0], &[1.0, 0.0, 3.0, 9.0], 2),
            1.0
        );
        assert_eq!(row_error(&[1.0], &[f32::NAN], 1), f64::INFINITY);
        assert_eq!(row_error(&[0.0, 0.0], &[0.0, 1.0], 2), f64::INFINITY);
    }
}
