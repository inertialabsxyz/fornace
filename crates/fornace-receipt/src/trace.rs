//! The trace of one generation, its Merkle commitment, and its openings.
//!
//! The trace holds the hidden states of one teacher-forced prefill of the
//! prompt and the output: the residual stream before the first layer and
//! after each layer, and the output of the last norm. It does not hold the
//! logits. A verifier computes them from the last residual stream.
//!
//! A stage is one of these. The leaves of a stage are blocks of
//! [`BLOCK`] positions. A receipt holds the root of all stages.

use std::io::{self, Read, Write};

use fornace_engine::token_check::TraceHook;
use fornace_engine::{Engine, GenerateOptions, HiddenStage};
use sha2::{Digest, Sha256};

use crate::Hash;

/// The positions in one leaf. Not a setting: a change makes another format.
pub const BLOCK: usize = 16;

const MAGIC: &[u8; 16] = b"fornace-trace-1\n";

/// The shape and the root of a trace: the claim in the receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Commitment {
    /// The layers + 2: the residual streams, and the last norm.
    pub stages: u64,
    /// The prompt tokens and the output tokens.
    pub positions: u64,
    pub hidden: u64,
    pub root: Hash,
}

impl Commitment {
    /// The number of blocks of one stage.
    fn blocks(&self) -> u64 {
        self.positions.div_ceil(BLOCK as u64)
    }
}

/// The values of one generation.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    hidden: usize,
    /// Each stage, `[positions, hidden]`, row by row.
    stages: Vec<Vec<f32>>,
}

#[derive(Default)]
struct Recorder {
    hidden: usize,
    stages: Vec<Vec<f32>>,
}

impl TraceHook for Recorder {
    fn on_hidden(&mut self, _: HiddenStage, values: &[f32], hidden: usize) {
        self.hidden = hidden;
        self.stages.push(values.to_vec());
    }
    fn on_logits(&mut self, _: usize, _: &[f32]) {}
}

impl Trace {
    /// The trace of `prompt` and `output`, from one prefill.
    pub fn record(
        engine: &mut Engine,
        prompt: &[u32],
        output: &[u32],
        options: &GenerateOptions,
    ) -> fornace_engine::Result<Self> {
        let mut recorder = Recorder::default();
        engine.check_tokens_with_hook(prompt, output, options, &mut recorder)?;
        Ok(Trace {
            hidden: recorder.hidden,
            stages: recorder.stages,
        })
    }

    /// A trace of `stages`, each `[positions, hidden]`. The stages must
    /// have one size.
    pub fn new(stages: Vec<Vec<f32>>, hidden: usize) -> Option<Self> {
        let len = stages.first()?.len();
        let ok = hidden > 0
            && len > 0
            && len.is_multiple_of(hidden)
            && stages.iter().all(|s| s.len() == len);
        ok.then_some(Trace { hidden, stages })
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn positions(&self) -> usize {
        self.stages[0].len() / self.hidden
    }

    pub fn stages(&self) -> &[Vec<f32>] {
        &self.stages
    }

    fn block(&self, stage: usize, block: usize) -> &[f32] {
        let rows = &self.stages[stage];
        let start = block * BLOCK * self.hidden;
        &rows[start..rows.len().min(start + BLOCK * self.hidden)]
    }

    /// The Merkle tree of the trace.
    pub fn commit(&self) -> Tree {
        let mut leaves = Vec::new();
        for stage in 0..self.stages.len() {
            for block in 0..self.positions().div_ceil(BLOCK) {
                leaves.push(leaf_hash(stage, block, self.block(stage, block)));
            }
        }
        let mut levels = vec![leaves];
        while levels[levels.len() - 1].len() > 1 {
            let level = &levels[levels.len() - 1];
            let next = level
                .chunks(2)
                .map(|pair| match pair {
                    [l, r] => node_hash(l, r),
                    _ => pair[0],
                })
                .collect();
            levels.push(next);
        }
        Tree { levels }
    }

    pub fn commitment(&self, tree: &Tree) -> Commitment {
        Commitment {
            stages: self.stages.len() as u64,
            positions: self.positions() as u64,
            hidden: self.hidden as u64,
            root: tree.root(),
        }
    }

    /// The values of one block with its path in `tree`.
    pub fn open(&self, tree: &Tree, stage: usize, block: usize) -> Opening {
        let blocks = self.positions().div_ceil(BLOCK);
        Opening {
            values: self.block(stage, block).to_vec(),
            path: tree.path(stage * blocks + block),
        }
    }

    pub fn write(&self, mut to: impl Write) -> io::Result<()> {
        to.write_all(MAGIC)?;
        for n in [self.stages.len(), self.positions(), self.hidden] {
            to.write_all(&(n as u32).to_le_bytes())?;
        }
        for stage in &self.stages {
            let bytes: Vec<u8> = stage.iter().flat_map(|v| v.to_le_bytes()).collect();
            to.write_all(&bytes)?;
        }
        Ok(())
    }

    /// Reads a trace with the shape of `expected`. Another shape or another
    /// length is an error, so a file cannot make the reader take memory.
    pub fn read(mut from: impl Read, expected: &Commitment) -> io::Result<Self> {
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "not a trace of this shape");
        let mut head = [0u8; 28];
        from.read_exact(&mut head)?;
        let mut want = MAGIC.to_vec();
        for n in [expected.stages, expected.positions, expected.hidden] {
            want.extend(u32::try_from(n).map_err(|_| bad())?.to_le_bytes());
        }
        if head[..] != want[..] {
            return Err(bad());
        }
        let len = usize::try_from(expected.positions * expected.hidden).map_err(|_| bad())?;
        let mut stages = Vec::new();
        for _ in 0..expected.stages {
            let mut bytes = vec![0u8; len * 4];
            from.read_exact(&mut bytes)?;
            let (words, _) = bytes.as_chunks::<4>();
            stages.push(words.iter().map(|b| f32::from_le_bytes(*b)).collect());
        }
        if from.read(&mut [0])? != 0 {
            return Err(bad());
        }
        Trace::new(stages, expected.hidden as usize).ok_or_else(bad)
    }
}

fn leaf_hash(stage: usize, block: usize, values: &[f32]) -> Hash {
    let mut h = Sha256::new();
    h.update([0]);
    h.update((stage as u32).to_le_bytes());
    h.update((block as u32).to_le_bytes());
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    h.update(bytes);
    h.finalize().into()
}

fn node_hash(left: &Hash, right: &Hash) -> Hash {
    let mut h = Sha256::new();
    h.update([1]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

/// A binary Merkle tree. The last node of an odd level goes up unchanged.
#[derive(Debug)]
pub struct Tree {
    levels: Vec<Vec<Hash>>,
}

impl Tree {
    pub fn root(&self) -> Hash {
        self.levels[self.levels.len() - 1][0]
    }

    /// The sibling at each level. `None` is a node with no sibling.
    fn path(&self, mut index: usize) -> Vec<Option<Hash>> {
        let mut path = Vec::new();
        for level in &self.levels[..self.levels.len() - 1] {
            path.push(level.get(index ^ 1).copied());
            index /= 2;
        }
        path
    }
}

/// One block of one stage, and its path to the root.
#[derive(Debug, Clone, PartialEq)]
pub struct Opening {
    pub values: Vec<f32>,
    pub path: Vec<Option<Hash>>,
}

impl Opening {
    /// The bytes that a signer sends: the values, and the hashes of the path.
    pub fn bytes(&self) -> usize {
        self.values.len() * 4 + self.path.iter().flatten().count() * 32
    }

    /// The opening is block `block` of `stage` in the trace of `commitment`.
    pub fn verify(&self, commitment: &Commitment, stage: u64, block: u64) -> bool {
        let blocks = commitment.blocks();
        if stage >= commitment.stages || block >= blocks {
            return false;
        }
        let rows = (commitment.positions - block * BLOCK as u64).min(BLOCK as u64);
        if self.values.len() as u64 != rows * commitment.hidden {
            return false;
        }
        let mut hash = leaf_hash(stage as usize, block as usize, &self.values);
        let mut index = stage * blocks + block;
        let mut size = commitment.stages * blocks;
        for sibling in &self.path {
            if size == 1 {
                return false;
            }
            // The shape gives the place of each node with no sibling.
            let alone = index == size - 1 && size % 2 == 1;
            hash = match (sibling, alone) {
                (None, true) => hash,
                (Some(s), false) if index.is_multiple_of(2) => node_hash(&hash, s),
                (Some(s), false) => node_hash(s, &hash),
                _ => return false,
            };
            index /= 2;
            size = size.div_ceil(2);
        }
        size == 1 && hash == commitment.root
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(stages: usize, positions: usize) -> Trace {
        let hidden = 3;
        let stages = (0..stages)
            .map(|s| {
                (0..positions * hidden)
                    .map(|i| (s * 1000 + i) as f32)
                    .collect()
            })
            .collect();
        Trace::new(stages, hidden).unwrap()
    }

    #[test]
    fn each_block_opens_at_its_place_only() {
        // 1 to 4 blocks of 1 to 5 stages: odd levels also.
        for positions in [1, 16, 17, 40, 64] {
            for stages in 1..=5 {
                let trace = trace(stages, positions);
                let tree = trace.commit();
                let c = trace.commitment(&tree);
                let blocks = c.blocks();
                for s in 0..c.stages {
                    for b in 0..blocks {
                        let o = trace.open(&tree, s as usize, b as usize);
                        for s2 in 0..=c.stages {
                            for b2 in 0..=blocks {
                                assert_eq!(o.verify(&c, s2, b2), (s, b) == (s2, b2));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_changed_value_path_or_root_does_not_open() {
        let trace = trace(4, 40);
        let tree = trace.commit();
        let c = trace.commitment(&tree);
        let good = trace.open(&tree, 2, 1);
        assert!(good.verify(&c, 2, 1));
        let mut o = good.clone();
        o.values[5] += 1.0;
        assert!(!o.verify(&c, 2, 1));
        let mut o = good.clone();
        o.path[0] = None;
        assert!(!o.verify(&c, 2, 1));
        let mut o = good.clone();
        o.path.pop();
        assert!(!o.verify(&c, 2, 1));
        let mut o = good.clone();
        o.path.push(None);
        assert!(!o.verify(&c, 2, 1));
        let mut other = c;
        other.root[0] ^= 1;
        assert!(!good.verify(&other, 2, 1));
        // Another shape with the same number of leaves.
        let mut other = c;
        (other.stages, other.positions) = (3, 64);
        assert!(!good.verify(&other, 2, 1));
    }

    #[test]
    fn the_file_round_trips_and_another_shape_is_an_error() {
        let trace = trace(3, 20);
        let c = trace.commitment(&trace.commit());
        let mut file = Vec::new();
        trace.write(&mut file).unwrap();
        assert_eq!(Trace::read(&file[..], &c).unwrap(), trace);
        assert!(Trace::read(&file[..file.len() - 1], &c).is_err());
        file.push(0);
        assert!(Trace::read(&file[..], &c).is_err());
        file.pop();
        let other = Commitment { positions: 21, ..c };
        assert!(Trace::read(&file[..], &other).is_err());
    }
}
