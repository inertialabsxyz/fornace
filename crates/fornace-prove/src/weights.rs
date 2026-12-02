//! The Q8_0 weights of `model-q8_0.gguf` as integers.
//!
//! A Q8_0 block holds 32 weights `q` of 8 bits and one f16 scale `d`, and
//! a weight is `d · q`. Each scale is an exact `m · 2^e` (see
//! [`f16_parts`]), so the matmul of a block with a fixed-point input is an
//! exact integer, and only its last step rounds.

use std::path::Path;

use anyhow::{Context, bail, ensure};
use candle_core::Device;
use candle_core::quantized::{GgmlDType, gguf_file};
use rayon::prelude::*;

use crate::fixed::{FRAC, f16_parts, shift_round, to_fixed};

/// The number of weights in a Q8_0 block.
pub const BLOCK: usize = 32;

/// The largest input of a matmul, so that the sum of one block fits an
/// `i64` with no overflow: 32 · 128 · 2^50 = 2^62.
pub const MAX_INPUT: i64 = 1 << 50;

/// A Q8_0 matrix of `rows × cols`. Row `r` is output `r`.
#[derive(Debug, Clone)]
pub struct QMatrix {
    pub rows: usize,
    pub cols: usize,
    /// The weights, row by row.
    pub q: Vec<i8>,
    /// The mantissa of the scale of each block, row by row.
    pub m: Vec<i32>,
    /// The exponent of the scale of each block, row by row.
    pub e: Vec<i32>,
    /// The smallest exponent of all blocks.
    pub e_min: i32,
}

impl QMatrix {
    /// The blocks of one row.
    pub fn blocks(&self) -> usize {
        self.cols / BLOCK
    }

    /// The exact sum of one row with `x` (fixed point), as an integer in
    /// units of `2^(e_min - FRAC)`.
    fn row_sum(&self, r: usize, x: &[i64]) -> i128 {
        let nb = self.blocks();
        let q = &self.q[r * self.cols..(r + 1) * self.cols];
        let mut acc = 0i128;
        for b in 0..nb {
            let xs = &x[b * BLOCK..(b + 1) * BLOCK];
            let qs = &q[b * BLOCK..(b + 1) * BLOCK];
            let dot: i64 = qs.iter().zip(xs).map(|(&w, &v)| w as i64 * v).sum();
            let i = r * nb + b;
            acc += ((self.m[i] as i128) * dot as i128) << (self.e[i] - self.e_min);
        }
        acc
    }

    /// `y = W x` for each row of `xs` (`[n, cols]`, fixed point). Gives
    /// `[n, rows]`, fixed point, each value rounded once.
    pub fn matmul(&self, xs: &[i64]) -> anyhow::Result<Vec<i64>> {
        ensure!(xs.len().is_multiple_of(self.cols), "input shape");
        if let Some(v) = xs.iter().find(|v| v.abs() >= MAX_INPUT) {
            bail!("a matmul input is outside ±2^50: {v}");
        }
        let n = xs.len() / self.cols;
        let mut out = vec![0i64; n * self.rows];
        // One task for each row: each row of weights is read once for all
        // inputs.
        let cols: Vec<Vec<i64>> = (0..self.rows)
            .into_par_iter()
            .map(|r| {
                (0..n)
                    .map(|t| {
                        let acc = self.row_sum(r, &xs[t * self.cols..(t + 1) * self.cols]);
                        shift_round(acc, self.e_min) as i64
                    })
                    .collect()
            })
            .collect();
        for (r, col) in cols.into_iter().enumerate() {
            for (t, v) in col.into_iter().enumerate() {
                out[t * self.rows + r] = v;
            }
        }
        Ok(out)
    }

    /// Row `r` as fixed-point values: the embedding of token `r`.
    pub fn row_fixed(&self, r: usize) -> Vec<i64> {
        let nb = self.blocks();
        (0..self.cols)
            .map(|c| {
                let i = r * nb + c / BLOCK;
                let v = (self.m[i] as i128) * self.q[r * self.cols + c] as i128;
                shift_round(v, self.e[i] + FRAC as i32) as i64
            })
            .collect()
    }
}

/// A GGUF file of Q8_0 weights and F32 vectors.
pub struct Gguf {
    file: std::fs::File,
    content: gguf_file::Content,
}

impl Gguf {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let mut file =
            std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)?;
        Ok(Self { file, content })
    }

    /// A Q8_0 matrix.
    pub fn matrix(&mut self, name: &str) -> anyhow::Result<QMatrix> {
        let t = self.content.tensor(&mut self.file, name, &Device::Cpu)?;
        ensure!(t.dtype() == GgmlDType::Q8_0, "{name} is not Q8_0");
        let (rows, cols) = t.shape().dims2()?;
        ensure!(cols.is_multiple_of(BLOCK), "{name}: columns");
        let data = t.data()?;
        let nblocks = rows * cols / BLOCK;
        ensure!(data.len() == nblocks * 34, "{name}: size");
        let (mut q, mut m, mut e) = (
            Vec::with_capacity(rows * cols),
            Vec::with_capacity(nblocks),
            Vec::with_capacity(nblocks),
        );
        for block in data.as_chunks::<34>().0 {
            let bits = u16::from_le_bytes([block[0], block[1]]);
            let (mm, ee) = f16_parts(bits).with_context(|| format!("{name}: scale"))?;
            m.push(mm);
            e.push(ee);
            q.extend(block[2..].iter().map(|&b| b as i8));
        }
        let e_min = *e.iter().min().unwrap_or(&0);
        Ok(QMatrix {
            rows,
            cols,
            q,
            m,
            e,
            e_min,
        })
    }

    /// An F32 vector (a bias or a norm weight), as fixed-point values.
    pub fn vector(&mut self, name: &str) -> anyhow::Result<Vec<i64>> {
        let t = self.content.tensor(&mut self.file, name, &Device::Cpu)?;
        ensure!(t.dtype() == GgmlDType::F32, "{name} is not F32");
        let v: Vec<f32> = t.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?;
        Ok(v.into_iter().map(|x| to_fixed(x as f64)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::ONE;

    /// One row of two blocks: scales 0.5 (1024 · 2^-11) and 0.25.
    fn matrix() -> QMatrix {
        let mut q = vec![0i8; 64];
        q[0] = 2;
        q[1] = -3;
        q[32] = 4;
        QMatrix {
            rows: 1,
            cols: 64,
            q,
            m: vec![1024, 1024],
            e: vec![-11, -12],
            e_min: -12,
        }
    }

    #[test]
    fn the_matmul_is_exact_before_the_last_rounding() {
        let w = matrix();
        let mut x = vec![0i64; 64];
        x[0] = ONE; // 1.0
        x[1] = ONE / 2; // 0.5
        x[32] = 3; // 3 · 2^-16
        // 0.5 · (2 · 1 − 3 · 0.5) + 0.25 · 4 · 3 · 2^-16 = 0.25 + 3 · 2^-16.
        assert_eq!(w.matmul(&x).unwrap(), vec![ONE / 4 + 3]);
        // 0.5 · (2 − 3) · 2^-16 = −0.5 · 2^-16 rounds away from zero.
        let mut x = vec![0i64; 64];
        x[0] = 1;
        x[1] = 1;
        assert_eq!(w.matmul(&x).unwrap(), vec![-1]);
    }

    #[test]
    fn an_embedding_row_is_the_scale_times_the_weight() {
        let row = matrix().row_fixed(0);
        assert_eq!(row[0], ONE);
        assert_eq!(row[1], -3 * ONE / 2);
        assert_eq!(row[32], ONE);
    }

    #[test]
    fn a_large_input_is_an_error() {
        let mut x = vec![0i64; 64];
        x[5] = MAX_INPUT;
        assert!(matrix().matmul(&x).is_err());
    }
}
