//! The integer reference of Qwen2 with Q8_0 weights.
//!
//! This is a definition, not a copy of a Metal run. Every value is a
//! fixed-point integer with [`FRAC`] fraction bits, and every rounding is
//! [`round_div`]. The rules, in the order of the forward pass:
//!
//! - **Embedding:** the Q8_0 row of the token, `m · q · 2^e`, rounded.
//! - **RMSNorm:** `ms = round(Σ x² / n)` (units `2^(-2 FRAC)`),
//!   `r = ⌊√((ms + ε) · 2^(2 FRAC))⌋` (units `2^(-2 FRAC)`), and
//!   `y = round(x · g · 2^FRAC / r)`.
//! - **Matmul:** exact for each Q8_0 block, rounded once (see
//!   [`QMatrix::matmul`]), then plus the bias.
//! - **RoPE:** `cos` and `sin` from a table, `round(cos(p · θ^(-2i/d)))`,
//!   and `round((x₁ c − x₂ s) / 2^FRAC)` for each pair.
//! - **Scores:** `round(q · k / (8 · 2^FRAC))`. 8 is √64, the head size.
//! - **Softmax:** `z = s − max`, the table `E[i] = round(exp(−i / 1024))`
//!   at `i = round(−z · 1024)`, 0 below −20, `p = round(E · 2^FRAC / ΣE)`,
//!   and the output `round(Σ p v / 2^FRAC)`.
//! - **SiLU:** the table `S[i] = round(σ(i / 1024))` for `i` in
//!   ±16 · 1024 (clamped), and `round(g · S / 2^FRAC)`.
//! - **Repeat penalty 1.1:** `round(10 l / 11)` for `l ≥ 0`, else
//!   `round(11 l / 10)`, over the last 64 output tokens.
//! - **Greedy choice:** the largest logit. A tie takes the smaller ID.

use std::path::Path;
use std::sync::atomic::{AtomicI64, Ordering};

use anyhow::{Context, ensure};
use rayon::prelude::*;

use crate::fixed::{FRAC, ONE, isqrt, round_div, to_fixed};
use crate::weights::{Gguf, QMatrix};

/// The steps of the softmax and SiLU tables in one unit.
pub const TABLE_STEPS: i64 = 1024;
/// The exp table covers `[−EXP_RANGE, 0]`.
pub const EXP_RANGE: i64 = 20;
/// The SiLU table covers `[−SIG_RANGE, SIG_RANGE]`.
pub const SIG_RANGE: i64 = 16;
/// The repeat penalty and its window, as in the engine.
pub const PENALTY: (i128, i128) = (11, 10);
pub const PENALTY_LAST_N: usize = 64;
/// Scores and attention values must be below this, so that the sum of 64
/// products fits an `i64`: 64 · 2^28 · 2^28 = 2^62.
pub const MAX_ATTENTION: i64 = 1 << 28;

/// The shape of the model, from `config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct Shape {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}

impl Shape {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// One decoder layer.
pub struct Layer {
    pub q: QMatrix,
    pub k: QMatrix,
    pub v: QMatrix,
    pub o: QMatrix,
    pub q_bias: Vec<i64>,
    pub k_bias: Vec<i64>,
    pub v_bias: Vec<i64>,
    pub gate: QMatrix,
    pub up: QMatrix,
    pub down: QMatrix,
    pub norm1: Vec<i64>,
    pub norm2: Vec<i64>,
}

/// The largest absolute values seen, for the ranges that a proof needs.
#[derive(Debug, Default)]
pub struct Ranges {
    /// Of the residual stream.
    pub residual: AtomicI64,
    /// Of an input of a matmul.
    pub matmul_input: AtomicI64,
    /// Of q, k, and v after RoPE.
    pub attention: AtomicI64,
}

impl Ranges {
    fn see(cell: &AtomicI64, values: &[i64]) {
        let m = values.iter().map(|v| v.abs()).max().unwrap_or(0);
        cell.fetch_max(m, Ordering::Relaxed);
    }

    pub fn get(cell: &AtomicI64) -> i64 {
        cell.load(Ordering::Relaxed)
    }
}

pub struct IntModel {
    pub shape: Shape,
    pub embed: QMatrix,
    pub layers: Vec<Layer>,
    pub norm: Vec<i64>,
    /// ε of RMSNorm in units of `2^(-2 FRAC)`.
    eps: i128,
    exp_table: Vec<i64>,
    sig_table: Vec<i64>,
    /// `θ^(-2i/d)` for each pair of a head.
    inv_freq: Vec<f64>,
    pub ranges: Ranges,
}

/// The exp table: `E[i] = round(exp(−i / 1024) · 2^FRAC)`.
pub fn exp_table() -> Vec<i64> {
    (0..=EXP_RANGE * TABLE_STEPS)
        .map(|i| to_fixed((-(i as f64) / TABLE_STEPS as f64).exp()))
        .collect()
}

/// The sigmoid table: `S[i + 16 · 1024] = round(σ(i / 1024) · 2^FRAC)`.
pub fn sig_table() -> Vec<i64> {
    (-SIG_RANGE * TABLE_STEPS..=SIG_RANGE * TABLE_STEPS)
        .map(|i| to_fixed(1.0 / (1.0 + (-(i as f64) / TABLE_STEPS as f64).exp())))
        .collect()
}

/// The table index of a fixed-point value: `round(v · 1024)`.
fn table_index(v: i64) -> i64 {
    round_div(v as i128, (ONE / TABLE_STEPS) as i128) as i64
}

impl IntModel {
    /// Loads `config.json` and `model-q8_0.gguf` from `dir`.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let config = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", dir.display()))?;
        let shape: Shape = serde_json::from_str(&config)?;
        let mut g = Gguf::open(&dir.join("model-q8_0.gguf"))?;
        let mut layers = Vec::with_capacity(shape.num_hidden_layers);
        for l in 0..shape.num_hidden_layers {
            let p = format!("model.layers.{l}");
            layers.push(Layer {
                q: g.matrix(&format!("{p}.self_attn.q_proj.weight"))?,
                k: g.matrix(&format!("{p}.self_attn.k_proj.weight"))?,
                v: g.matrix(&format!("{p}.self_attn.v_proj.weight"))?,
                o: g.matrix(&format!("{p}.self_attn.o_proj.weight"))?,
                q_bias: g.vector(&format!("{p}.self_attn.q_proj.bias"))?,
                k_bias: g.vector(&format!("{p}.self_attn.k_proj.bias"))?,
                v_bias: g.vector(&format!("{p}.self_attn.v_proj.bias"))?,
                gate: g.matrix(&format!("{p}.mlp.gate_proj.weight"))?,
                up: g.matrix(&format!("{p}.mlp.up_proj.weight"))?,
                down: g.matrix(&format!("{p}.mlp.down_proj.weight"))?,
                norm1: g.vector(&format!("{p}.input_layernorm.weight"))?,
                norm2: g.vector(&format!("{p}.post_attention_layernorm.weight"))?,
            });
        }
        let embed = g.matrix("model.embed_tokens.weight")?;
        let norm = g.vector("model.norm.weight")?;
        let d = shape.head_dim();
        let inv_freq = (0..d / 2)
            .map(|i| shape.rope_theta.powf(-(2.0 * i as f64) / d as f64))
            .collect();
        let eps = (shape.rms_norm_eps * (ONE as f64) * (ONE as f64)).round() as i128;
        Ok(Self {
            shape,
            embed,
            layers,
            norm,
            eps,
            exp_table: exp_table(),
            sig_table: sig_table(),
            inv_freq,
            ranges: Ranges::default(),
        })
    }

    /// The embedding of `ids`, `[T, hidden]`.
    pub fn embed(&self, ids: &[u32]) -> Vec<i64> {
        ids.iter()
            .flat_map(|&i| self.embed.row_fixed(i as usize))
            .collect()
    }

    /// RMSNorm of each row of `xs` with the weight `g`.
    pub fn rms_norm(&self, xs: &[i64], g: &[i64]) -> Vec<i64> {
        let n = g.len();
        xs.par_chunks(n)
            .flat_map_iter(|row| {
                let ss: i128 = row.iter().map(|&v| v as i128 * v as i128).sum();
                let ms = round_div(ss, n as i128);
                // The root in units of 2^(-2 FRAC): 16 more bits than an
                // activation. With 2^-FRAC, a small input (the embedding)
                // has a root of about 1,000 steps, and a 1e-3 error.
                let r = isqrt(((ms + self.eps) as u128) << (2 * FRAC)) as i128;
                row.iter()
                    .zip(g)
                    .map(move |(&v, &w)| round_div((v as i128 * w as i128) << FRAC, r) as i64)
            })
            .collect()
    }

    fn matmul(&self, w: &QMatrix, xs: &[i64], bias: Option<&[i64]>) -> anyhow::Result<Vec<i64>> {
        Ranges::see(&self.ranges.matmul_input, xs);
        let mut y = w.matmul(xs)?;
        if let Some(b) = bias {
            for row in y.chunks_mut(b.len()) {
                row.iter_mut().zip(b).for_each(|(v, &c)| *v += c);
            }
        }
        Ok(y)
    }

    /// RoPE on `[T, heads · d]`, in place: pairs `(i, i + d/2)` of each head.
    fn rope(&self, xs: &mut [i64], heads: usize) {
        let d = self.shape.head_dim();
        let half = d / 2;
        xs.par_chunks_mut(heads * d)
            .enumerate()
            .for_each(|(pos, row)| {
                for (i, f) in self.inv_freq.iter().enumerate() {
                    let angle = pos as f64 * f;
                    let (c, s) = (to_fixed(angle.cos()) as i128, to_fixed(angle.sin()) as i128);
                    for h in 0..heads {
                        let (a, b) = (row[h * d + i] as i128, row[h * d + i + half] as i128);
                        row[h * d + i] = round_div(a * c - b * s, ONE as i128) as i64;
                        row[h * d + i + half] = round_div(b * c + a * s, ONE as i128) as i64;
                    }
                }
            });
    }

    /// Causal attention: `[T, heads · d]` from q, and `[T, kv_heads · d]`
    /// from k and v.
    fn attention(&self, q: &[i64], k: &[i64], v: &[i64]) -> Vec<i64> {
        let s = &self.shape;
        let (d, heads, kv_heads) = (s.head_dim(), s.num_attention_heads, s.num_key_value_heads);
        let group = heads / kv_heads;
        let t_len = q.len() / (heads * d);
        let scale = (ONE as i128) * (d as f64).sqrt() as i128;
        let rows: Vec<Vec<i64>> = (0..t_len * heads)
            .into_par_iter()
            .map(|th| {
                let (t, h) = (th / heads, th % heads);
                let kv = h / group;
                let qv = &q[t * heads * d + h * d..][..d];
                let scores: Vec<i64> = (0..=t)
                    .map(|j| {
                        let kr = &k[j * kv_heads * d + kv * d..][..d];
                        let dot: i64 = qv.iter().zip(kr).map(|(a, b)| a * b).sum();
                        round_div(dot as i128, scale) as i64
                    })
                    .collect();
                let max = *scores.iter().max().unwrap();
                let e: Vec<i64> = scores
                    .iter()
                    .map(|&sc| {
                        let i = table_index(max - sc);
                        if i > EXP_RANGE * TABLE_STEPS {
                            0
                        } else {
                            self.exp_table[i as usize]
                        }
                    })
                    .collect();
                let sum: i128 = e.iter().map(|&x| x as i128).sum();
                let p: Vec<i64> = e
                    .iter()
                    .map(|&x| round_div(x as i128 * ONE as i128, sum) as i64)
                    .collect();
                (0..d)
                    .map(|c| {
                        let acc: i64 = p
                            .iter()
                            .enumerate()
                            .map(|(j, &pj)| pj * v[j * kv_heads * d + kv * d + c])
                            .sum();
                        round_div(acc as i128, ONE as i128) as i64
                    })
                    .collect()
            })
            .collect();
        rows.concat()
    }

    /// One decoder layer on `xs`, `[T, hidden]`, from position 0.
    pub fn layer(&self, l: usize, xs: &[i64]) -> anyhow::Result<Vec<i64>> {
        let w = &self.layers[l];
        let s = &self.shape;
        Ranges::see(&self.ranges.residual, xs);
        let h = self.rms_norm(xs, &w.norm1);
        let mut q = self.matmul(&w.q, &h, Some(&w.q_bias))?;
        let mut k = self.matmul(&w.k, &h, Some(&w.k_bias))?;
        let v = self.matmul(&w.v, &h, Some(&w.v_bias))?;
        self.rope(&mut q, s.num_attention_heads);
        self.rope(&mut k, s.num_key_value_heads);
        for part in [&q, &k, &v] {
            Ranges::see(&self.ranges.attention, part);
            let m = part.iter().map(|x| x.abs()).max().unwrap_or(0);
            ensure!(
                m < MAX_ATTENTION,
                "layer {l}: q, k, or v outside ±2^28: {m}"
            );
        }
        let a = self.attention(&q, &k, &v);
        let o = self.matmul(&w.o, &a, None)?;
        let xs: Vec<i64> = xs.iter().zip(&o).map(|(a, b)| a + b).collect();
        let h = self.rms_norm(&xs, &w.norm2);
        let g = self.matmul(&w.gate, &h, None)?;
        let u = self.matmul(&w.up, &h, None)?;
        let act: Vec<i64> = g
            .par_iter()
            .zip(&u)
            .map(|(&g, &u)| {
                let i = table_index(g).clamp(-SIG_RANGE * TABLE_STEPS, SIG_RANGE * TABLE_STEPS);
                let sig = self.sig_table[(i + SIG_RANGE * TABLE_STEPS) as usize];
                let silu = round_div(g as i128 * sig as i128, ONE as i128);
                round_div(silu * u as i128, ONE as i128) as i64
            })
            .collect();
        let down = self.matmul(&w.down, &act, None)?;
        Ok(xs.iter().zip(&down).map(|(a, b)| a + b).collect())
    }

    /// The forward pass of `ids` from position 0. `on_stage` gets each
    /// residual stream (the embedding, then the output of each layer), and
    /// the output of the last norm last. Returns that output.
    pub fn forward(
        &self,
        ids: &[u32],
        on_stage: &mut dyn FnMut(usize, &[i64]),
    ) -> anyhow::Result<Vec<i64>> {
        let mut xs = self.embed(ids);
        for l in 0..self.layers.len() {
            on_stage(l, &xs);
            xs = self.layer(l, &xs)?;
        }
        on_stage(self.layers.len(), &xs);
        Ranges::see(&self.ranges.residual, &xs);
        let out = self.rms_norm(&xs, &self.norm);
        on_stage(self.layers.len() + 1, &out);
        Ok(out)
    }

    /// The logits of rows of the last norm output, `[n, vocab]`.
    pub fn logits(&self, rows: &[i64]) -> anyhow::Result<Vec<i64>> {
        self.matmul(&self.embed, rows, None)
    }
}

/// The repeat penalty over the last 64 tokens of `context`, in place.
pub fn apply_penalty(logits: &mut [i64], context: &[u32]) {
    let start = context.len().saturating_sub(PENALTY_LAST_N);
    let mut seen = std::collections::HashSet::new();
    for &t in &context[start..] {
        if !seen.insert(t) {
            continue;
        }
        if let Some(l) = logits.get_mut(t as usize) {
            let (num, den) = PENALTY;
            *l = if *l >= 0 {
                round_div(*l as i128 * den, num) as i64
            } else {
                round_div(*l as i128 * num, den) as i64
            };
        }
    }
}

/// The largest value. A tie takes the smaller index.
pub fn argmax(values: &[i64]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_have_their_end_values() {
        let e = exp_table();
        assert_eq!(e[0], ONE);
        assert_eq!(e.len() as i64, EXP_RANGE * TABLE_STEPS + 1);
        let s = sig_table();
        assert_eq!(s[(SIG_RANGE * TABLE_STEPS) as usize], ONE / 2);
        assert_eq!(s[0], 0);
        assert_eq!(*s.last().unwrap(), ONE);
    }

    #[test]
    fn the_penalty_divides_a_positive_logit_and_multiplies_a_negative_one() {
        let mut l = vec![11 * ONE, -10 * ONE, 5 * ONE];
        apply_penalty(&mut l, &[0, 1, 0]);
        assert_eq!(l, vec![10 * ONE, -11 * ONE, 5 * ONE]);
    }

    #[test]
    fn argmax_takes_the_first_of_a_tie() {
        assert_eq!(argmax(&[1, 3, 3, 2]), 1);
    }

    #[test]
    fn the_table_index_rounds_to_the_nearest_step() {
        assert_eq!(table_index(ONE), 1024);
        assert_eq!(table_index(ONE / 2048), 1);
        assert_eq!(table_index(-(ONE / 2048)), -1);
    }
}
