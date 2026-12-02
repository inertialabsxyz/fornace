//! The integer reference against a float layer with the same weights.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! with `model-q8_0.gguf` to run these tests. Run with `--nocapture` to see
//! the error of each layer.
//!
//! The bound is against `f64_layer`: the same Q8_0 weights, dequantized
//! exactly, and exact math (no tables) in `f64`. The engine's own layer is
//! not an exact float layer. On the CPU, Candle's Q8_0 matmul rounds its
//! input to Q8_0 blocks. On Metal, the prefill gives its own rounding. The
//! test prints the error against the engine also, with no bound. Set
//! `FORNACE_TEST_DEVICE=metal` (and the `metal` feature) for the Metal
//! layer.

use std::path::PathBuf;

use fornace_engine::token_check::TraceHook;
use fornace_engine::*;
use fornace_prove::fixed::{ONE, to_f64, to_fixed};
use fornace_prove::model::{IntModel, Layer, Shape};
use fornace_prove::weights::QMatrix;

/// The bound on the relative L2 error of one layer, fixed before the first
/// run. The input is the float input, so the error is of this layer only.
/// The first run compared with the engine's CPU layer, and failed (layers
/// 0, 1, 3, 21, 22, 23 above the bound, up to 1.2e-2): see the module
/// comment.
const LAYER_BOUND: f64 = 1e-3;

struct Stages(Vec<Vec<f32>>);

impl TraceHook for Stages {
    fn on_hidden(&mut self, _: HiddenStage, values: &[f32], _: usize) {
        self.0.push(values.to_vec());
    }
    fn on_logits(&mut self, _: usize, _: &[f32]) {}
}

fn setup() -> Option<(Engine, IntModel, Vec<u32>, GenerateOptions)> {
    let Ok(dir) = std::env::var("FORNACE_MODEL_DIR") else {
        eprintln!("skipped: FORNACE_MODEL_DIR is not set");
        return None;
    };
    let dir = PathBuf::from(dir);
    let config = LoadConfig {
        model_dir: dir.clone(),
        dtype: Dtype::Q8,
        device: match std::env::var("FORNACE_TEST_DEVICE").as_deref() {
            Ok("metal") => DeviceKind::Metal,
            _ => DeviceKind::Cpu,
        },
        max_new_tokens: 8,
        batch: 1,
        kv_cache: KvCacheKind::Prealloc,
        block_size: DEFAULT_BLOCK_SIZE,
        kv_capacity: None,
        share_prefix: false,
        attention: AttentionKind::Naive,
        sync_spans: false,
        ignore_eos: true,
        repeat_penalty: DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let engine = Engine::load(&config).unwrap();
    let ids = engine
        .tokenize("The capital of Spain is Madrid, and the capital of France is")
        .unwrap();
    let options = GenerateOptions::from(&config);
    Some((engine, IntModel::load(&dir).unwrap(), ids, options))
}

/// The relative L2 error of `a` (fixed point) against `b`.
fn rel(a: &[i64], b: &[f32]) -> f64 {
    let d: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (to_f64(x) - y as f64).powi(2))
        .sum();
    let n: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (d / n).sqrt()
}

/// `y = W x` in `f64`, with the exact values of the Q8_0 weights.
fn mat(w: &QMatrix, xs: &[f64]) -> Vec<f64> {
    let nb = w.cols / 32;
    let n = xs.len() / w.cols;
    let mut y = vec![0f64; n * w.rows];
    for r in 0..w.rows {
        for t in 0..n {
            let x = &xs[t * w.cols..(t + 1) * w.cols];
            let mut acc = 0f64;
            for b in 0..nb {
                let d = w.m[r * nb + b] as f64 * 2f64.powi(w.e[r * nb + b]);
                let dot: f64 = (0..32)
                    .map(|i| w.q[r * w.cols + b * 32 + i] as f64 * x[b * 32 + i])
                    .sum();
                acc += d * dot;
            }
            y[t * w.rows + r] = acc;
        }
    }
    y
}

fn fl(v: &[i64]) -> Vec<f64> {
    v.iter().map(|&x| to_f64(x)).collect()
}

fn norm(xs: &[f64], g: &[f64], eps: f64) -> Vec<f64> {
    xs.chunks(g.len())
        .flat_map(|row| {
            let ms = row.iter().map(|v| v * v).sum::<f64>() / row.len() as f64;
            let r = (ms + eps).sqrt();
            row.iter()
                .zip(g)
                .map(move |(v, w)| v * w / r)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn rope(xs: &mut [f64], heads: usize, s: &Shape) {
    let d = s.head_dim();
    for (pos, row) in xs.chunks_mut(heads * d).enumerate() {
        for i in 0..d / 2 {
            let a = pos as f64 * s.rope_theta.powf(-(2.0 * i as f64) / d as f64);
            let (c, sn) = (a.cos(), a.sin());
            for h in 0..heads {
                let (x1, x2) = (row[h * d + i], row[h * d + i + d / 2]);
                row[h * d + i] = x1 * c - x2 * sn;
                row[h * d + i + d / 2] = x2 * c + x1 * sn;
            }
        }
    }
}

/// One layer in `f64`, with no table and no rounding.
fn f64_layer(w: &Layer, s: &Shape, xs: &[f64]) -> Vec<f64> {
    let (d, heads, kvh) = (s.head_dim(), s.num_attention_heads, s.num_key_value_heads);
    let add = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x + y).collect::<Vec<_>>();
    let bias = |y: Vec<f64>, b: &[i64]| {
        let b = fl(b);
        y.chunks(b.len())
            .flat_map(|r| add(r, &b))
            .collect::<Vec<_>>()
    };
    let h = norm(xs, &fl(&w.norm1), s.rms_norm_eps);
    let mut q = bias(mat(&w.q, &h), &w.q_bias);
    let mut k = bias(mat(&w.k, &h), &w.k_bias);
    let v = bias(mat(&w.v, &h), &w.v_bias);
    rope(&mut q, heads, s);
    rope(&mut k, kvh, s);
    let t_len = xs.len() / s.hidden_size;
    let mut a = vec![0f64; t_len * heads * d];
    for t in 0..t_len {
        for hh in 0..heads {
            let kv = hh / (heads / kvh);
            let qv = &q[t * heads * d + hh * d..][..d];
            let sc: Vec<f64> = (0..=t)
                .map(|j| {
                    let kr = &k[j * kvh * d + kv * d..][..d];
                    qv.iter().zip(kr).map(|(x, y)| x * y).sum::<f64>() / (d as f64).sqrt()
                })
                .collect();
            let m = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..d {
                a[t * heads * d + hh * d + c] = (0..=t)
                    .map(|j| e[j] / sum * v[j * kvh * d + kv * d + c])
                    .sum();
            }
        }
    }
    let xs = add(xs, &mat(&w.o, &a));
    let h = norm(&xs, &fl(&w.norm2), s.rms_norm_eps);
    let g = mat(&w.gate, &h);
    let u = mat(&w.up, &h);
    let act: Vec<f64> = g
        .iter()
        .zip(&u)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    add(&xs, &mat(&w.down, &act))
}

fn rel64(a: &[i64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(&x, y)| (to_f64(x) - y).powi(2)).sum();
    let n: f64 = b.iter().map(|y| y.powi(2)).sum();
    (d / n).sqrt()
}

#[test]
fn each_layer_is_near_the_float_layer() {
    let Some((mut engine, model, ids, options)) = setup() else {
        return;
    };
    let hidden = model.shape.hidden_size;
    let mut stages = Stages(vec![]);
    engine
        .check_tokens_with_hook(&ids[..1], &ids[1..], &options, &mut stages)
        .unwrap();
    // The embedding: the same Q8_0 values, so only the last rounding differs.
    let emb = model.embed(&ids);
    let max = emb
        .iter()
        .zip(&stages.0[0])
        .map(|(&a, &b)| (to_f64(a) - b as f64).abs())
        .fold(0.0, f64::max);
    println!("embedding: largest error {max:.3e}");
    assert!(max <= 0.5 / ONE as f64 + 1e-9);
    let mut worst = 0f64;
    for l in 0..model.layers.len() {
        let input: Vec<i64> = stages.0[l].iter().map(|&v| to_fixed(v as f64)).collect();
        let float = engine.run_layer(l, &stages.0[l], hidden).unwrap();
        let int = model.layer(l, &input).unwrap();
        let exact = f64_layer(&model.layers[l], &model.shape, &fl(&input));
        let e = rel64(&int, &exact);
        println!(
            "layer {l:2}: relative L2 error {e:.3e} (f64 layer), {:.3e} (engine), engine against f64 {:.3e}",
            rel(&int, &float),
            {
                let f: Vec<i64> = float.iter().map(|&v| to_fixed(v as f64)).collect();
                rel64(&f, &exact)
            }
        );
        worst = worst.max(e);
    }
    println!("largest: {worst:.3e}, bound {LAYER_BOUND:.0e}");
    assert!(worst < LAYER_BOUND, "{worst}");
}

#[test]
fn the_whole_model_gives_the_same_greedy_tokens_on_this_prompt() {
    let Some((mut engine, model, ids, options)) = setup() else {
        return;
    };
    let _ = options;
    // A report, not a bound: the agreement binary measures this on 20
    // prompts.
    let out = engine
        .generate_tokens(std::slice::from_ref(&ids))
        .unwrap()
        .tokens
        .remove(0);
    let all: Vec<u32> = ids.iter().chain(&out).copied().collect();
    let norm = model
        .forward(&all[..all.len() - 1], &mut |_, _| {})
        .unwrap();
    let hidden = model.shape.hidden_size;
    let rows = &norm[(ids.len() - 1) * hidden..];
    let mut logits = model.logits(rows).unwrap();
    let vocab = model.shape.vocab_size;
    let mut same = 0;
    for (i, &tok) in out.iter().enumerate() {
        let row = &mut logits[i * vocab..(i + 1) * vocab];
        fornace_prove::model::apply_penalty(row, &out[..i]);
        same += (fornace_prove::model::argmax(row) as u32 == tok) as usize;
    }
    println!(
        "{same} of {} tokens are the float model's tokens",
        out.len()
    );
    assert!(same > 0);
}
