//! The agreement of the integer reference with the Metal run.
//!
//! For each prompt: the engine generates on Metal (Q8_0, greedy, repeat
//! penalty 1.1). Then the integer reference runs one forward pass of the
//! prompt and that output, and chooses a token at each output position,
//! with the output before it as the context. A position agrees if the
//! reference chooses the Metal token. The first position that does not
//! agree is where a generation by the reference would start to differ.
//! The program also compares each stage of the residual stream with the
//! Metal values of the same tokens.

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context;
use clap::Parser;
use fornace_engine::token_check::TraceHook;
use fornace_engine::*;
use fornace_prove::fixed::to_f64;
use fornace_prove::model::{IntModel, Ranges, apply_penalty, argmax};
use serde_json::json;

#[derive(Parser)]
struct Args {
    /// The model directory, with `model-q8_0.gguf`.
    #[arg(long, default_value = "models/qwen2.5-0.5b-instruct")]
    model: PathBuf,
    /// A directory of prompt files (`*.txt`).
    #[arg(long, default_value = "bench/prompts/receipt")]
    prompts: PathBuf,
    #[arg(long, default_value_t = 256)]
    max_new_tokens: usize,
    #[arg(long, default_value = "fused")]
    attention: AttentionKind,
    /// The weights of the Metal run. The reference always uses Q8_0, so
    /// another value is a control: it must give differences.
    #[arg(long, default_value = "q8")]
    dtype: Dtype,
    /// One JSON line for each prompt is appended here.
    #[arg(long)]
    out: PathBuf,
}

/// The Metal values of each stage, and the Metal logits at each position.
struct Metal {
    output: Vec<u32>,
    stages: Vec<Vec<f32>>,
    /// For each position: the Metal choice after the penalty, and the
    /// logit of each token that `wanted` names, after the penalty.
    choice: Vec<u32>,
    wanted: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
}

impl TraceHook for Metal {
    fn on_hidden(&mut self, _: HiddenStage, values: &[f32], _: usize) {
        self.stages.push(values.to_vec());
    }
    fn on_logits(&mut self, index: usize, logits: &[f32]) {
        if index >= self.output.len() {
            return;
        }
        // The engine's penalty: Candle's rule in `f32`.
        let mut l = logits.to_vec();
        let ctx = &self.output[..index];
        let mut seen = std::collections::HashSet::new();
        for &t in &ctx[ctx.len().saturating_sub(64)..] {
            if seen.insert(t) {
                let v = &mut l[t as usize];
                *v = if *v >= 0.0 { *v / 1.1 } else { *v * 1.1 };
            }
        }
        let best = (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b });
        self.choice.push(best as u32);
        self.logits
            .push(self.wanted[index].iter().map(|&t| l[t as usize]).collect());
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let config = LoadConfig {
        model_dir: args.model.clone(),
        dtype: args.dtype,
        device: DeviceKind::Metal,
        max_new_tokens: args.max_new_tokens,
        batch: 1,
        kv_cache: KvCacheKind::Prealloc,
        block_size: DEFAULT_BLOCK_SIZE,
        kv_capacity: None,
        share_prefix: false,
        attention: args.attention,
        sync_spans: false,
        ignore_eos: true,
        repeat_penalty: DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let options = GenerateOptions::from(&config);
    let mut engine = Engine::load(&config)?;
    let model = IntModel::load(&args.model)?;
    let (hidden, vocab) = (model.shape.hidden_size, model.shape.vocab_size);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&args.prompts)
        .with_context(|| format!("read {}", args.prompts.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::result::Result<_, _>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "txt"));
    files.sort();
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)?;
    for file in &files {
        let name = file.file_stem().unwrap().to_string_lossy().to_string();
        let prompt = engine.tokenize(&std::fs::read_to_string(file)?)?;
        let output = engine
            .generate_tokens(std::slice::from_ref(&prompt))?
            .tokens
            .remove(0);
        let (p, n) = (prompt.len(), output.len());
        let all: Vec<u32> = prompt.iter().chain(&output).copied().collect();

        // The reference: one pass over the prompt and the output.
        let start = Instant::now();
        let mut stages: Vec<Vec<i64>> = vec![];
        let norm = model.forward(&all, &mut |_, v| stages.push(v.to_vec()))?;
        let mut ref_choice = vec![];
        let mut ref_info = vec![];
        for chunk in (0..n).collect::<Vec<_>>().chunks(32) {
            let rows: Vec<i64> = chunk
                .iter()
                .flat_map(|&i| norm[(p - 1 + i) * hidden..(p + i) * hidden].iter().copied())
                .collect();
            let mut logits = model.logits(&rows)?;
            for (k, &i) in chunk.iter().enumerate() {
                let row = &mut logits[k * vocab..(k + 1) * vocab];
                apply_penalty(row, &output[..i]);
                let c = argmax(row);
                let mut sorted = row.to_vec();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                ref_choice.push(c as u32);
                // The margin of the reference choice over the Metal token,
                // and the gap between the two largest logits.
                ref_info.push((
                    to_f64(row[c] - row[output[i] as usize]),
                    to_f64(sorted[0] - sorted[1]),
                ));
            }
        }
        let ref_ms = start.elapsed().as_secs_f64() * 1e3;

        // Metal: the same tokens, one prefill, with the values of each stage.
        let start = Instant::now();
        let mut metal = Metal {
            output: output.clone(),
            stages: vec![],
            choice: vec![],
            wanted: (0..n).map(|i| vec![output[i], ref_choice[i]]).collect(),
            logits: vec![],
        };
        engine.check_tokens_with_hook(&prompt, &output, &options, &mut metal)?;
        let metal_ms = start.elapsed().as_secs_f64() * 1e3;

        let same = (0..n).filter(|&i| ref_choice[i] == output[i]).count();
        let first = (0..n).find(|&i| ref_choice[i] != output[i]);
        let diffs: Vec<_> = (0..n)
            .filter(|&i| ref_choice[i] != output[i])
            .map(|i| {
                json!({
                    "index": i,
                    "metal": output[i],
                    "reference": ref_choice[i],
                    "reference_margin": ref_info[i].0,
                    "reference_gap": ref_info[i].1,
                    "metal_margin": (metal.logits[i][0] - metal.logits[i][1]) as f64,
                    "metal_prefill_choice": metal.choice[i],
                })
            })
            .collect();
        // The relative L2 difference of each stage, over all positions and
        // without position 0.
        let rel = |a: &[i64], b: &[f32]| {
            let d: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (to_f64(x) - y as f64).powi(2))
                .sum();
            let m: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
            (d / m).sqrt()
        };
        let stage_rel: Vec<f64> = stages
            .iter()
            .zip(&metal.stages)
            .map(|(a, b)| rel(a, b))
            .collect();
        let stage_rel_after_0: Vec<f64> = stages
            .iter()
            .zip(&metal.stages)
            .map(|(a, b)| rel(&a[hidden..], &b[hidden..]))
            .collect();
        let gaps: Vec<f64> = ref_info.iter().map(|x| x.1).collect();
        let line = json!({
            "prompt": name,
            "metal_dtype": args.dtype.to_string(),
            "prompt_tokens": p,
            "output_tokens": n,
            "same": same,
            "first_difference": first,
            "differences": diffs,
            "metal_prefill_same": (0..n).filter(|&i| metal.choice[i] == output[i]).count(),
            "reference_smallest_gap": gaps.iter().cloned().fold(f64::MAX, f64::min),
            "stage_rel_l2": stage_rel,
            "stage_rel_l2_without_position_0": stage_rel_after_0,
            "reference_ms": ref_ms,
            "metal_check_ms": metal_ms,
            "ranges": {
                "residual": to_f64(Ranges::get(&model.ranges.residual)),
                "matmul_input": to_f64(Ranges::get(&model.ranges.matmul_input)),
                "attention": to_f64(Ranges::get(&model.ranges.attention)),
            },
        });
        writeln!(out, "{line}")?;
        println!(
            "{name}: {same} of {n} the same, first difference {first:?}, {} differences, reference {ref_ms:.0} ms",
            diffs.len()
        );
    }
    Ok(())
}
