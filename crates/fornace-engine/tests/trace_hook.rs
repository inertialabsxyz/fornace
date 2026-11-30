//! A trace hook that records nothing keeps the result of `check_tokens`, and
//! a hook gets each stage of the forward pass.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! to run these tests. With the `metal` feature, they run on Metal.

use std::ops::ControlFlow;
use std::path::PathBuf;

use fornace_engine::token_check::TraceHook;
use fornace_engine::{
    AttentionKind, DeviceKind, Dtype, Engine, Error, GenerateOptions, HiddenStage, KvCacheKind,
    LoadConfig,
};

const DEVICE: DeviceKind = if cfg!(feature = "metal") {
    DeviceKind::Metal
} else {
    DeviceKind::Cpu
};
const ATTENTIONS: &[AttentionKind] = if cfg!(feature = "metal") {
    &[AttentionKind::Naive, AttentionKind::Fused]
} else {
    &[AttentionKind::Naive]
};
const PROMPT: &str = "The capital of Spain is";
const NEW_TOKENS: usize = 24;

fn engine(attention: AttentionKind) -> Option<(Engine, LoadConfig)> {
    engine_with(attention, Dtype::F16, KvCacheKind::default())
}

fn engine_with(
    attention: AttentionKind,
    dtype: Dtype,
    kv_cache: KvCacheKind,
) -> Option<(Engine, LoadConfig)> {
    let Ok(model_dir) = std::env::var("FORNACE_MODEL_DIR") else {
        eprintln!("skipped: FORNACE_MODEL_DIR is not set");
        return None;
    };
    let config = LoadConfig {
        model_dir: PathBuf::from(model_dir),
        dtype,
        device: DEVICE,
        max_new_tokens: NEW_TOKENS,
        batch: 1,
        kv_cache,
        block_size: fornace_engine::DEFAULT_BLOCK_SIZE,
        kv_capacity: None,
        share_prefix: false,
        attention,
        sync_spans: false,
        ignore_eos: true,
        repeat_penalty: fornace_engine::DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let engine = Engine::load(&config).expect("load the engine");
    Some((engine, config))
}

struct Nothing;

impl TraceHook for Nothing {
    fn on_hidden(&mut self, _: HiddenStage, _: &[f32], _: usize) {}
    fn on_logits(&mut self, _: usize, _: &[f32]) {}
}

#[derive(Default)]
struct Record {
    stages: Vec<(HiddenStage, Vec<f32>, usize)>,
    logits: Vec<(usize, Vec<f32>)>,
}

impl TraceHook for Record {
    fn on_hidden(&mut self, stage: HiddenStage, values: &[f32], hidden: usize) {
        self.stages.push((stage, values.to_vec(), hidden));
    }
    fn on_logits(&mut self, index: usize, logits: &[f32]) {
        self.logits.push((index, logits.to_vec()));
    }
}

fn generate(engine: &mut Engine, options: &GenerateOptions) -> Vec<u32> {
    engine
        .generate_stream(PROMPT, options, &mut |_| ControlFlow::Continue(()))
        .expect("generate")
        .tokens
        .remove(0)
}

#[test]
fn a_hook_that_records_nothing_keeps_the_tokens() {
    for &attention in ATTENTIONS {
        let Some((mut engine, config)) = engine(attention) else {
            return;
        };
        for temperature in [None, Some(0.8)] {
            let options = GenerateOptions {
                temperature,
                ..GenerateOptions::from(&config)
            };
            let prompt = engine.tokenize(PROMPT).unwrap();
            let before = generate(&mut engine, &options);
            let without = engine.check_tokens(&prompt, &before, &options).unwrap();
            let with = engine
                .check_tokens_with_hook(&prompt, &before, &options, &mut Nothing)
                .unwrap();
            assert_eq!(without, with, "{attention} {temperature:?}");
            // The hook leaves no state that changes the next generation.
            assert_eq!(generate(&mut engine, &options), before);
        }
    }
}

#[test]
fn a_hook_gets_each_stage_and_the_logits() {
    for &attention in ATTENTIONS {
        let Some((mut engine, config)) = engine(attention) else {
            return;
        };
        let options = GenerateOptions::from(&config);
        let prompt = engine.tokenize(PROMPT).unwrap();
        let output = generate(&mut engine, &options);
        let mut record = Record::default();
        let check = engine
            .check_tokens_with_hook(&prompt, &output, &options, &mut record)
            .unwrap();

        let layers = record.stages.len() - 2;
        let expected: Vec<HiddenStage> = (0..=layers)
            .map(HiddenStage::Residual)
            .chain([HiddenStage::Norm])
            .collect();
        let stages: Vec<HiddenStage> = record.stages.iter().map(|s| s.0).collect();
        assert_eq!(stages, expected);
        let seq = prompt.len() + output.len();
        for (stage, values, hidden) in &record.stages {
            assert_eq!(values.len(), seq * hidden, "{stage:?}");
            assert!(values.iter().all(|v| v.is_finite()), "{stage:?}");
        }
        // Each layer changes the residual stream.
        for pair in record.stages.windows(2) {
            assert_ne!(pair[0].1, pair[1].1, "{:?}", pair[1].0);
        }

        let indexes: Vec<usize> = record.logits.iter().map(|l| l.0).collect();
        assert_eq!(indexes, (0..=output.len()).collect::<Vec<_>>());
        // The first logits have no repeat penalty, so their top token is the
        // greedy choice.
        let first = &record.logits[0].1;
        let top = (0..first.len()).max_by(|&a, &b| first[a].total_cmp(&first[b]));
        assert_eq!(top, Some(check.positions[0].drawn as usize));
    }
}

/// The residual streams of a trace of a short generation, and its width.
fn residuals(engine: &mut Engine, config: &LoadConfig) -> (Vec<Vec<f32>>, usize) {
    let options = GenerateOptions::from(config);
    let prompt = engine.tokenize(PROMPT).unwrap();
    let output = generate(engine, &options);
    let mut record = Record::default();
    engine
        .check_tokens_with_hook(&prompt, &output, &options, &mut record)
        .unwrap();
    let hidden = record.stages[0].2;
    let streams = record
        .stages
        .into_iter()
        .filter(|s| s.0 != HiddenStage::Norm)
        .map(|s| s.1)
        .collect();
    (streams, hidden)
}

#[test]
fn one_layer_gives_the_next_residual_stream() {
    for &attention in ATTENTIONS {
        for kv_cache in [KvCacheKind::default(), KvCacheKind::Paged] {
            for dtype in [Dtype::F16, Dtype::Q8, Dtype::Q4] {
                let Some((mut engine, config)) = engine_with(attention, dtype, kv_cache) else {
                    return;
                };
                let options = GenerateOptions::from(&config);
                let before = generate(&mut engine, &options);
                let (streams, hidden) = residuals(&mut engine, &config);
                for (layer, pair) in streams.windows(2).enumerate() {
                    let out = engine.run_layer(layer, &pair[0], hidden).unwrap();
                    assert!(out == pair[1], "{attention} {kv_cache} {dtype} {layer}");
                }
                assert_eq!(generate(&mut engine, &options), before);

                let layers = streams.len() - 1;
                assert!(matches!(
                    engine.run_layer(layers, &streams[0], hidden),
                    Err(Error::LayerOutsideModel { .. })
                ));
                for bad in [&streams[0][1..], &[]] {
                    assert!(matches!(
                        engine.run_layer(0, bad, hidden),
                        Err(Error::HiddenShape { .. })
                    ));
                }
            }
        }
    }
}

#[test]
fn a_changed_input_changes_the_output_of_the_layer() {
    let Some((mut engine, config)) = engine(ATTENTIONS[0]) else {
        return;
    };
    let (streams, hidden) = residuals(&mut engine, &config);
    let mut changed = streams[3].clone();
    changed[7] += 1.0;
    let out = engine.run_layer(3, &changed, hidden).unwrap();
    assert_ne!(out, streams[4]);
}

#[test]
fn the_ends_of_the_trace_give_the_same_bits() {
    for &attention in ATTENTIONS {
        for dtype in [Dtype::F16, Dtype::Q8, Dtype::Q4] {
            let Some((mut engine, config)) = engine_with(attention, dtype, KvCacheKind::default())
            else {
                return;
            };
            let options = GenerateOptions::from(&config);
            let prompt = engine.tokenize(PROMPT).unwrap();
            let output = generate(&mut engine, &options);
            let mut record = Record::default();
            engine
                .check_tokens_with_hook(&prompt, &output, &options, &mut record)
                .unwrap();
            let ids = [&prompt[..], &output].concat();
            let hidden = record.stages[0].2;
            assert!(engine.embed(&ids).unwrap() == record.stages[0].1, "{dtype}");
            let mut other = ids.clone();
            other[3] += 1;
            assert!(engine.embed(&other).unwrap() != record.stages[0].1);

            // The output rows, and a few rows that are not neighbours.
            let n = record.stages.len();
            let (last, norm) = (&record.stages[n - 2].1, &record.stages[n - 1].1);
            let rows: Vec<usize> = (0..=output.len()).collect();
            let first = prompt.len() - 1;
            for pick in [&rows[..], &[1, 5, 6, 20]] {
                let mut values = Vec::new();
                for &i in pick {
                    values.extend_from_slice(&last[(first + i) * hidden..(first + i + 1) * hidden]);
                }
                let out = engine.output(&values, hidden).unwrap();
                assert_eq!(out.len(), pick.len());
                for (o, &i) in out.iter().zip(pick) {
                    let p = first + i;
                    assert!(o.norm == norm[p * hidden..(p + 1) * hidden], "{dtype} {i}");
                    assert!(o.logits == record.logits[i].1, "{dtype} {i}");
                }
            }
            assert!(matches!(
                engine.output(&last[1..], hidden),
                Err(Error::HiddenShape { .. })
            ));
            assert!(matches!(
                engine.embed(&[u32::MAX]),
                Err(Error::TokenOutsideVocab { .. })
            ));
        }
    }
}
