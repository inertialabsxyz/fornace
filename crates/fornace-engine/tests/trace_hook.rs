//! A trace hook that records nothing keeps the result of `check_tokens`, and
//! a hook gets each stage of the forward pass.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! to run these tests. With the `metal` feature, they run on Metal.

use std::ops::ControlFlow;
use std::path::PathBuf;

use fornace_engine::token_check::TraceHook;
use fornace_engine::{
    AttentionKind, DeviceKind, Dtype, Engine, GenerateOptions, HiddenStage, LoadConfig,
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
    let Ok(model_dir) = std::env::var("FORNACE_MODEL_DIR") else {
        eprintln!("skipped: FORNACE_MODEL_DIR is not set");
        return None;
    };
    let config = LoadConfig {
        model_dir: PathBuf::from(model_dir),
        dtype: Dtype::F16,
        device: DEVICE,
        max_new_tokens: NEW_TOKENS,
        batch: 1,
        kv_cache: Default::default(),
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
