//! `check_tokens` draws each token that `generate` made, and finds a token
//! that it did not make.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! to run these tests. They run on the CPU in F32, where a prefill and a
//! decode step give the same choices.

use std::ops::ControlFlow;
use std::path::PathBuf;

use fornace_engine::{DeviceKind, Dtype, Engine, Error, GenerateOptions, LoadConfig};

const PROMPT: &str = "The capital of Spain is";
const CHAT: &str = "<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n";

fn engine(max_new_tokens: usize, ignore_eos: bool) -> Option<(Engine, LoadConfig)> {
    let Ok(model_dir) = std::env::var("FORNACE_MODEL_DIR") else {
        eprintln!("skipped: FORNACE_MODEL_DIR is not set");
        return None;
    };
    let config = LoadConfig {
        model_dir: PathBuf::from(model_dir),
        dtype: Dtype::F32,
        device: DeviceKind::Cpu,
        max_new_tokens,
        batch: 1,
        kv_cache: Default::default(),
        block_size: fornace_engine::DEFAULT_BLOCK_SIZE,
        kv_capacity: None,
        share_prefix: false,
        attention: Default::default(),
        sync_spans: false,
        ignore_eos,
        repeat_penalty: fornace_engine::DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let engine = Engine::load(&config).expect("load the engine");
    Some((engine, config))
}

fn generate(engine: &mut Engine, prompt: &str, options: &GenerateOptions) -> Vec<u32> {
    engine
        .generate_stream(prompt, options, &mut |_| ControlFlow::Continue(()))
        .expect("generate")
        .tokens
        .remove(0)
}

#[test]
fn the_sampler_draws_each_generated_token() {
    let Some((mut engine, config)) = engine(48, true) else {
        return;
    };
    // Penalty, temperature, seed.
    let cases = [
        (1.1, None, 42),
        (1.0, None, 42),
        (1.1, Some(0.8), 42),
        (1.1, Some(0.8), 7),
        (1.0, Some(1.0), 1),
    ];
    for (repeat_penalty, temperature, seed) in cases {
        let options = GenerateOptions {
            repeat_penalty,
            temperature,
            seed,
            ..GenerateOptions::from(&config)
        };
        let prompt = engine.tokenize(PROMPT).unwrap();
        let output = generate(&mut engine, PROMPT, &options);
        assert_eq!(output.len(), 48);
        let check = engine.check_tokens(&prompt, &output, &options).unwrap();
        let drawn: Vec<u32> = check.positions.iter().map(|p| p.drawn).collect();
        assert_eq!(drawn, output, "{options:?}");
        assert!(check.positions.iter().all(|p| p.margin == 0.0));
        if temperature.is_none() {
            assert!(check.positions.iter().all(|p| p.rank == 0));
        }

        // The longer generation gives the token after the output.
        let shorter = engine
            .check_tokens(&prompt, &output[..20], &options)
            .unwrap();
        assert_eq!(shorter.next, output[20]);
        assert_eq!(shorter.positions, check.positions[..20]);
    }
}

#[test]
fn a_changed_token_is_not_the_choice_of_the_sampler() {
    let Some((mut engine, config)) = engine(24, true) else {
        return;
    };
    for temperature in [None, Some(0.8)] {
        let options = GenerateOptions {
            temperature,
            ..GenerateOptions::from(&config)
        };
        let prompt = engine.tokenize(PROMPT).unwrap();
        let mut output = generate(&mut engine, PROMPT, &options);
        let correct = output[10];
        output[10] = if correct == 0 { 1 } else { 0 };
        let check = engine.check_tokens(&prompt, &output, &options).unwrap();
        assert_eq!(check.positions[10].drawn, correct);
        assert!(check.positions[10].margin > 0.0);
        assert!(check.positions[10].rank > 0);
        for (position, token) in check.positions.iter().zip(&output).take(10) {
            assert_eq!(position.drawn, *token);
        }
    }
}

#[test]
fn the_token_after_a_complete_output_is_eos_and_after_a_cut_output_is_not() {
    let Some((mut engine, config)) = engine(128, false) else {
        return;
    };
    let options = GenerateOptions::from(&config);
    let prompt = engine.tokenize(CHAT).unwrap();
    let output = generate(&mut engine, CHAT, &options);
    assert!(output.len() < 128, "the answer ends with EOS");
    let check = engine.check_tokens(&prompt, &output, &options).unwrap();
    assert!(check.next_is_eos);
    let cut = &output[..output.len() - 1];
    let check = engine.check_tokens(&prompt, cut, &options).unwrap();
    assert!(!check.next_is_eos);
}

#[test]
fn an_empty_output_and_a_token_outside_the_vocabulary_are_errors() {
    let Some((mut engine, config)) = engine(8, true) else {
        return;
    };
    let options = GenerateOptions::from(&config);
    assert!(matches!(
        engine.check_tokens(&[1], &[], &options),
        Err(Error::EmptyTokenCheck)
    ));
    assert!(matches!(
        engine.check_tokens(&[1], &[u32::MAX], &options),
        Err(Error::TokenOutsideVocab { id: u32::MAX, .. })
    ));
}
