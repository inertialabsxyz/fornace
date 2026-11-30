//! The receipt fields that come from the Fornace engine.

use std::path::Path;

use fornace_engine::{GenerateOptions, LoadConfig, quantize, weight_files};

use crate::Settings;

/// The Candle revision of this build, from `Cargo.lock`.
pub const CANDLE_REV: &str = env!("FORNACE_CANDLE_REV");

/// The window of the repeat penalty in the engine (`REPEAT_LAST_N` in
/// `fornace-engine`, which is not public). Change both together.
pub const REPEAT_LAST_N: u64 = 64;

/// The settings of a generation with `config` and `options`.
///
/// `chat_template` names the template that made the prompt, or `None` for
/// a raw prompt.
pub fn settings(
    config: &LoadConfig,
    options: &GenerateOptions,
    chat_template: Option<&str>,
) -> Settings {
    Settings {
        dtype: config.dtype.to_string(),
        device: config.device.to_string(),
        attention: config.attention.to_string(),
        kv_cache: config.kv_cache.to_string(),
        block_size: config.block_size as u64,
        kv_capacity: config.kv_capacity.map(|c| c as u64),
        share_prefix: config.share_prefix,
        batch: config.batch as u64,
        temperature: options.temperature,
        seed: options.seed,
        repeat_penalty: options.repeat_penalty,
        repeat_last_n: REPEAT_LAST_N,
        max_new_tokens: options.max_new_tokens as u64,
        ignore_eos: options.ignore_eos,
        chat_template: chat_template.map(String::from),
        candle: CANDLE_REV.to_string(),
    }
}

/// The names of the files that `Engine::load` reads for `config`, relative
/// to the model directory: the weights, `config.json`, and
/// `tokenizer.json`.
pub fn model_files(config: &LoadConfig) -> fornace_engine::Result<Vec<String>> {
    let dir = &config.model_dir;
    let weights = match quantize::gguf_path(dir, config.dtype) {
        Some(gguf) => vec![gguf],
        None => weight_files(dir)?,
    };
    let mut names: Vec<String> = weights.iter().map(|p| relative(dir, p)).collect();
    names.push("config.json".into());
    names.push("tokenizer.json".into());
    Ok(names)
}

fn relative(dir: &Path, path: &Path) -> String {
    path.strip_prefix(dir)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}
