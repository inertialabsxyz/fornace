//! The verifier: the checks of a receipt against a list of keys, a model
//! directory, an engine binary, a prompt, and an output.
//!
//! [`verify_all`] runs the checks whose inputs are present. A check without
//! its inputs is [`Status::NotChecked`], and it is not a pass.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use fornace_engine::token_check::TokenCheck;
use fornace_engine::{Dtype, Engine, GenerateOptions, LoadConfig};

use crate::engine::{CANDLE_REV, REPEAT_LAST_N, model_files};
use crate::manifest::hash_file;
use crate::spot::{PairResult, ROW_TOLERANCE, Spot, pairs};
use crate::trace::{Commitment, Trace};
use crate::{Manifest, PublicKey, Settings, SocketCheck, request_hash, response_hash, verify};

/// The result of one check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    /// The check ran, and it can accept a wrong output too easily to be a
    /// pass.
    Weak,
    NotChecked,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Pass => "pass",
            Status::Fail => "FAIL",
            Status::Weak => "weak",
            Status::NotChecked => "not checked",
        }
    }
}

/// One check of the verifier.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: &'static str,
    pub status: Status,
    pub detail: String,
    /// The time of the check, without the load of the model.
    pub ms: f64,
}

/// What the verifier has. Only the receipt is needed.
#[derive(Debug, Default)]
pub struct Inputs {
    pub receipt: Vec<u8>,
    /// The known device keys.
    pub known_keys: Option<Vec<PublicKey>>,
    pub model_dir: Option<PathBuf>,
    /// The engine binary that the receipt should name.
    pub engine: Option<PathBuf>,
    /// The prompt, with the chat template if the receipt names one.
    pub prompt: Option<String>,
    /// The claimed output tokens of one row.
    pub output: Option<Vec<u32>>,
    /// The row of the output in its batch. The re-run compares this row.
    pub row: usize,
    /// Load the model and run the token check.
    pub token_check: bool,
    /// Load the model and generate again.
    pub rerun: bool,
    /// The trace file of the signer, which the spot check opens.
    pub trace: Option<PathBuf>,
    /// The random pairs of the spot check.
    pub spot_checks: usize,
    /// The seed of the pairs. A fresh one by default.
    pub spot_seed: Option<[u8; 32]>,
}

/// The results of [`verify_all`].
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub checks: Vec<Check>,
    pub tokens: Option<TokenCounts>,
    /// The pairs of the spot check.
    pub spots: Vec<PairResult>,
    /// The time to load the model, if a check needs it.
    pub load_ms: Option<f64>,
    pub prompt_tokens: Option<usize>,
}

impl Outcome {
    pub fn failed(&self) -> bool {
        self.checks.iter().any(|c| c.status == Status::Fail)
    }

    pub fn status(&self, name: &str) -> Option<Status> {
        self.checks
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.status)
    }

    fn add(&mut self, name: &'static str, start: Instant, result: (Status, String)) -> bool {
        self.checks.push(Check {
            name,
            status: result.0,
            detail: result.1,
            ms: start.elapsed().as_secs_f64() * 1e3,
        });
        result.0 == Status::Pass
    }
}

fn pass(detail: impl Into<String>) -> (Status, String) {
    (Status::Pass, detail.into())
}

fn fail(detail: impl Into<String>) -> (Status, String) {
    (Status::Fail, detail.into())
}

fn not_checked(detail: impl Into<String>) -> (Status, String) {
    (Status::NotChecked, detail.into())
}

/// Runs the checks in order. An error is a failure of the verifier, not of
/// the receipt: for example, a file that it cannot read.
pub fn verify_all(inputs: &Inputs) -> anyhow::Result<Outcome> {
    let mut out = Outcome::default();

    let start = Instant::now();
    let verified = match verify(&inputs.receipt) {
        Ok(v) => {
            out.add("signature", start, pass("valid for device_key"));
            v
        }
        Err(e) => {
            out.add("signature", start, fail(e.to_string()));
            return Ok(out);
        }
    };
    let receipt = &verified.receipt;
    let settings = &receipt.settings;

    let start = Instant::now();
    let result = match &inputs.known_keys {
        None => not_checked("no list of known keys"),
        Some(keys) if keys.contains(&verified.device_key) => pass("device_key is in the list"),
        Some(_) => fail("device_key is not in the list"),
    };
    out.add("device key", start, result);

    let start = Instant::now();
    let result = match &inputs.engine {
        None => not_checked("no engine binary"),
        Some(path) if hash_file(path)?.1 == receipt.engine_hash => pass("the binary matches"),
        Some(_) => fail("engine_hash is not the hash of the binary"),
    };
    out.add("engine hash", start, result);

    // A statement by the engine about itself. The verifier cannot repeat it.
    let start = Instant::now();
    let SocketCheck { counts, max_open } = receipt.sockets;
    let result = if max_open == 0 {
        pass(format!("the engine states 0 open in {counts} counts"))
    } else {
        fail(format!(
            "the engine states up to {max_open} open in {counts} counts"
        ))
    };
    out.add("sockets", start, result);

    // The settings decide which files the engine loads, so the manifest
    // check needs them.
    let config = inputs
        .model_dir
        .as_ref()
        .map(|dir| engine_config(settings, dir));
    let start = Instant::now();
    let result = match (&inputs.model_dir, &config) {
        (None, _) | (_, None) => not_checked("no model directory"),
        (_, Some(Err(reason))) => not_checked(reason.clone()),
        (Some(dir), Some(Ok((config, _)))) => check_manifest(&receipt.model, dir, config)?,
    };
    let model_ok = out.add("model manifest", start, result);

    let start = Instant::now();
    let result = match &inputs.output {
        None => not_checked("no output"),
        Some(tokens) if response_hash(tokens) == receipt.response_hash => {
            pass(format!("{} tokens", tokens.len()))
        }
        Some(_) => fail("response_hash is not the hash of the output tokens"),
    };
    let output_ok = out.add("response hash", start, result);

    // The prompt tokens need the tokenizer, so they need the model.
    let mut engine = None;
    let mut start = Instant::now();
    let result = match (&inputs.prompt, &config) {
        (None, _) => not_checked("no prompt"),
        (Some(_), Some(Ok((config, _)))) if model_ok => {
            let loaded = match Engine::load(config) {
                Ok(e) => e,
                Err(e) => {
                    out.add(
                        "request hash",
                        start,
                        not_checked(format!("cannot load the model: {e}")),
                    );
                    out.add("token check", start, not_checked("no model"));
                    out.add("end of output", start, not_checked("no model"));
                    out.add("spot check", start, not_checked("no model"));
                    out.add("re-run", start, not_checked("cannot re-run: no model"));
                    return Ok(out);
                }
            };
            out.load_ms = Some(start.elapsed().as_secs_f64() * 1e3);
            start = Instant::now();
            let prompt = loaded.tokenize(inputs.prompt.as_deref().unwrap_or_default())?;
            let ok = request_hash(&prompt, settings) == receipt.request_hash;
            let detail = format!("{} prompt tokens", prompt.len());
            out.prompt_tokens = Some(prompt.len());
            engine = Some((loaded, prompt));
            if ok {
                pass(detail)
            } else {
                fail("request_hash is not the hash of the prompt tokens and the settings")
            }
        }
        _ => not_checked("the model manifest did not pass"),
    };
    let request_ok = out.add("request hash", start, result);

    let ready = match (&mut engine, &inputs.output, &config) {
        (Some((engine, prompt)), Some(output), Some(Ok((config, options))))
            if request_ok && output_ok =>
        {
            Some((engine, prompt, output, config, options))
        }
        _ => None,
    };
    let Some((engine, prompt, output, config, options)) = ready else {
        let reason = "the manifest, request hash, or response hash did not pass";
        let now = Instant::now();
        out.add("token check", now, not_checked(reason));
        out.add("end of output", now, not_checked(reason));
        out.add("spot check", now, not_checked(reason));
        out.add(
            "re-run",
            now,
            not_checked(format!("cannot re-run: {reason}")),
        );
        return Ok(out);
    };

    let start = Instant::now();
    if inputs.token_check {
        let tolerance = Tolerance::new(engine.effective_dtype(), options.temperature.is_some());
        match run_token_check(engine, prompt, output, settings, options, tolerance)? {
            Err(reason) => {
                out.add("token check", start, fail(reason));
                out.add(
                    "end of output",
                    start,
                    not_checked("the token check failed"),
                );
            }
            Ok((counts, end)) => {
                out.add("token check", start, counts.status(tolerance));
                out.add("end of output", Instant::now(), end);
                out.tokens = Some(counts);
            }
        }
    } else {
        out.add("token check", start, not_checked("not requested"));
        out.add("end of output", start, not_checked("not requested"));
    }

    let start = Instant::now();
    let tolerance = Tolerance::new(engine.effective_dtype(), options.temperature.is_some());
    let (result, spots) = match (&receipt.trace, &inputs.trace) {
        (None, _) => (not_checked("the receipt has no trace"), Vec::new()),
        (_, None) => (not_checked("no trace file"), Vec::new()),
        (Some(commitment), Some(path)) => spot_check(
            engine, config, inputs, path, commitment, prompt, output, settings, tolerance,
        )?,
    };
    out.add("spot check", start, result);
    out.spots = spots;

    let start = Instant::now();
    let result = if !inputs.rerun {
        not_checked("not requested")
    } else {
        match rerun(engine, config, options, inputs, prompt, settings)? {
            Err(reason) => not_checked(format!("cannot re-run: {reason}")),
            Ok(tokens) if &tokens == output => pass("same"),
            Ok(tokens) => {
                let first = tokens
                    .iter()
                    .zip(output)
                    .position(|(a, b)| a != b)
                    .unwrap_or(tokens.len().min(output.len()));
                fail(format!("different from token {first}"))
            }
        }
    };
    out.add("re-run", start, result);
    Ok(out)
}

/// The layers and the hidden size in `config.json`. The manifest has the
/// hash of this file.
fn model_shape(dir: &Path) -> anyhow::Result<(u64, u64)> {
    let path = dir.join("config.json");
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let field = |name: &str| {
        json[name]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("{} has no {name}", path.display()))
    };
    Ok((field("num_hidden_layers")?, field("hidden_size")?))
}

/// The tokens of one block that can fail in a true BF16 output.
const WEAK_BLOCK_FAILURES: usize = 1;

/// Checks random pairs of a committed trace. The signer's trace file acts as
/// the signer: only its openings count.
#[allow(clippy::too_many_arguments)] // The parts of one receipt and its inputs.
fn spot_check(
    engine: &mut Engine,
    config: &LoadConfig,
    inputs: &Inputs,
    path: &Path,
    commitment: &Commitment,
    prompt: &[u32],
    output: &[u32],
    settings: &Settings,
    tolerance: Tolerance,
) -> anyhow::Result<((Status, String), Vec<PairResult>)> {
    let no_spots = |result| Ok((result, Vec::new()));
    if inputs.spot_checks == 0 {
        return no_spots(not_checked("no pairs requested"));
    }
    if settings.batch != 1 {
        return no_spots(not_checked("a trace is for batch 1"));
    }
    let positions = (prompt.len() + output.len()) as u64;
    if positions > MAX_POSITIONS || output.is_empty() || prompt.is_empty() {
        return no_spots(fail("an empty or too long sequence"));
    }
    // A trace with fewer layers could pass each pair.
    let (layers, hidden) = model_shape(&config.model_dir)?;
    let shape = (commitment.stages, commitment.positions, commitment.hidden);
    if shape != (layers + 2, positions, hidden) {
        return no_spots(fail(
            "the trace has not the shape of the model and the tokens",
        ));
    }
    let file = std::fs::File::open(path)?;
    let trace = match Trace::read(std::io::BufReader::new(file), commitment) {
        Ok(trace) => trace,
        Err(e) => return no_spots(fail(format!("trace file: {e}"))),
    };
    let tree = trace.commit();
    let seed = match inputs.spot_seed {
        Some(seed) => seed,
        None => {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed)?;
            seed
        }
    };
    let spot = Spot {
        trace: &trace,
        tree: &tree,
        commitment,
        prompt,
        output,
        settings,
        tolerance,
    };
    let mut spots = Vec::new();
    for pair in pairs(&seed, inputs.spot_checks, commitment) {
        spots.push(spot.check(engine, pair)?);
    }
    let n = spots.len();
    let tokens: usize = spots.iter().map(|s| s.tokens).sum();
    let token_failures: usize = spots.iter().map(|s| s.token_failures).sum();
    let error = spots.iter().map(|s| s.error).fold(0.0, f64::max);
    let budget = if tolerance.weak {
        WEAK_BLOCK_FAILURES
    } else {
        0
    };
    let bad = |s: &&PairResult| s.error > ROW_TOLERANCE || s.token_failures > budget;
    let result = if let Some(s) = spots.iter().find(bad) {
        fail(format!(
            "stage {} position {}: row error {:.2e}, {} token failures ({} of {n} pairs fail)",
            s.pair.stage,
            s.pair.position,
            s.error,
            s.token_failures,
            spots.iter().filter(bad).count()
        ))
    } else {
        let detail = format!(
            "{n} pairs, largest row error {error:.1e}, {tokens} tokens checked, {token_failures} failures"
        );
        // Seeded sampling has no token check here.
        if token_failures > 0 {
            (Status::Weak, detail)
        } else {
            pass(detail)
        }
    };
    Ok((result, spots))
}

/// Compares the manifest with the files that the engine loads for `config`.
/// It reads only those files, so a name in the receipt is never a path.
fn check_manifest(
    manifest: &Manifest,
    dir: &Path,
    config: &LoadConfig,
) -> anyhow::Result<(Status, String)> {
    let mut expected = match model_files(config) {
        Ok(names) => names,
        Err(e) => return Ok(not_checked(format!("cannot list the model files: {e}"))),
    };
    expected.sort();
    let names: Vec<&str> = manifest.files().iter().map(|f| f.name.as_str()).collect();
    if names != expected {
        return Ok(fail(format!(
            "the manifest has {names:?}, and the engine loads {expected:?}"
        )));
    }
    let actual = Manifest::hash_files(dir, &names)?;
    let differs = actual
        .files()
        .iter()
        .zip(manifest.files())
        .find(|(a, b)| a != b);
    Ok(match differs {
        None => pass(format!("{} files", names.len())),
        Some((file, _)) => fail(format!("{} differs", file.name)),
    })
}

/// The largest position of a Qwen2.5 model, and so of a setting that gives
/// a number of tokens.
const MAX_POSITIONS: u64 = 32_768;
const MAX_BATCH: u64 = 64;

/// The engine settings of a receipt. An error gives the reason that the
/// verifier cannot repeat them. A receipt can hold any number, so this
/// limits the memory that the verifier takes.
pub fn engine_config(
    settings: &Settings,
    model_dir: &Path,
) -> Result<(LoadConfig, GenerateOptions), String> {
    let bounded = |name: &str, value: u64, max: u64| {
        if (1..=max).contains(&value) {
            Ok(value as usize)
        } else {
            Err(format!("{name} {value} is not 1 to {max}"))
        }
    };
    if settings.candle != CANDLE_REV {
        return Err(format!(
            "the receipt has Candle {}, and this build has {CANDLE_REV}",
            settings.candle
        ));
    }
    if settings.repeat_last_n != REPEAT_LAST_N {
        return Err(format!(
            "repeat_last_n is {}, and this engine uses {REPEAT_LAST_N}",
            settings.repeat_last_n
        ));
    }
    if !(settings.repeat_penalty.is_finite() && settings.repeat_penalty > 0.0) {
        return Err(format!("repeat_penalty {}", settings.repeat_penalty));
    }
    if let Some(t) = settings.temperature {
        if !(t.is_finite() && t > 0.0) {
            return Err(format!("temperature {t}"));
        }
        if settings.batch != 1 {
            return Err("a batch has no seeded sampling".into());
        }
    }
    let kv_capacity = settings
        .kv_capacity
        .map(|c| bounded("kv_capacity", c, MAX_POSITIONS))
        .transpose()?;
    let config = LoadConfig {
        model_dir: model_dir.to_path_buf(),
        dtype: settings.dtype.parse()?,
        device: settings.device.parse()?,
        max_new_tokens: bounded("max_new_tokens", settings.max_new_tokens, MAX_POSITIONS)?,
        batch: bounded("batch", settings.batch, MAX_BATCH)?,
        kv_cache: settings.kv_cache.parse()?,
        block_size: bounded("block_size", settings.block_size, MAX_POSITIONS)?,
        kv_capacity,
        share_prefix: settings.share_prefix,
        attention: settings.attention.parse()?,
        sync_spans: false,
        ignore_eos: settings.ignore_eos,
        repeat_penalty: settings.repeat_penalty,
        draft: None,
    };
    let options = GenerateOptions {
        temperature: settings.temperature,
        seed: settings.seed,
        ..GenerateOptions::from(&config)
    };
    Ok((config, options))
}

/// The largest margin of a near tie, and what it is worth.
///
/// A prefill and a decode step give different logits on Metal. The margins
/// come from a pilot of four prompts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    pub margin: f64,
    /// BF16 on Metal: the result is never a pass. A true output can have a
    /// failure, and a Q8 output of the same model can have none. So up to
    /// 1 failure in [`WEAK_BUDGET`] positions is weak, and more is a failure.
    pub weak: bool,
}

/// The positions for each failure that a weak check accepts (2 %).
pub const WEAK_BUDGET: usize = 50;

impl Tolerance {
    /// `weights` is [`Engine::effective_dtype`].
    pub fn new(weights: Dtype, seeded: bool) -> Self {
        let margin = match (weights, seeded) {
            // Logits.
            (Dtype::Bf16 | Dtype::F16, false) => 0.25,
            (Dtype::Q8 | Dtype::Q4, false) => 0.05,
            (Dtype::F32, false) => 0.01,
            // Probability.
            (Dtype::Bf16 | Dtype::F16, true) => 0.0625,
            (Dtype::Q8, true) => 0.002,
            (Dtype::Q4 | Dtype::F32, true) => 0.001,
        };
        Tolerance {
            margin,
            weak: matches!(weights, Dtype::Bf16 | Dtype::F16),
        }
    }
}

/// The positions of the token check, by kind.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenCounts {
    /// The sampler draws the claimed token.
    pub choice: usize,
    /// The sampler draws another token, and the margin is in the tolerance.
    pub near_ties: usize,
    /// The sampler draws another token, and the margin is larger.
    pub failures: usize,
    /// The position of the first failure.
    pub first_failure: Option<usize>,
    /// The largest margin of a near tie.
    pub near_tie_margin: f64,
    /// The largest rank of the claimed token in a near tie. 0 is the top
    /// token.
    pub near_tie_rank: usize,
    /// Each near tie and failure: the position, the rank of the claimed
    /// token, and the margin.
    pub misses: Vec<(usize, usize, f64)>,
}

impl TokenCounts {
    fn new(check: &TokenCheck, output: &[u32], tolerance: f64) -> Self {
        let mut counts = TokenCounts::default();
        for (i, (p, &claimed)) in check.positions.iter().zip(output).enumerate() {
            if p.drawn == claimed {
                counts.choice += 1;
                continue;
            }
            counts.misses.push((i, p.rank, p.margin));
            if p.margin <= tolerance {
                counts.near_ties += 1;
                counts.near_tie_margin = counts.near_tie_margin.max(p.margin);
                counts.near_tie_rank = counts.near_tie_rank.max(p.rank);
            } else {
                counts.failures += 1;
                counts.first_failure.get_or_insert(i);
            }
        }
        counts
    }

    fn status(&self, tolerance: Tolerance) -> (Status, String) {
        let detail = format!(
            "{} the sampler's choice, {} near ties, {} failures (tolerance {})",
            self.choice, self.near_ties, self.failures, tolerance.margin
        );
        let positions = self.choice + self.near_ties + self.failures;
        if tolerance.weak {
            let weak = self.failures * WEAK_BUDGET <= positions;
            let status = if weak { Status::Weak } else { Status::Fail };
            (status, format!("{detail}; BF16 is not separated from Q8"))
        } else if self.failures == 0 {
            pass(detail)
        } else {
            fail(detail)
        }
    }
}

type TokenResult = Result<(TokenCounts, (Status, String)), String>;

/// The token check and the end check. The inner error is a failure of the
/// receipt.
fn run_token_check(
    engine: &mut Engine,
    prompt: &[u32],
    output: &[u32],
    settings: &Settings,
    options: &GenerateOptions,
    tolerance: Tolerance,
) -> anyhow::Result<TokenResult> {
    if (prompt.len() + output.len()) as u64 > MAX_POSITIONS {
        return Ok(Err(format!("more than {MAX_POSITIONS} positions")));
    }
    let check = match engine.check_tokens(prompt, output, options) {
        Ok(check) => check,
        Err(
            e @ (fornace_engine::Error::TokenOutsideVocab { .. }
            | fornace_engine::Error::EmptyTokenCheck),
        ) => return Ok(Err(e.to_string())),
        Err(e) => return Err(e.into()),
    };
    let counts = TokenCounts::new(&check, output, tolerance.margin);

    let mut eos = Vec::new();
    for text in ["<|im_end|>", "<|endoftext|>"] {
        if let [id] = engine.tokenize(text)?[..] {
            eos.push(id);
        }
    }
    let mut end = end_by_length(output, settings, &eos);
    if end.is_none() {
        // The output is short, so the sampler must draw EOS after it.
        let mut best: Option<f64> = None;
        if !check.next_is_eos {
            for &id in &eos {
                let longer = [output, &[id]].concat();
                let margin =
                    engine.check_tokens(prompt, &longer, options)?.positions[output.len()].margin;
                best = Some(best.map_or(margin, |b| b.min(margin)));
            }
        }
        end = Some(match best {
            None if check.next_is_eos => pass("the sampler draws EOS after the output"),
            Some(m) if m <= tolerance.margin => (
                if tolerance.weak {
                    Status::Weak
                } else {
                    Status::Pass
                },
                format!("EOS is a near tie after the output (margin {m:.4})"),
            ),
            _ if settings.batch > 1 => {
                not_checked("end not checked: another row can stop the batch")
            }
            _ => fail("the output is short, and the sampler does not draw EOS after it"),
        });
    }
    Ok(Ok((counts, end.unwrap_or_else(|| fail("no end")))))
}

/// The end check that needs no model. `None` is a short output, which must
/// end with EOS.
fn end_by_length(output: &[u32], settings: &Settings, eos: &[u32]) -> Option<(Status, String)> {
    let max = settings.max_new_tokens as usize;
    // The engine does not compare its first token with EOS.
    let inside = !settings.ignore_eos && output.iter().skip(1).any(|t| eos.contains(t));
    if output.len() > max {
        Some(fail(format!(
            "{} tokens, and max_new_tokens is {max}",
            output.len()
        )))
    } else if inside {
        Some(fail("the output goes on after EOS"))
    } else if output.len() == max {
        Some(pass("max_new_tokens"))
    } else if settings.ignore_eos {
        Some(not_checked(
            "end not checked: a short output with ignore_eos stopped for a reason that is not in the receipt",
        ))
    } else {
        None
    }
}

/// Generates again, as `fornace-receipt generate` does. The inner error is
/// the reason that the verifier cannot repeat the settings.
fn rerun(
    engine: &mut Engine,
    config: &LoadConfig,
    options: &GenerateOptions,
    inputs: &Inputs,
    prompt: &[u32],
    settings: &Settings,
) -> anyhow::Result<Result<Vec<u32>, String>> {
    if prompt.len() as u64 + settings.max_new_tokens > MAX_POSITIONS {
        return Ok(Err(format!("more than {MAX_POSITIONS} positions")));
    }
    if inputs.row >= config.batch {
        return Ok(Err(format!("row {} of {}", inputs.row, config.batch)));
    }
    let report = if options.temperature.is_some() {
        let text = inputs.prompt.as_deref().unwrap_or_default();
        engine.generate_stream(text, options, &mut |_| ControlFlow::Continue(()))
    } else {
        engine.generate_tokens(&vec![prompt.to_vec(); config.batch])
    };
    Ok(match report {
        Ok(mut report) => Ok(report.tokens.swap_remove(inputs.row)),
        Err(e) => Err(e.to_string()),
    })
}

#[cfg(test)]
mod tests {
    use fornace_engine::token_check::PositionCheck;

    use super::*;
    use crate::receipt::tests::settings as receipt_settings;

    fn settings() -> Settings {
        Settings {
            candle: CANDLE_REV.into(),
            ..receipt_settings()
        }
    }

    fn position(drawn: u32, rank: usize, margin: f64) -> PositionCheck {
        PositionCheck {
            drawn,
            rank,
            margin,
        }
    }

    #[test]
    fn counts_split_the_choice_the_near_ties_and_the_failures() {
        let check = TokenCheck {
            positions: vec![
                position(1, 0, 0.0),
                position(9, 1, 0.05),
                position(9, 7, 0.3),
                // Equal logits: not drawn, and the margin is 0.
                position(9, 0, 0.0),
            ],
            next: 0,
            next_is_eos: false,
        };
        let counts = TokenCounts::new(&check, &[1, 2, 3, 4], 0.05);
        assert_eq!(
            counts,
            TokenCounts {
                choice: 1,
                near_ties: 2,
                failures: 1,
                first_failure: Some(2),
                near_tie_margin: 0.05,
                near_tie_rank: 1,
                misses: vec![(1, 1, 0.05), (2, 7, 0.3), (3, 0, 0.0)],
            }
        );
        let strong = Tolerance::new(Dtype::Q8, false);
        assert_eq!(counts.status(strong).0, Status::Fail);
    }

    #[test]
    fn bf16_is_weak_up_to_the_budget_and_the_others_accept_no_failure() {
        let counts = |failures| TokenCounts {
            choice: 256 - failures,
            failures,
            ..TokenCounts::default()
        };
        for seeded in [false, true] {
            let bf16 = Tolerance::new(Dtype::Bf16, seeded);
            assert_eq!(counts(0).status(bf16).0, Status::Weak);
            assert_eq!(counts(5).status(bf16).0, Status::Weak);
            assert_eq!(counts(6).status(bf16).0, Status::Fail);
            for weights in [Dtype::Q8, Dtype::Q4, Dtype::F32] {
                let strong = Tolerance::new(weights, seeded);
                assert_eq!(counts(0).status(strong).0, Status::Pass);
                assert_eq!(counts(1).status(strong).0, Status::Fail);
            }
        }
    }

    #[test]
    fn the_settings_round_trip_through_the_engine_config() {
        let settings = Settings {
            temperature: Some(0.8),
            chat_template: None,
            ..settings()
        };
        let (config, options) = engine_config(&settings, Path::new("m")).unwrap();
        assert_eq!(crate::engine::settings(&config, &options, None), settings);
    }

    #[test]
    fn settings_that_cannot_be_repeated_give_a_reason() {
        let bad = [
            Settings {
                candle: "other".into(),
                ..settings()
            },
            Settings {
                repeat_last_n: 32,
                ..settings()
            },
            Settings {
                dtype: "q2".into(),
                ..settings()
            },
            Settings {
                max_new_tokens: u64::MAX,
                ..settings()
            },
            Settings {
                block_size: 0,
                ..settings()
            },
            Settings {
                kv_capacity: Some(1 << 40),
                ..settings()
            },
            Settings {
                temperature: Some(f64::NAN),
                ..settings()
            },
            Settings {
                temperature: Some(0.8),
                batch: 2,
                ..settings()
            },
        ];
        for settings in bad {
            assert!(
                engine_config(&settings, Path::new("m")).is_err(),
                "{settings:?}"
            );
        }
    }

    #[test]
    fn an_open_socket_fails_only_the_socket_check() {
        let signer = crate::SoftwareSigner::generate();
        for (max_open, status) in [(0, Status::Pass), (1, Status::Fail)] {
            let mut receipt = crate::receipt::tests::receipt();
            receipt.sockets.max_open = max_open;
            let inputs = Inputs {
                receipt: crate::sign(&receipt, &signer).unwrap(),
                ..Inputs::default()
            };
            let outcome = verify_all(&inputs).unwrap();
            assert_eq!(outcome.status("signature"), Some(Status::Pass));
            assert_eq!(outcome.status("sockets"), Some(status));
            assert_eq!(outcome.failed(), max_open == 1);
        }
    }

    #[test]
    fn the_end_needs_the_length_or_eos() {
        let settings = Settings {
            max_new_tokens: 3,
            ..settings()
        };
        let status = |output: &[u32], settings: &Settings| {
            end_by_length(output, settings, &[7]).map(|(status, _)| status)
        };
        assert_eq!(status(&[1, 2, 3], &settings), Some(Status::Pass));
        assert_eq!(status(&[1, 2, 3, 4], &settings), Some(Status::Fail));
        assert_eq!(status(&[1, 7, 3], &settings), Some(Status::Fail));
        assert_eq!(status(&[7, 2, 3], &settings), Some(Status::Pass));
        assert_eq!(status(&[1, 2], &settings), None);
        let ignore = Settings {
            ignore_eos: true,
            ..settings
        };
        assert_eq!(status(&[1, 7, 3], &ignore), Some(Status::Pass));
        assert_eq!(status(&[1, 2], &ignore), Some(Status::NotChecked));
    }
}
