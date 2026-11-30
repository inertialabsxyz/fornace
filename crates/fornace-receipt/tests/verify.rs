//! The verifier on receipts of real generations, and on receipts that the
//! key holder signed with a false claim.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! to run these tests. They run on the CPU in F32.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use fornace_engine::{DeviceKind, Dtype, Engine, GenerateOptions, LoadConfig};
use fornace_receipt::check::{Inputs, Outcome, Status, verify_all};
use fornace_receipt::manifest::hash_file;
use fornace_receipt::spot::PairResult;
use fornace_receipt::trace::Trace;
use fornace_receipt::*;

const PROMPT: &str = "<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n";

struct Case {
    signer: SoftwareSigner,
    receipt: Receipt,
    output: Vec<u32>,
    model_dir: PathBuf,
    prompt: Vec<u32>,
    engine: Engine,
    options: GenerateOptions,
    trace: Trace,
    trace_file: PathBuf,
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.trace_file);
    }
}

fn binary() -> PathBuf {
    std::env::current_exe().unwrap()
}

/// A generation and its correct receipt.
fn case(temperature: Option<f64>, max_new_tokens: usize) -> Option<Case> {
    let Ok(model_dir) = std::env::var("FORNACE_MODEL_DIR") else {
        eprintln!("skipped: FORNACE_MODEL_DIR is not set");
        return None;
    };
    let model_dir = PathBuf::from(model_dir);
    let config = LoadConfig {
        model_dir: model_dir.clone(),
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
        ignore_eos: false,
        repeat_penalty: fornace_engine::DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let options = GenerateOptions {
        temperature,
        ..GenerateOptions::from(&config)
    };
    let mut engine = Engine::load(&config).unwrap();
    let prompt = engine.tokenize(PROMPT).unwrap();
    let output = engine
        .generate_stream(PROMPT, &options, &mut |_| ControlFlow::Continue(()))
        .unwrap()
        .tokens
        .remove(0);
    let names = engine::model_files(&config).unwrap();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let settings = engine::settings(&config, &options, None);
    let receipt = Receipt {
        issued_at: 1_795_000_000,
        nonce: [9; NONCE_LEN],
        model: Manifest::hash_files(&model_dir, &names).unwrap(),
        engine_hash: hash_file(&binary()).unwrap().1,
        request_hash: request_hash(&prompt, &settings),
        response_hash: response_hash(&output),
        settings,
        sockets: SocketCheck {
            counts: 120,
            max_open: 0,
        },
        trace: None,
    };
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let name = format!(
        "fornace-trace-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let trace = Trace::record(&mut engine, &prompt, &output, &options).unwrap();
    let mut case = Case {
        signer: SoftwareSigner::generate(),
        receipt,
        output,
        model_dir,
        prompt,
        engine,
        options,
        trace,
        trace_file: std::env::temp_dir().join(name),
    };
    case.commit();
    Some(case)
}

impl Case {
    fn inputs(&self) -> Inputs {
        Inputs {
            receipt: sign(&self.receipt, &self.signer).unwrap(),
            known_keys: Some(vec![self.signer.public_key()]),
            model_dir: Some(self.model_dir.clone()),
            engine: Some(binary()),
            prompt: Some(PROMPT.into()),
            output: Some(self.output.clone()),
            row: 0,
            token_check: true,
            rerun: true,
            trace: Some(self.trace_file.clone()),
            spot_checks: 200,
            spot_seed: Some([3; 32]),
        }
    }

    /// Writes the trace, and puts its root in the receipt.
    fn commit(&mut self) {
        let file = std::fs::File::create(&self.trace_file).unwrap();
        self.trace.write(std::io::BufWriter::new(file)).unwrap();
        self.receipt.trace = Some(self.trace.commitment(&self.trace.commit()));
    }

    /// Signs a receipt for `output` in place of the true output.
    fn claim(&mut self, output: Vec<u32>) {
        self.receipt.response_hash = response_hash(&output);
        self.output = output;
    }
}

fn statuses(outcome: &Outcome, names: &[&str]) -> Vec<Status> {
    names.iter().map(|n| outcome.status(n).unwrap()).collect()
}

#[test]
fn a_true_receipt_passes_every_check() {
    for temperature in [None, Some(0.8)] {
        let Some(case) = case(temperature, 24) else {
            return;
        };
        let outcome = verify_all(&case.inputs()).unwrap();
        for check in &outcome.checks {
            assert_eq!(check.status, Status::Pass, "{check:?}");
        }
        assert_eq!(outcome.checks.len(), 11);
        let tokens = outcome.tokens.unwrap();
        assert_eq!(tokens.choice, case.output.len());
        assert_eq!(tokens.near_ties + tokens.failures, 0);
    }
}

#[test]
fn a_receipt_for_a_changed_token_fails_the_token_check_and_the_rerun() {
    for temperature in [None, Some(0.8)] {
        let Some(mut case) = case(temperature, 24) else {
            return;
        };
        let mut output = case.output.clone();
        output[2] = if output[2] == 0 { 1 } else { 0 };
        case.claim(output);
        let outcome = verify_all(&case.inputs()).unwrap();
        assert_eq!(
            statuses(
                &outcome,
                &["signature", "response hash", "token check", "re-run"]
            ),
            [Status::Pass, Status::Pass, Status::Fail, Status::Fail],
        );
        assert_eq!(outcome.tokens.unwrap().first_failure, Some(2));
    }
}

#[test]
fn a_receipt_for_a_cut_output_fails_the_end_check() {
    let Some(mut case) = case(None, 128) else {
        return;
    };
    assert!(case.output.len() < 128, "the answer ends with EOS");
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("end of output"), Some(Status::Pass));

    let cut = case.output[..case.output.len() - 1].to_vec();
    case.claim(cut);
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(
        statuses(&outcome, &["token check", "end of output", "re-run"]),
        [Status::Pass, Status::Fail, Status::Fail],
    );
}

#[test]
fn each_input_that_differs_fails_its_check_and_stops_the_model_checks() {
    let Some(case) = case(None, 8) else {
        return;
    };
    let run = |change: &dyn Fn(&mut Inputs)| {
        let mut inputs = case.inputs();
        change(&mut inputs);
        verify_all(&inputs).unwrap()
    };
    let model_checks = ["token check", "end of output", "re-run"];

    let outcome = run(&|i| i.known_keys = Some(vec![SoftwareSigner::generate().public_key()]));
    assert_eq!(outcome.status("device key"), Some(Status::Fail));

    let outcome = run(&|i| i.engine = Some(case.model_dir.join("config.json")));
    assert_eq!(outcome.status("engine hash"), Some(Status::Fail));

    let outcome = run(&|i| i.prompt = Some("Another prompt".into()));
    assert_eq!(outcome.status("request hash"), Some(Status::Fail));
    assert_eq!(statuses(&outcome, &model_checks), [Status::NotChecked; 3]);

    let outcome = run(&|i| i.output = Some(vec![1, 2, 3]));
    assert_eq!(outcome.status("response hash"), Some(Status::Fail));
    assert_eq!(statuses(&outcome, &model_checks), [Status::NotChecked; 3]);

    let outcome = run(&|i| {
        i.model_dir = None;
        i.prompt = None;
    });
    assert_eq!(outcome.status("model manifest"), Some(Status::NotChecked));
    assert!(!outcome.failed());

    let outcome = run(&|i| *i.receipt.last_mut().unwrap() ^= 1);
    assert_eq!(outcome.status("signature"), Some(Status::Fail));
    assert_eq!(outcome.checks.len(), 1);
}

#[test]
fn a_manifest_must_name_the_files_that_the_engine_loads_with_their_hashes() {
    let Some(mut case) = case(None, 8) else {
        return;
    };
    let files = case.receipt.model.files().to_vec();

    // A true hash of only some of the files.
    case.receipt.model = Manifest::new(
        files
            .iter()
            .filter(|f| f.name.ends_with(".json"))
            .cloned()
            .collect(),
    );
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("model manifest"), Some(Status::Fail));
    assert_eq!(outcome.status("token check"), Some(Status::NotChecked));

    // Another hash of one file.
    let mut changed = files;
    changed[0].sha256[0] ^= 1;
    case.receipt.model = Manifest::new(changed);
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("model manifest"), Some(Status::Fail));
}

#[test]
fn settings_of_another_engine_build_are_not_repeated() {
    let Some(mut case) = case(None, 8) else {
        return;
    };
    case.receipt.settings.candle = "another revision".into();
    let outcome = verify_all(&case.inputs()).unwrap();
    for name in ["model manifest", "token check", "re-run"] {
        assert_eq!(outcome.status(name), Some(Status::NotChecked), "{name}");
    }
}

fn failed(outcome: &Outcome) -> Vec<&PairResult> {
    let bad = |s: &&PairResult| s.error > 1e-5 || s.token_failures > 0;
    outcome.spots.iter().filter(bad).collect()
}

#[test]
fn a_trace_with_one_changed_stage_fails_at_its_two_layers() {
    let Some(mut case) = case(None, 24) else {
        return;
    };
    let mut stages = case.trace.stages().to_vec();
    stages[5].iter_mut().for_each(|v| *v *= 1.01);
    case.trace = Trace::new(stages, case.trace.hidden()).unwrap();
    case.commit();
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("spot check"), Some(Status::Fail));
    // The other checks do not see the trace.
    assert_eq!(outcome.status("token check"), Some(Status::Pass));
    let failed = failed(&outcome);
    assert!(failed.iter().all(|s| [5, 6].contains(&s.pair.stage)));
    for stage in [5, 6] {
        assert!(failed.iter().any(|s| s.pair.stage == stage));
        let all = outcome.spots.iter().filter(|s| s.pair.stage == stage);
        assert_eq!(
            all.count(),
            failed.iter().filter(|s| s.pair.stage == stage).count()
        );
    }
}

#[test]
fn a_true_trace_of_a_wrong_token_fails_only_at_the_output() {
    let Some(mut case) = case(None, 24) else {
        return;
    };
    let mut output = case.output.clone();
    output[2] = if output[2] == 0 { 1 } else { 0 };
    case.trace = Trace::record(&mut case.engine, &case.prompt, &output, &case.options).unwrap();
    case.claim(output);
    case.commit();
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("spot check"), Some(Status::Fail));
    let failed = failed(&outcome);
    assert!(!failed.is_empty());
    let layers = case.trace.stages().len() - 2;
    assert!(
        failed
            .iter()
            .all(|s| s.pair.stage == layers + 1 && s.error == 0.0)
    );
}

#[test]
fn a_trace_of_other_tokens_fails_at_the_embedding() {
    let Some(mut case) = case(None, 24) else {
        return;
    };
    let mut other = case.output.clone();
    other[2] = if other[2] == 0 { 1 } else { 0 };
    case.trace = Trace::record(&mut case.engine, &case.prompt, &other, &case.options).unwrap();
    case.commit();
    let outcome = verify_all(&case.inputs()).unwrap();
    let failed = failed(&outcome);
    assert!(failed.iter().any(|s| s.pair.stage == 0 && s.error > 1e-5));
}

#[test]
fn a_trace_must_have_the_shape_and_the_root_of_the_receipt() {
    let Some(mut case) = case(None, 24) else {
        return;
    };
    let layers = case.trace.stages().len() - 2;
    // Fewer layers.
    let mut stages = case.trace.stages().to_vec();
    stages.remove(layers);
    let (trace, full) = (
        Trace::new(stages, case.trace.hidden()).unwrap(),
        case.trace.clone(),
    );
    case.trace = trace;
    case.commit();
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("spot check"), Some(Status::Fail));
    assert!(outcome.spots.is_empty());
    // Another file than the committed one.
    case.trace = full;
    case.commit();
    let mut bytes = std::fs::read(&case.trace_file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&case.trace_file, bytes).unwrap();
    let outcome = verify_all(&case.inputs()).unwrap();
    assert_eq!(outcome.status("spot check"), Some(Status::Fail));
    assert!(outcome.spots.iter().any(|s| s.error == f64::INFINITY));
    // Without the file, or without a trace, there is no check.
    let mut inputs = case.inputs();
    inputs.trace = None;
    let outcome = verify_all(&inputs).unwrap();
    assert_eq!(outcome.status("spot check"), Some(Status::NotChecked));
}
