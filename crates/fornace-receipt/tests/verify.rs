//! The verifier on receipts of real generations, and on receipts that the
//! key holder signed with a false claim.
//!
//! Set `FORNACE_MODEL_DIR` to the absolute path of a Qwen2.5-0.5B directory
//! to run these tests. They run on the CPU in F32.

use std::ops::ControlFlow;
use std::path::PathBuf;

use fornace_engine::{DeviceKind, Dtype, Engine, GenerateOptions, LoadConfig};
use fornace_receipt::check::{Inputs, Outcome, Status, verify_all};
use fornace_receipt::manifest::hash_file;
use fornace_receipt::*;

const PROMPT: &str = "<|im_start|>user\nName three colours.<|im_end|>\n<|im_start|>assistant\n";

struct Case {
    signer: SoftwareSigner,
    receipt: Receipt,
    output: Vec<u32>,
    model_dir: PathBuf,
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
    };
    Some(Case {
        signer: SoftwareSigner::generate(),
        receipt,
        output,
        model_dir,
    })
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
        }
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
        assert_eq!(outcome.checks.len(), 10);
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
