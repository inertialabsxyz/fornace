//! `fornace-receipt`: generate with a signed receipt, and manage the key.

use std::io::Write;
use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use clap::{Args, Parser, Subcommand};
use fornace_engine::{
    AttentionKind, DEFAULT_BLOCK_SIZE, DEFAULT_REPEAT_PENALTY, DEFAULT_SEED, DeviceKind, Dtype,
    Engine, GenerateOptions, GenerationReport, KvCacheKind, LoadConfig,
};
use fornace_receipt::check::{Inputs, verify_all};
use fornace_receipt::manifest::{FileStamps, hash_file};
use fornace_receipt::sockets::Monitor;
use fornace_receipt::trace::Trace;
use fornace_receipt::{
    Manifest, NONCE_LEN, PublicKey, Receipt, Signer, SoftwareSigner, engine, request_hash,
    response_hash, sign,
};

#[cfg(target_os = "macos")]
const DEFAULT_DEVICE: &str = "metal";
#[cfg(not(target_os = "macos"))]
const DEFAULT_DEVICE: &str = "cpu";

#[derive(Parser)]
#[command(about = "Signed receipts for Fornace generations")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the public key of the Secure Enclave key (uncompressed SEC1,
    /// hex). Make the key first if the key file does not exist.
    Key {
        /// The key file. The default is
        /// `~/Library/Application Support/fornace/receipt-key.se`.
        #[arg(long)]
        key: Option<PathBuf>,
    },
    /// Generate, and write a signed receipt for each row next to --out.
    Generate(Box<GenerateArgs>),
    /// Check a receipt. The exit code is 1 if a check fails. A check that
    /// is not done is not a pass.
    Verify(Box<VerifyArgs>),
}

#[derive(Args)]
struct VerifyArgs {
    #[arg(value_name = "FILE")]
    receipt: PathBuf,
    /// A file with one known public key on each line (uncompressed SEC1,
    /// hex). `#` starts a comment.
    #[arg(long, value_name = "FILE")]
    known_keys: Option<PathBuf>,
    /// The model directory to compare with the manifest.
    #[arg(long, value_name = "DIR")]
    model: Option<PathBuf>,
    /// The engine binary to compare with `engine_hash`.
    #[arg(long, value_name = "FILE")]
    engine: Option<PathBuf>,
    /// The prompt.
    #[arg(long, value_name = "TEXT", conflicts_with = "prompt_file")]
    prompt: Option<String>,
    /// A file that holds the prompt.
    #[arg(long, value_name = "FILE")]
    prompt_file: Option<PathBuf>,
    /// The generation report (JSON) of `generate --out`.
    #[arg(long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// The row of the receipt in the report.
    #[arg(long, value_name = "N", default_value_t = 0)]
    row: usize,
    /// Check each output token with one prefill of the model. Needs --model,
    /// a prompt, and --output.
    #[arg(long, requires_all = ["model", "output"])]
    token_check: bool,
    /// Generate again and compare the tokens. Needs --model, a prompt, and
    /// --output.
    #[arg(long, requires_all = ["model", "output"])]
    rerun: bool,
    /// The trace file of `generate --trace`.
    #[arg(long, value_name = "FILE", requires_all = ["model", "output"])]
    trace: Option<PathBuf>,
    /// Check this number of random pairs of the trace.
    #[arg(long, value_name = "N", default_value_t = 0, requires = "trace")]
    spot_checks: usize,
    /// Append one JSON line of the results to this file.
    #[arg(long, value_name = "FILE")]
    json: Option<PathBuf>,
}

#[derive(Args)]
struct GenerateArgs {
    /// The directory that contains the model files.
    #[arg(long, value_name = "DIR")]
    model: PathBuf,
    /// The prompt to continue.
    #[arg(long, value_name = "TEXT", conflicts_with = "prompt_file")]
    prompt: Option<String>,
    /// A file that holds the prompt.
    #[arg(long, value_name = "FILE")]
    prompt_file: Option<PathBuf>,
    #[arg(long, value_name = "N", default_value_t = 128)]
    max_new_tokens: usize,
    /// f16 (dense, BF16 on Metal and F32 on the CPU), f32, q8, or q4.
    #[arg(long, default_value = "f16")]
    dtype: Dtype,
    #[arg(long, default_value = DEFAULT_DEVICE)]
    device: DeviceKind,
    /// The rows. Each row continues the same prompt and gets its own receipt.
    #[arg(long, value_name = "N", default_value = "1")]
    batch: NonZeroUsize,
    #[arg(long, default_value = "prealloc")]
    kv_cache: KvCacheKind,
    #[arg(long, value_name = "N", default_value_t = NonZeroUsize::new(DEFAULT_BLOCK_SIZE).unwrap())]
    block_size: NonZeroUsize,
    #[arg(long, value_name = "N")]
    kv_capacity: Option<NonZeroUsize>,
    #[arg(long)]
    share_prefix: bool,
    #[arg(long, default_value = "naive")]
    attention: AttentionKind,
    #[arg(long)]
    ignore_eos: bool,
    /// Sample at this temperature. Without it, sampling is greedy. Needs
    /// --batch 1.
    #[arg(long, value_name = "T")]
    temperature: Option<f64>,
    #[arg(long, value_name = "N", default_value_t = DEFAULT_SEED, requires = "temperature")]
    seed: u64,
    /// The generation report (JSON). The receipt goes to `<FILE>.receipt`,
    /// or `<FILE>.<row>.receipt` for a batch.
    #[arg(long, value_name = "FILE")]
    out: PathBuf,
    /// The Secure Enclave key file. The default is
    /// `~/Library/Application Support/fornace/receipt-key.se`.
    #[arg(long, value_name = "FILE", conflicts_with = "software_key")]
    key: Option<PathBuf>,
    /// Sign with a software key: a file with the 32-byte secret. Made if it
    /// does not exist. For tests and for systems without a Secure Enclave.
    #[arg(long, value_name = "FILE")]
    software_key: Option<PathBuf>,
    /// Generations before the recorded one, without a receipt. The first
    /// generation on Metal compiles the kernels. `warmup_same` in --costs
    /// counts the ones with the same tokens.
    #[arg(long, value_name = "N", default_value_t = 0)]
    warmup: usize,
    /// Write the trace of the generation to this file, and put its root in
    /// the receipt. Needs --batch 1. The trace shows the prompt.
    #[arg(long, value_name = "FILE")]
    trace: Option<PathBuf>,
    /// Append one CSV row of the costs of the receipt to this file.
    #[arg(long, value_name = "FILE")]
    costs: Option<PathBuf>,
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Key { key } => key_command(key.unwrap_or_else(fornace_receipt::default_key_path)),
        Command::Generate(args) => generate(*args),
        Command::Verify(args) => match verify_command(*args) {
            Ok(true) => return ExitCode::FAILURE,
            other => other.map(drop),
        },
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "macos")]
fn enclave_signer(path: &Path) -> anyhow::Result<Box<dyn Signer>> {
    Ok(Box::new(
        fornace_receipt::EnclaveSigner::open_or_create_file(path)?,
    ))
}

#[cfg(not(target_os = "macos"))]
fn enclave_signer(_path: &Path) -> anyhow::Result<Box<dyn Signer>> {
    bail!("the Secure Enclave signer is only on macOS: use --software-key")
}

fn key_command(path: PathBuf) -> anyhow::Result<()> {
    let existed = path.exists();
    let signer = enclave_signer(&path)?;
    let verb = if existed { "opened" } else { "made" };
    eprintln!("{verb} key file {}", path.display());
    println!("{}", hex(&signer.public_key()));
    Ok(())
}

fn software_signer(path: &Path) -> anyhow::Result<Box<dyn Signer>> {
    if path.exists() {
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let secret: [u8; 32] = bytes
            .as_slice()
            .try_into()
            .with_context(|| format!("{} is not a 32-byte secret", path.display()))?;
        let signer = SoftwareSigner::from_secret(&secret)
            .with_context(|| format!("{} is not a P-256 secret", path.display()))?;
        return Ok(Box::new(signer));
    }
    use std::os::unix::fs::OpenOptionsExt;
    let signer = SoftwareSigner::generate();
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
        .and_then(|mut f| f.write_all(&signer.secret()))
        .with_context(|| format!("write {}", path.display()))?;
    Ok(Box::new(signer))
}

fn known_keys(path: &Path) -> anyhow::Result<Vec<PublicKey>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    text.lines()
        .map(|line| line.split('#').next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .map(|line| parse_key(line).with_context(|| format!("`{line}` is not a public key")))
        .collect()
}

fn parse_key(hex: &str) -> Option<PublicKey> {
    if hex.len() != 130 || !hex.is_ascii() {
        return None;
    }
    let mut key = [0u8; 65];
    for (i, byte) in key.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(key)
}

/// Returns true if a check failed.
fn verify_command(args: VerifyArgs) -> anyhow::Result<bool> {
    let read =
        |path: &Path| std::fs::read(path).with_context(|| format!("read {}", path.display()));
    let prompt = match (&args.prompt, &args.prompt_file) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(f)) => {
            Some(std::fs::read_to_string(f).with_context(|| format!("read {}", f.display()))?)
        }
        (None, None) => None,
    };
    let output = match &args.output {
        None => None,
        Some(path) => {
            let report: GenerationReport = serde_json::from_slice(&read(path)?)
                .with_context(|| format!("parse {}", path.display()))?;
            let rows = report.tokens.len();
            let row = report.tokens.into_iter().nth(args.row);
            Some(row.with_context(|| format!("row {} of {rows}", args.row))?)
        }
    };
    if (args.token_check || args.rerun || args.spot_checks > 0) && prompt.is_none() {
        bail!("--token-check, --rerun, and --spot-checks need --prompt or --prompt-file");
    }
    let inputs = Inputs {
        receipt: read(&args.receipt)?,
        known_keys: args.known_keys.as_deref().map(known_keys).transpose()?,
        model_dir: args.model.clone(),
        engine: args.engine.clone(),
        prompt,
        output,
        row: args.row,
        token_check: args.token_check,
        rerun: args.rerun,
        trace: args.trace.clone(),
        spot_checks: args.spot_checks,
        spot_seed: None,
    };
    let outcome = verify_all(&inputs)?;
    for c in &outcome.checks {
        println!(
            "{:>14}: {:<11} {} ({:.2} ms)",
            c.name,
            c.status.as_str(),
            c.detail,
            c.ms
        );
    }
    if let Some(t) = &outcome.tokens
        && t.near_ties > 0
    {
        println!(
            "{:>14}: largest margin {:.4}, largest rank {}",
            "near ties", t.near_tie_margin, t.near_tie_rank
        );
    }
    if let Some(path) = &args.json {
        let checks: serde_json::Map<String, serde_json::Value> = outcome
            .checks
            .iter()
            .map(|c| {
                let value =
                    serde_json::json!({"status": c.status.as_str(), "detail": c.detail, "ms": c.ms});
                (c.name.to_string(), value)
            })
            .collect();
        let tokens = outcome.tokens.as_ref().map(|t| {
            serde_json::json!({
                "choice": t.choice, "near_ties": t.near_ties, "failures": t.failures,
                "first_failure": t.first_failure, "near_tie_margin": t.near_tie_margin,
                "near_tie_rank": t.near_tie_rank, "misses": t.misses,
            })
        });
        let line = serde_json::json!({
            "receipt": args.receipt, "model": args.model, "checks": checks, "tokens": tokens,
            "spots": outcome.spots.iter().map(|s| serde_json::json!({
                "stage": s.pair.stage, "position": s.pair.position, "bytes": s.bytes,
                "error": s.error, "tokens": s.tokens, "token_failures": s.token_failures,
                "ms": s.ms,
            })).collect::<Vec<_>>(),
            "load_ms": outcome.load_ms, "prompt_tokens": outcome.prompt_tokens,
        });
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("open {}", path.display()))?;
        writeln!(file, "{line}")?;
    }
    Ok(outcome.failed())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn receipt_path(out: &Path, row: usize, batch: usize) -> PathBuf {
    let mut name = out.as_os_str().to_owned();
    if batch > 1 {
        name.push(format!(".{row}"));
    }
    name.push(".receipt");
    PathBuf::from(name)
}

fn generate(args: GenerateArgs) -> anyhow::Result<()> {
    let prompt = match (&args.prompt, &args.prompt_file) {
        (Some(p), _) => p.clone(),
        (None, Some(f)) => {
            std::fs::read_to_string(f).with_context(|| format!("read {}", f.display()))?
        }
        (None, None) => bail!("give --prompt or --prompt-file"),
    };
    if args.temperature.is_some() && args.batch.get() != 1 {
        bail!("--temperature needs --batch 1");
    }
    if args.trace.is_some() && args.batch.get() != 1 {
        bail!("--trace needs --batch 1");
    }
    let signer = match &args.software_key {
        Some(path) => software_signer(path)?,
        None => enclave_signer(
            &args
                .key
                .clone()
                .unwrap_or_else(fornace_receipt::default_key_path),
        )?,
    };

    let start = Instant::now();
    let exe = std::env::current_exe().context("find the running binary")?;
    let (engine_bytes, engine_hash) =
        hash_file(&exe).with_context(|| format!("hash {}", exe.display()))?;
    let engine_hash_ms = ms(start);

    let config = LoadConfig {
        model_dir: args.model.clone(),
        dtype: args.dtype,
        device: args.device,
        max_new_tokens: args.max_new_tokens,
        batch: args.batch.get(),
        kv_cache: args.kv_cache,
        block_size: args.block_size.get(),
        kv_capacity: args.kv_capacity.map(NonZeroUsize::get),
        share_prefix: args.share_prefix,
        attention: args.attention,
        sync_spans: false,
        ignore_eos: args.ignore_eos,
        repeat_penalty: DEFAULT_REPEAT_PENALTY,
        draft: None,
    };
    let options = GenerateOptions {
        temperature: args.temperature,
        seed: args.seed,
        ..GenerateOptions::from(&config)
    };
    let settings = engine::settings(&config, &options, None);

    let names = engine::model_files(&config)?;
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let stamps = || {
        FileStamps::read(&config.model_dir, &names)
            .with_context(|| format!("stat the model files in {}", config.model_dir.display()))
    };

    // The stamps are from before the load, so a change during the load, the
    // hash, or the generation stops the receipt.
    let loaded_stamps = stamps()?;
    let start = Instant::now();
    let mut engine = Engine::load(&config)?;
    let load_ms = ms(start);

    // Once, after the load, so the files are in the page cache.
    let start = Instant::now();
    let model = Manifest::hash_files(&config.model_dir, &names)
        .with_context(|| format!("hash the model files in {}", config.model_dir.display()))?;
    let model_hash_ms = ms(start);
    let model_bytes: u64 = model.files().iter().map(|f| f.size).sum();

    let prompt_tokens = engine.tokenize(&prompt)?;
    let run = |engine: &mut Engine| {
        if args.temperature.is_some() {
            engine.generate_stream(&prompt, &options, &mut |_| ControlFlow::Continue(()))
        } else {
            engine.generate_tokens(&vec![prompt_tokens.clone(); config.batch])
        }
    };
    let mut warmups = Vec::new();
    for _ in 0..args.warmup {
        warmups.push(run(&mut engine)?.tokens);
    }
    let monitor = Monitor::start().context("count the open sockets")?;
    let start = Instant::now();
    let report = run(&mut engine)?;
    let generate_ms = ms(start);
    let sockets = monitor.stop().context("count the open sockets")?;

    let warmup_same = warmups.iter().filter(|t| **t == report.tokens).count();

    let json = serde_json::to_string_pretty(&report)?;
    std::fs::write(&args.out, json).with_context(|| format!("write {}", args.out.display()))?;

    // The hash is from the load. The stamps show that the files did not
    // change since, if the file system tells the truth.
    let start = Instant::now();
    if let Some(name) = loaded_stamps.changed(&stamps()?) {
        bail!("model file {name} changed after the load: no receipt");
    }
    let model_check_ms = ms(start);

    let (mut trace_ms, mut commit_ms, mut trace_bytes) = (0.0, 0.0, 0);
    let mut commitment = None;
    if let Some(path) = &args.trace {
        let start = Instant::now();
        let trace = Trace::record(&mut engine, &prompt_tokens, &report.tokens[0], &options)?;
        trace_ms = ms(start);
        let start = Instant::now();
        commitment = Some(trace.commitment(&trace.commit()));
        commit_ms = ms(start);
        let file = std::fs::File::create(path)
            .and_then(|file| {
                trace.write(std::io::BufWriter::new(&file))?;
                file.metadata()
            })
            .with_context(|| format!("write {}", path.display()))?;
        trace_bytes = file.len();
    }

    let issued_at = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let (mut request_hash_ms, mut response_hash_ms, mut sign_ms) = (0.0, 0.0, 0.0);
    let mut receipt_bytes = 0;
    for (row, tokens) in report.tokens.iter().enumerate() {
        let start = Instant::now();
        let request = request_hash(&prompt_tokens, &settings);
        request_hash_ms += ms(start);
        let start = Instant::now();
        let response = response_hash(tokens);
        response_hash_ms += ms(start);
        let mut nonce = [0u8; NONCE_LEN];
        getrandom::fill(&mut nonce).context("read the OS random source")?;
        let receipt = Receipt {
            issued_at,
            nonce,
            model: model.clone(),
            engine_hash,
            settings: settings.clone(),
            request_hash: request,
            response_hash: response,
            sockets,
            trace: commitment,
        };
        let start = Instant::now();
        let message = sign(&receipt, signer.as_ref())?;
        sign_ms += ms(start);
        receipt_bytes = message.len();
        let path = receipt_path(&args.out, row, report.batch);
        std::fs::write(&path, &message).with_context(|| format!("write {}", path.display()))?;
        eprintln!("wrote {} ({} bytes)", path.display(), message.len());
    }

    let rows = report.tokens.len() as f64;
    let costs = [
        ("model", args.model.display().to_string()),
        ("dtype", args.dtype.to_string()),
        ("device", args.device.to_string()),
        ("batch", report.batch.to_string()),
        ("warmup", args.warmup.to_string()),
        ("warmup_same", warmup_same.to_string()),
        ("prompt_tokens", prompt_tokens.len().to_string()),
        ("generated_tokens", report.generated_tokens.to_string()),
        ("load_ms", format!("{load_ms:.1}")),
        ("generate_ms", format!("{generate_ms:.1}")),
        ("model_bytes", model_bytes.to_string()),
        ("model_hash_ms", format!("{model_hash_ms:.1}")),
        ("model_check_ms", format!("{model_check_ms:.4}")),
        ("socket_counts", sockets.counts.to_string()),
        ("trace_ms", format!("{trace_ms:.1}")),
        ("commit_ms", format!("{commit_ms:.1}")),
        ("trace_bytes", trace_bytes.to_string()),
        ("sockets_open", sockets.max_open.to_string()),
        ("engine_bytes", engine_bytes.to_string()),
        ("engine_hash_ms", format!("{engine_hash_ms:.2}")),
        ("request_hash_ms", format!("{:.4}", request_hash_ms / rows)),
        (
            "response_hash_ms",
            format!("{:.4}", response_hash_ms / rows),
        ),
        ("sign_ms", format!("{:.2}", sign_ms / rows)),
        ("receipt_bytes", receipt_bytes.to_string()),
    ];
    for (k, v) in &costs {
        eprintln!("{k:>17}: {v}");
    }
    if let Some(path) = &args.costs {
        let new = !path.exists();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("open {}", path.display()))?;
        if new {
            let header: Vec<&str> = costs.iter().map(|(k, _)| *k).collect();
            writeln!(file, "{}", header.join(","))?;
        }
        let row: Vec<&str> = costs.iter().map(|(_, v)| v.as_str()).collect();
        writeln!(file, "{}", row.join(","))?;
    }
    Ok(())
}
