//! Measures the cost of a Remainder_CE proof of one integer matmul Z = Q . X.
//!
//! Q is an int8 matrix (rows x cols). X is an integer matrix (cols x n). Z is
//! the integer product (rows x n). The circuit has one matmul layer and one
//! output layer that checks Q . X - Z = 0.
//!
//! Visibility:
//! - Q is public, or committed (Hyrax only, with a pre-commitment that the
//!   verifier holds).
//! - X is committed. In zk mode the commitment is Hyrax (Pedersen), and the
//!   proof is zero-knowledge. In plain GKR mode the commitment is Ligero, and
//!   the proof is not zero-knowledge.
//! - Z is public.
//!
//! Remainder needs power-of-two dimensions. The program pads rows, cols and n
//! with zeros to the next power of two.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use clap::Parser;
use frontend::layouter::builder::{Circuit, CircuitBuilder, LayerVisibility};
use hyrax::gkr::input_layer::{commit_to_input_values, HyraxProverInputCommitment};
use hyrax::gkr::{verify_hyrax_proof, HyraxProof};
use hyrax::utils::vandermonde::VandermondeInverse;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use remainder::mle::evals::MultilinearExtension;
use remainder::provable_circuit::ProvableCircuit;
use remainder::verifiable_circuit::VerifiableCircuit;
use serde::{Deserialize, Serialize};
use shared_types::config::global_config::{
    global_prover_circuit_description_hash_type, global_verifier_circuit_description_hash_type,
};
use shared_types::config::{GKRCircuitProverConfig, GKRCircuitVerifierConfig, ProofConfig};
use shared_types::pedersen::PedersenCommitter;
use shared_types::transcript::ec_transcript::ECTranscript;
use shared_types::transcript::poseidon_sponge::PoseidonSponge;
use shared_types::transcript::{ProverTranscript, Transcript, TranscriptReader, TranscriptWriter};
use shared_types::{
    perform_function_under_prover_config, perform_function_under_verifier_config, Bn256Point, Fq,
    Fr,
};

type C = Bn256Point;
type Mle = MultilinearExtension<Fr>;

/// Integer block scales s[r][b] = m[r][b] * 2^(e[r][b] - e_min), row-major
/// (padded_rows x padded_cols/32). Set only with --scales. The verifier
/// knows them (public input layer "Scales").
static SCALES: std::sync::OnceLock<Vec<i64>> = std::sync::OnceLock::new();

/// Sets the scales input on a circuit, if the scales are on.
fn set_scales(c: &mut Circuit<Fr>) {
    if let Some(s) = SCALES.get() {
        c.set_input("S", mle(s));
    }
}

const PEDERSEN_STRING: &str = "fornace remainder-matmul Pedersen generators";

#[derive(Parser, Debug)]
#[command(about = "Prove one int8 matmul with Remainder_CE and print one CSV line per run")]
struct Args {
    /// Rows of Q (output features).
    #[arg(long)]
    rows: usize,
    /// Columns of Q (input features).
    #[arg(long)]
    cols: usize,
    /// Columns of X (positions).
    #[arg(long, default_value_t = 1)]
    n: usize,
    /// "on" for the Hyrax (zero-knowledge) path, "off" for plain GKR with Ligero.
    #[arg(long, default_value = "on")]
    zk: String,
    /// "public" or "committed" (committed needs --zk on).
    #[arg(long, default_value = "public")]
    weights: String,
    /// Number of runs in this process.
    #[arg(long, default_value_t = 1)]
    runs: usize,
    /// Seed for Q and X.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Run the soundness checks instead of the timed runs.
    #[arg(long)]
    check: bool,
    /// Stretch: include the Q8_0 block scales as integers (see README).
    #[arg(long)]
    scales: bool,
    /// Only time the absorption of the padded Q into a Hyrax transcript, as
    /// Remainder does for a public input layer. Prints one line.
    #[arg(long)]
    absorb_only: bool,
    /// Print the parts of one Hyrax proof (bytes) instead of timed runs.
    #[arg(long)]
    sizes: bool,
    /// Print the CSV header first.
    #[arg(long)]
    header: bool,
}

/// Padded integer data, row-major.
#[derive(Clone)]
struct Data {
    q: Vec<i64>,
    x: Vec<i64>,
    z: Vec<i64>,
}

struct Dims {
    rows: usize,
    cols: usize,
    n: usize,
    lr: usize,
    lc: usize,
    ln: usize,
}

impl Dims {
    fn new(rows: usize, cols: usize, n: usize) -> Self {
        let lg = |v: usize| v.next_power_of_two().trailing_zeros() as usize;
        Dims {
            rows,
            cols,
            n,
            lr: lg(rows),
            lc: lg(cols),
            ln: lg(n),
        }
    }
    fn pr(&self) -> usize {
        1 << self.lr
    }
    fn pc(&self) -> usize {
        1 << self.lc
    }
    fn pn(&self) -> usize {
        1 << self.ln
    }
}

fn gen_q(d: &Dims, rng: &mut ChaCha20Rng) -> Vec<i64> {
    let mut q = vec![0i64; d.pr() * d.pc()];
    for r in 0..d.rows {
        for k in 0..d.cols {
            q[r * d.pc() + k] = rng.gen_range(-128i64..=127);
        }
    }
    q
}

fn gen_x(d: &Dims, rng: &mut ChaCha20Rng) -> Vec<i64> {
    let mut x = vec![0i64; d.pc() * d.pn()];
    for k in 0..d.cols {
        for j in 0..d.n {
            x[k * d.pn() + j] = rng.gen_range(-(1i64 << 24)..=(1i64 << 24));
        }
    }
    x
}

fn matmul(d: &Dims, q: &[i64], x: &[i64]) -> Vec<i64> {
    let (pc, pn) = (d.pc(), d.pn());
    let mut z = vec![0i64; d.pr() * pn];
    for r in 0..d.pr() {
        for k in 0..pc {
            let a = q[r * pc + k];
            if a == 0 {
                continue;
            }
            for j in 0..pn {
                z[r * pn + j] += a * x[k * pn + j];
            }
        }
    }
    z
}

fn mle(v: &[i64]) -> Mle {
    v.to_vec().into()
}

fn build_circuit(d: &Dims, weights_committed: bool) -> Circuit<Fr> {
    let mut b = CircuitBuilder::<Fr>::new();
    let wvis = if weights_committed {
        LayerVisibility::Committed
    } else {
        LayerVisibility::Public
    };
    let wl = b.add_input_layer("Weights", wvis);
    let xl = b.add_input_layer("Activations", LayerVisibility::Committed);
    let zl = b.add_input_layer("Output", LayerVisibility::Public);
    let q = b.add_input_shred("Q", d.lr + d.lc, &wl);
    let x = b.add_input_shred("X", d.lc + d.ln, &xl);
    let z = b.add_input_shred("Z", d.lr + d.ln, &zl);
    let prod = if SCALES.get().is_some() {
        // Expand s[r][b] to every k in block b with one data-parallel identity
        // gate (one copy for each row), then multiply it into Q element by
        // element. Then (s . Q) X = sum over b of s[r][b] * Z_b[r].
        let sl = b.add_input_layer("Scales", LayerVisibility::Public);
        let s = b.add_input_shred("S", d.lr + d.lc - 5, &sl);
        let wiring: Vec<(u32, u32)> = (0..d.pc() as u32).map(|k| (k, k / 32)).collect();
        let s_exp = b.add_identity_gate_node(&s, wiring, d.lr + d.lc, Some(d.lr));
        let qs = b.add_sector(q.expr() * s_exp.expr());
        b.add_matmult_node(&qs, (d.lr, d.lc), &x, (d.lc, d.ln))
    } else {
        b.add_matmult_node(&q, (d.lr, d.lc), &x, (d.lc, d.ln))
    };
    let diff = b.add_sector(prod - z);
    b.set_output(&diff);
    b.build().expect("circuit build failed")
}

fn peak_rss_bytes() -> i64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    // macOS gives ru_maxrss in bytes.
    ru.ru_maxrss
}

// ---------------------------------------------------------------- Hyrax (zk)

fn hyrax_prover_config() -> GKRCircuitProverConfig {
    GKRCircuitProverConfig::hyrax_compatible_runtime_optimized_default()
}

fn committer_for(d: &Dims) -> PedersenCommitter<C> {
    // Hyrax commits a layer with 2^num_vars values as a matrix with
    // 2^(num_vars/2) columns. One generator is needed for each column.
    let need = 1usize << ((d.lr + d.lc).max(d.lc + d.ln) / 2);
    PedersenCommitter::new(need.max(512), PEDERSEN_STRING, None)
}

/// The Hyrax commitment to one committed layer, made before the proof.
fn hyrax_precommit(
    values: &Mle,
    committer: &PedersenCommitter<C>,
) -> HyraxProverInputCommitment<C> {
    let nv = values.num_vars();
    let mut rng = ChaCha20Rng::from_entropy();
    commit_to_input_values(nv, nv / 2, values, committer, &mut rng)
}

struct HyraxOut {
    proof: HyraxProof<C>,
    config: ProofConfig,
    prove_ms: f64,
}

fn hyrax_prove(
    circuit: &Circuit<Fr>,
    data: &Data,
    q_pre: Option<&HyraxProverInputCommitment<C>>,
    x_pre: Option<&HyraxProverInputCommitment<C>>,
    committer: &PedersenCommitter<C>,
) -> HyraxOut {
    let mut c = circuit.clone();
    c.set_input("Q", mle(&data.q));
    c.set_input("X", mle(&data.x));
    c.set_input("Z", mle(&data.z));
    set_scales(&mut c);
    let mut pc = c
        .gen_hyrax_provable_circuit::<C>()
        .expect("provable circuit");
    if let Some(p) = q_pre {
        pc.set_pre_commitment("Weights", p.clone(), None).unwrap();
    }
    if let Some(p) = x_pre {
        pc.set_pre_commitment("Activations", p.clone(), None)
            .unwrap();
    }
    // Blinding factors come from a CSPRNG seeded from the OS.
    let mut blinding_rng = ChaCha20Rng::from_entropy();
    let mut converter = VandermondeInverse::new();
    let mut transcript: ECTranscript<C, PoseidonSponge<Fq>> =
        ECTranscript::new("remainder-matmul transcript");
    let cfg = hyrax_prover_config();
    let t = Instant::now();
    let (proof, config) = perform_function_under_prover_config!(
        |w, x, y, z| pc.prove(w, x, y, z),
        &cfg,
        committer,
        &mut blinding_rng,
        &mut converter,
        &mut transcript
    );
    let prove_ms = t.elapsed().as_secs_f64() * 1e3;
    HyraxOut {
        proof,
        config,
        prove_ms,
    }
}

/// What the verifier holds.
struct HyraxVerifierView<'a> {
    q: Option<&'a [i64]>,
    z: &'a [i64],
    q_com: Option<Vec<C>>,
    x_com: Option<Vec<C>>,
}

/// Returns Ok(verify_ms) if the proof verifies, Err(message) if not.
fn hyrax_verify(
    circuit: &Circuit<Fr>,
    view: &HyraxVerifierView,
    out: &HyraxOut,
    committer: &PedersenCommitter<C>,
) -> Result<f64, String> {
    let mut c = circuit.clone();
    if let Some(q) = view.q {
        c.set_input("Q", mle(q));
    }
    c.set_input("Z", mle(view.z));
    set_scales(&mut c);
    let mut vc = c
        .gen_hyrax_verifiable_circuit::<C>()
        .expect("verifiable circuit");
    if let Some(com) = &view.q_com {
        vc.set_pre_commitment("Weights", com.clone()).unwrap();
    }
    if let Some(com) = &view.x_com {
        vc.set_pre_commitment("Activations", com.clone()).unwrap();
    }
    let vcfg = GKRCircuitVerifierConfig::new_from_prover_config(&hyrax_prover_config(), false);
    let mut transcript: ECTranscript<C, PoseidonSponge<Fq>> =
        ECTranscript::new("remainder-matmul transcript");
    let t = Instant::now();
    // verify_hyrax_proof panics when the proof does not verify.
    let r = catch_unwind(AssertUnwindSafe(|| {
        perform_function_under_verifier_config!(
            verify_hyrax_proof,
            &vcfg,
            &out.proof,
            &vc,
            committer,
            &mut transcript,
            &out.config
        )
    }));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    r.map(|_| ms).map_err(panic_msg)
}

/// (bytes without public input values, bytes of the public input values).
fn hyrax_proof_bytes(proof: &HyraxProof<C>) -> (u64, u64) {
    let total = bincode::serialized_size(proof).unwrap();
    let mut stripped = proof.clone();
    for p in stripped.public_inputs.iter_mut() {
        p.1 = None;
    }
    let without = bincode::serialized_size(&stripped).unwrap();
    (without, total - without)
}

// ------------------------------------------------------- plain GKR (no zk)

fn gkr_prover_config() -> GKRCircuitProverConfig {
    GKRCircuitProverConfig::runtime_optimized_default()
}

struct GkrOut {
    transcript: Transcript<Fr>,
    config: ProofConfig,
    prove_ms: f64,
}

fn gkr_prove(circuit: &Circuit<Fr>, data: &Data) -> GkrOut {
    let mut c = circuit.clone();
    c.set_input("Q", mle(&data.q));
    c.set_input("X", mle(&data.x));
    c.set_input("Z", mle(&data.z));
    set_scales(&mut c);
    let pc = c.gen_provable_circuit().expect("provable circuit");
    let mut tw = TranscriptWriter::<Fr, PoseidonSponge<Fr>>::new("GKR Prover Transcript");
    let cfg = gkr_prover_config();
    let t = Instant::now();
    let config = perform_function_under_prover_config!(
        |pc: &ProvableCircuit<Fr>, tw: &mut TranscriptWriter<Fr, PoseidonSponge<Fr>>| pc
            .prove(global_prover_circuit_description_hash_type(), tw),
        &cfg,
        &pc,
        &mut tw
    )
    .expect("GKR prove failed");
    let prove_ms = t.elapsed().as_secs_f64() * 1e3;
    GkrOut {
        transcript: tw.get_transcript(),
        config,
        prove_ms,
    }
}

fn gkr_verify(circuit: &Circuit<Fr>, q: &[i64], z: &[i64], out: &GkrOut) -> Result<f64, String> {
    let mut c = circuit.clone();
    c.set_input("Q", mle(q));
    c.set_input("Z", mle(z));
    set_scales(&mut c);
    let vc = c.gen_verifiable_circuit().expect("verifiable circuit");
    let vcfg = GKRCircuitVerifierConfig::new_from_prover_config(&gkr_prover_config(), false);
    let mut reader = TranscriptReader::<Fr, PoseidonSponge<Fr>>::new(out.transcript.clone());
    let t = Instant::now();
    let r = catch_unwind(AssertUnwindSafe(|| {
        perform_function_under_verifier_config!(
            |vc: &VerifiableCircuit<Fr>,
             rd: &mut TranscriptReader<Fr, PoseidonSponge<Fr>>,
             pc: &ProofConfig| vc.verify(
                global_verifier_circuit_description_hash_type(),
                rd,
                pc
            ),
            &vcfg,
            &vc,
            &mut reader,
            &out.config
        )
    }));
    let ms = t.elapsed().as_secs_f64() * 1e3;
    match r {
        Ok(Ok(())) => Ok(ms),
        Ok(Err(e)) => Err(format!("{e}")),
        Err(p) => Err(panic_msg(p)),
    }
}

/// A copy of the serde layout of `shared_types::transcript::Transcript`. The
/// fields of that type are private. This copy lets us count the bytes of the
/// public input values in the transcript.
#[derive(Serialize, Deserialize)]
enum OpCopy {
    Append(String, Vec<Fr>),
    AppendInput(String, Vec<Fr>, Vec<Fr>),
    Squeeze(String, usize),
}

#[derive(Serialize, Deserialize)]
struct TranscriptCopy {
    label: String,
    operations: Vec<OpCopy>,
}

/// (bytes without public input values, bytes of the public input values).
fn gkr_proof_bytes(t: &Transcript<Fr>) -> (u64, u64) {
    let bytes = bincode::serialize(t).unwrap();
    let total = bytes.len() as u64;
    let mut copy: TranscriptCopy = bincode::deserialize(&bytes).unwrap();
    for op in copy.operations.iter_mut() {
        if let OpCopy::AppendInput(label, elems, _) = op {
            if label == "Public input layer" {
                elems.clear();
            }
        }
    }
    let without = bincode::serialized_size(&copy).unwrap();
    (without, total - without)
}

/// Replaces the values of one public input layer inside a Hyrax proof. This
/// makes the public data in the proof agree with the verifier's copy, so that
/// the plain equality check passes and the cryptographic checks must reject.
fn hyrax_replace_public(out: &HyraxOut, old: &[i64], new: &[i64]) -> HyraxOut {
    let (old, new) = (mle(old), mle(new));
    let mut proof = out.proof.clone();
    let mut hits = 0;
    for p in proof.public_inputs.iter_mut() {
        if p.1.as_ref() == Some(&old) {
            p.1 = Some(new.clone());
            hits += 1;
        }
    }
    assert_eq!(hits, 1, "public input layer not found");
    HyraxOut {
        proof,
        config: out.config,
        prove_ms: out.prove_ms,
    }
}

/// The SHA-256 hash chain digest that Remainder appends after public input
/// values. The function in Remainder is private, so we get it from a
/// throwaway transcript.
fn input_digest(elems: &[Fr]) -> Vec<Fr> {
    let mut tw = TranscriptWriter::<Fr, PoseidonSponge<Fr>>::new("digest");
    tw.append_input_elements("digest", elems);
    let copy: TranscriptCopy =
        bincode::deserialize(&bincode::serialize(&tw.get_transcript()).unwrap()).unwrap();
    match copy.operations.into_iter().next() {
        Some(OpCopy::AppendInput(_, _, d)) => d,
        _ => unreachable!(),
    }
}

/// The same for a plain GKR transcript. `which` counts the public input
/// layers in order of layer ID (0 = Q, 1 = Z).
fn gkr_replace_public(out: &GkrOut, which: usize, new: &[i64]) -> GkrOut {
    let bytes = bincode::serialize(&out.transcript).unwrap();
    let mut copy: TranscriptCopy = bincode::deserialize(&bytes).unwrap();
    let new_mle = mle(new);
    let mut seen = 0;
    for op in copy.operations.iter_mut() {
        if let OpCopy::AppendInput(label, elems, digest) = op {
            if label == "Public input layer" {
                if seen == which {
                    *elems = new_mle.iter().collect();
                    *digest = input_digest(elems);
                }
                seen += 1;
            }
        }
    }
    let transcript: Transcript<Fr> =
        bincode::deserialize(&bincode::serialize(&copy).unwrap()).unwrap();
    GkrOut {
        transcript,
        config: out.config,
        prove_ms: out.prove_ms,
    }
}

/// Prints the size of each part of one honest Hyrax proof.
fn hyrax_sizes(a: &Args, d: &Dims) {
    let wc = a.weights == "committed";
    let data = make_data(d, a.seed);
    let circuit = build_circuit(d, wc);
    let committer = committer_for(d);
    let q_pre = wc.then(|| hyrax_precommit(&mle(&data.q), &committer));
    let out = hyrax_prove(&circuit, &data, q_pre.as_ref(), None, &committer);
    let sz = |v: &dyn erased::Ser| v.size();
    let p = &out.proof;
    println!(
        "sizes,{},{},{},weights={}",
        d.pr(),
        d.pc(),
        d.pn(),
        a.weights
    );
    println!("sizes,total,{}", sz(p));
    println!("sizes,public_inputs,{}", sz(&p.public_inputs));
    println!("sizes,circuit_proof,{}", sz(&p.circuit_proof));
    println!(
        "sizes,claims_on_public_values,{}",
        sz(&p.claims_on_public_values)
    );
    for ip in &p.hyrax_input_proofs {
        println!(
            "sizes,input_layer_{:?},commitment_points={},commitment_bytes={},evaluation_proofs_bytes={}",
            ip.layer_id,
            ip.input_commitment.len(),
            sz(&ip.input_commitment),
            sz(&ip.evaluation_proofs)
        );
    }
}

mod erased {
    pub trait Ser {
        fn size(&self) -> u64;
    }
    impl<T: serde::Serialize> Ser for T {
        fn size(&self) -> u64 {
            bincode::serialized_size(self).unwrap()
        }
    }
}

// ----------------------------------------------------------------- helpers

/// The source location of the last panic (set by the panic hook in check mode).
static LAST_PANIC_AT: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn panic_msg(p: Box<dyn std::any::Any + Send>) -> String {
    let at = LAST_PANIC_AT.lock().unwrap().clone();
    let at = at.rsplit("/src/").next().unwrap_or("").to_string();
    format!("[{at}] {}", panic_text(p))
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    }
}

fn short(s: &str) -> String {
    let one_line = s.replace(['\n', ','], " ");
    one_line.chars().take(120).collect()
}

fn make_data(d: &Dims, seed: u64) -> Data {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let q = gen_q(d, &mut rng);
    let x = gen_x(d, &mut rng);
    let z = match SCALES.get() {
        Some(sc) => {
            let nb = d.pc() / 32;
            let qs: Vec<i64> = (0..q.len())
                .map(|i| sc[(i / d.pc()) * nb + (i % d.pc()) / 32] * q[i])
                .collect();
            matmul(d, &qs, &x)
        }
        None => matmul(d, &q, &x),
    };
    Data { q, x, z }
}

// --------------------------------------------------------------- timed runs

fn timed_runs(a: &Args, d: &Dims) {
    let zk = a.zk == "on";
    let wc = a.weights == "committed";
    assert!(a.weights == "public" || a.weights == "committed");
    assert!(zk || !wc, "--weights committed needs --zk on");
    if a.header {
        println!("rows,cols,padded_rows,padded_cols,n,padded_n,zk,weights,scales,prove_ms,verify_ms,proof_bytes,public_input_bytes,weight_commit_ms,peak_rss_bytes_inproc");
    }
    if a.scales {
        // f16 mantissa with the hidden bit: m in [1024, 2047]. Exponent
        // offset e - e_min in [0, 7]. Padded rows and blocks get 0.
        let mut rng = ChaCha20Rng::seed_from_u64(a.seed + 7);
        let nb = d.pc() / 32;
        let real_nb = d.cols.div_ceil(32);
        let mut sc = vec![0i64; d.pr() * nb];
        for r in 0..d.rows {
            for b in 0..real_nb {
                sc[r * nb + b] = rng.gen_range(1024i64..=2047) << rng.gen_range(0..=7);
            }
        }
        SCALES.set(sc).unwrap();
    }
    let data = make_data(d, a.seed);
    let circuit = build_circuit(d, wc);
    let committer = if zk { Some(committer_for(d)) } else { None };
    for _ in 0..a.runs {
        let (prove_ms, verify_ms, bytes, pub_bytes, wc_ms) = if zk {
            let committer = committer.as_ref().unwrap();
            let (q_pre, wc_ms) = if wc {
                let t = Instant::now();
                let p = hyrax_precommit(&mle(&data.q), committer);
                (Some(p), t.elapsed().as_secs_f64() * 1e3)
            } else {
                (None, 0.0)
            };
            let out = hyrax_prove(&circuit, &data, q_pre.as_ref(), None, committer);
            let view = HyraxVerifierView {
                q: if wc { None } else { Some(&data.q) },
                z: &data.z,
                q_com: q_pre.as_ref().map(|p| p.commitment.clone()),
                x_com: None,
            };
            let v =
                hyrax_verify(&circuit, &view, &out, committer).expect("honest proof must verify");
            let (b, pb) = hyrax_proof_bytes(&out.proof);
            (out.prove_ms, v, b, pb, wc_ms)
        } else {
            let out = gkr_prove(&circuit, &data);
            let v = gkr_verify(&circuit, &data.q, &data.z, &out).expect("honest proof must verify");
            let (b, pb) = gkr_proof_bytes(&out.transcript);
            (out.prove_ms, v, b, pb, 0.0)
        };
        println!(
            "{},{},{},{},{},{},{},{},{},{:.1},{:.1},{},{},{:.1},{}",
            d.rows,
            d.cols,
            d.pr(),
            d.pc(),
            d.n,
            d.pn(),
            if zk { "on" } else { "off" },
            a.weights,
            if a.scales { "on" } else { "off" },
            prove_ms,
            verify_ms,
            bytes,
            pub_bytes,
            wc_ms,
            peak_rss_bytes()
        );
    }
}

// ---------------------------------------------------------- soundness checks

fn report(name: &str, r: Result<f64, String>) {
    match r {
        Ok(_) => println!("check,{name},ACCEPTED"),
        Err(e) => println!("check,{name},REJECTED,{}", short(&e)),
    }
}

/// Runs `f` and turns a panic in the prover into a message.
fn try_prove<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(panic_msg)
}

fn checks_zk(d: &Dims, seed: u64) {
    let data = make_data(d, seed);
    let other = make_data(d, seed + 1000);
    // The same Q, another X.
    let x2 = other.x.clone();
    let z2 = matmul(d, &data.q, &x2);

    let circ_pub = build_circuit(d, false);
    let circ_com = build_circuit(d, true);
    let committer = committer_for(d);

    let mut z_bad = data.z.clone();
    z_bad[0] += 1;
    let mut q_bad = data.q.clone();
    q_bad[0] = if q_bad[0] == 127 { 126 } else { q_bad[0] + 1 };
    let z_qbad = matmul(d, &q_bad, &data.x);

    // 0. Control: honest proofs verify.
    let honest = hyrax_prove(&circ_pub, &data, None, None, &committer);
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &data.z,
        q_com: None,
        x_com: None,
    };
    report(
        "zk_q_public_honest(expect ACCEPTED)",
        hyrax_verify(&circ_pub, &view, &honest, &committer),
    );

    let q_pre = hyrax_precommit(&mle(&data.q), &committer);
    let honest_c = hyrax_prove(&circ_com, &data, Some(&q_pre), None, &committer);
    let view_c = HyraxVerifierView {
        q: None,
        z: &data.z,
        q_com: Some(q_pre.commitment.clone()),
        x_com: None,
    };
    report(
        "zk_q_committed_honest(expect ACCEPTED)",
        hyrax_verify(&circ_com, &view_c, &honest_c, &committer),
    );

    // 1a. Change one element of the claimed Z. Honest proof; the verifier holds Z with one changed element.
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z_bad,
        q_com: None,
        x_com: None,
    };
    report(
        "zk_z_changed_verifier_side",
        hyrax_verify(&circ_pub, &view, &honest, &committer),
    );

    // 1b. The prover claims Z with one changed element and makes a proof for it.
    let bad = Data {
        z: z_bad.clone(),
        ..data.clone()
    };
    match try_prove(|| hyrax_prove(&circ_pub, &bad, None, None, &committer)) {
        Ok(out) => {
            let view = HyraxVerifierView {
                q: Some(&data.q),
                z: &z_bad,
                q_com: None,
                x_com: None,
            };
            report(
                "zk_z_changed_prover_side",
                hyrax_verify(&circ_pub, &view, &out, &committer),
            );
        }
        Err(e) => println!("check,zk_z_changed_prover_side,PROVER_PANIC,{}", short(&e)),
    }

    // 1c. Honest proof. The Z inside the proof and the verifier's Z both get one changed element.
    let forged = hyrax_replace_public(&honest, &data.z, &z_bad);
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z_bad,
        q_com: None,
        x_com: None,
    };
    report(
        "zk_z_changed_in_proof_and_verifier",
        hyrax_verify(&circ_pub, &view, &forged, &committer),
    );

    // 2a. Q public: the prover uses Q with one changed weight (and the matching Z).
    //     The verifier holds the true Q and the prover's Z.
    let bad = Data {
        q: q_bad.clone(),
        x: data.x.clone(),
        z: z_qbad.clone(),
    };
    let out = hyrax_prove(&circ_pub, &bad, None, None, &committer);
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z_qbad,
        q_com: None,
        x_com: None,
    };
    report(
        "zk_q_public_weight_changed",
        hyrax_verify(&circ_pub, &view, &out, &committer),
    );

    // 2a'. As 2a, but the Q inside the proof is set back to the true Q.
    let forged = hyrax_replace_public(&out, &q_bad, &data.q);
    report(
        "zk_q_public_weight_changed_proof_relabelled",
        hyrax_verify(&circ_pub, &view, &forged, &committer),
    );

    // 2b. Q committed: the prover commits to Q, then changes one weight. It keeps
    //     the old commitment (with its openings) and uses the changed Q in the circuit.
    match try_prove(|| hyrax_prove(&circ_com, &bad, Some(&q_pre), None, &committer)) {
        Ok(out) => {
            let view = HyraxVerifierView {
                q: None,
                z: &z_qbad,
                q_com: Some(q_pre.commitment.clone()),
                x_com: None,
            };
            report(
                "zk_q_committed_weight_changed_after_commit",
                hyrax_verify(&circ_com, &view, &out, &committer),
            );
        }
        Err(e) => println!(
            "check,zk_q_committed_weight_changed_after_commit,PROVER_PANIC,{}",
            short(&e)
        ),
    }

    // 2c. Q committed: the prover makes a fresh commitment to the changed Q.
    //     The verifier holds the commitment to the true Q.
    let out = hyrax_prove(&circ_com, &bad, None, None, &committer);
    let view = HyraxVerifierView {
        q: None,
        z: &z_qbad,
        q_com: Some(q_pre.commitment.clone()),
        x_com: None,
    };
    report(
        "zk_q_committed_fresh_commit_to_changed_q",
        hyrax_verify(&circ_com, &view, &out, &committer),
    );

    // 3a. A proof for another X: the proof is for X1 (Z1). The verifier expects Z2 = Q . X2.
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z2,
        q_com: None,
        x_com: None,
    };
    report(
        "zk_other_x_verifier_expects_z2",
        hyrax_verify(&circ_pub, &view, &honest, &committer),
    );

    // 3a'. As 3a, but the Z inside the proof is set to Z2.
    let forged = hyrax_replace_public(&honest, &data.z, &z2);
    report(
        "zk_other_x_proof_relabelled_z2",
        hyrax_verify(&circ_pub, &view, &forged, &committer),
    );

    // 3b. The verifier holds a commitment to X2 (for example from an earlier
    //     step) and Z2. The proof is for X1 (Z1), with its own commitment.
    let x2_pre = hyrax_precommit(&mle(&x2), &committer);
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z2,
        q_com: None,
        x_com: Some(x2_pre.commitment.clone()),
    };
    report(
        "zk_other_x_verifier_holds_com_x2_and_z2",
        hyrax_verify(&circ_pub, &view, &honest, &committer),
    );

    // 3c. As 3b, but the verifier holds Z1 (the Z of the proof) and com(X2).
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &data.z,
        q_com: None,
        x_com: Some(x2_pre.commitment.clone()),
    };
    report(
        "zk_other_x_verifier_holds_com_x2_and_z1",
        hyrax_verify(&circ_pub, &view, &honest, &committer),
    );

    // 3d. Control for 3b: the verifier holds com(X2), and the proof uses that pre-commitment.
    let d2 = Data {
        q: data.q.clone(),
        x: x2.clone(),
        z: z2.clone(),
    };
    let out = hyrax_prove(&circ_pub, &d2, None, Some(&x2_pre), &committer);
    let view = HyraxVerifierView {
        q: Some(&data.q),
        z: &z2,
        q_com: None,
        x_com: Some(x2_pre.commitment.clone()),
    };
    report(
        "zk_x_precommit_honest(expect ACCEPTED)",
        hyrax_verify(&circ_pub, &view, &out, &committer),
    );
}

fn checks_gkr(d: &Dims, seed: u64) {
    let data = make_data(d, seed);
    let other = make_data(d, seed + 1000);
    let z2 = matmul(d, &data.q, &other.x);
    let circ = build_circuit(d, false);
    let mut z_bad = data.z.clone();
    z_bad[0] += 1;
    let mut q_bad = data.q.clone();
    q_bad[0] = if q_bad[0] == 127 { 126 } else { q_bad[0] + 1 };
    let z_qbad = matmul(d, &q_bad, &data.x);

    let honest = gkr_prove(&circ, &data);
    report(
        "gkr_honest(expect ACCEPTED)",
        gkr_verify(&circ, &data.q, &data.z, &honest),
    );
    report(
        "gkr_z_changed_verifier_side",
        gkr_verify(&circ, &data.q, &z_bad, &honest),
    );
    let bad = Data {
        z: z_bad.clone(),
        ..data.clone()
    };
    match try_prove(|| gkr_prove(&circ, &bad)) {
        Ok(out) => report(
            "gkr_z_changed_prover_side",
            gkr_verify(&circ, &data.q, &z_bad, &out),
        ),
        Err(e) => println!("check,gkr_z_changed_prover_side,PROVER_PANIC,{}", short(&e)),
    }
    let bad = Data {
        q: q_bad,
        x: data.x.clone(),
        z: z_qbad.clone(),
    };
    let out = gkr_prove(&circ, &bad);
    report(
        "gkr_q_public_weight_changed",
        gkr_verify(&circ, &data.q, &z_qbad, &out),
    );
    report(
        "gkr_other_x_verifier_expects_z2",
        gkr_verify(&circ, &data.q, &z2, &honest),
    );
    report(
        "gkr_z_changed_in_proof_and_verifier",
        gkr_verify(
            &circ,
            &data.q,
            &z_bad,
            &gkr_replace_public(&honest, 1, &z_bad),
        ),
    );
    report(
        "gkr_q_public_weight_changed_proof_relabelled",
        gkr_verify(
            &circ,
            &data.q,
            &z_qbad,
            &gkr_replace_public(&out, 0, &data.q),
        ),
    );
    report(
        "gkr_other_x_proof_relabelled_z2",
        gkr_verify(&circ, &data.q, &z2, &gkr_replace_public(&honest, 1, &z2)),
    );
}

fn main() {
    let a = Args::parse();
    assert!(a.zk == "on" || a.zk == "off", "--zk must be on or off");
    let d = Dims::new(a.rows, a.cols, a.n);
    if a.absorb_only {
        use shared_types::transcript::ec_transcript::ECTranscriptTrait;
        let data = make_data(&d, a.seed);
        let elems: Vec<Fr> = mle(&data.q).iter().collect();
        let mut t: ECTranscript<C, PoseidonSponge<Fq>> = ECTranscript::new("absorb");
        let start = Instant::now();
        t.append_input_scalar_field_elems("Public input layer values", &elems);
        println!(
            "absorb,{},{},elements={},ms={:.1}",
            d.pr(),
            d.pc(),
            elems.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
        return;
    }
    if a.sizes {
        hyrax_sizes(&a, &d);
        return;
    }
    if a.check {
        // The checks expect panics. Keep stderr short.
        std::panic::set_hook(Box::new(|info| {
            if let Some(l) = info.location() {
                *LAST_PANIC_AT.lock().unwrap() = format!("{}:{}", l.file(), l.line());
            }
        }));
        if a.zk == "on" {
            checks_zk(&d, a.seed);
        } else {
            checks_gkr(&d, a.seed);
        }
    } else {
        timed_runs(&a, &d);
    }
}
