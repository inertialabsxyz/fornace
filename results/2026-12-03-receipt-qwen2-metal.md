# A Secure Enclave receipt shows who signed, not what ran: with a 17-line change, 37 of 40 receipts for llama.cpp tokens pass every check, and a zero-knowledge proof of one matmul takes 3.7 s

## Why it matters

You run a model on your Mac, and you want to show someone which model made
an output. A receipt, signed by a key in the secure hardware of the Mac,
looks like the answer. It names the model files, the program, the settings,
the prompt, and the output. But the secure hardware signs whatever the
program gives it. This result measures what a verifier can check on such a
receipt, and how easy it is to get a valid receipt for tokens that another
program made. Then it measures the cost of a proof, which does not need a
trusted signer.

**This is evidence, not proof.** The verifier checks that the claims agree
with each other, and that the output is consistent with a model. It does not
show that the named program ran, or that the model ran on this Mac.

## What was measured and how

| Item | Value |
|---|---|
| Machine | Apple M4 Pro, 24 GB unified memory, macOS 27.2.1, on a charger |
| Engine | fornace-receipt at `911cdaa`, Candle `e8540dbb`, Metal, KV cache `prealloc`, fused attention |
| Model | Qwen2.5-0.5B-Instruct: `bf16`, `q8` (Q8_0), `q4` (Q4_0). Qwen2.5-7B-Instruct Q8_0 for costs |
| Receipt | COSE_Sign1 (CBOR) with ES256. Key: Apple Secure Enclave. Format: `crates/fornace-receipt/FORMAT.md`, version 3 |
| Verifier | 11 checks. Each can pass, fail, be weak, or be "not checked" |
| Output | 256 tokens for the costs, and 128 for the attack. Greedy, or temperature 0.8 with seed 42 |
| Prompts | Costs: `bench/prompts/alice-128.txt`. Attack: 20 prompts in `bench/prompts/receipt/` |
| Data | `bench/runs/receipt/2026-11-30-911cdaa-*` |
| Prover | Remainder_CE `5687fe7f` (GKR, with Hyrax for zero-knowledge), CPU, `prove/remainder-matmul` at `fdcb039` |

The token check, the re-run, and the integer reference are in the result of
2 December 2026 (`2026-12-02-deterministic-inference-qwen2-metal.md`).

## 1. What does a receipt cost?

Medians of 3 runs. 256 tokens, a 129-token prompt, with the trace. The
model hash is SHA-256 of the model files at load.

| | 0.5B BF16 | 0.5B Q8 | 0.5B Q4 | 7B Q8 |
|---|---:|---:|---:|---:|
| Generation (greedy) | 1,596 ms | 1,149 ms | 884 ms | 8,784 ms |
| Model hash | 422 ms | 225 ms | 121 ms | 3,655 ms |
| Signature (first in the process) | 13.3 ms | 13.2 ms | 12.1 ms | 13.6 ms |
| Trace prefill | 604 ms | 485 ms | 397 ms | 1,870 ms |
| Trace commitment (Merkle) | 14 ms | 14 ms | 14 ms | 66 ms |
| Receipt size | 997 B | 994 B | 994 B | 999 B |
| Trace file | 35.9 MB | 35.9 MB | 35.9 MB | 165.6 MB |

- The request, response, and engine hashes cost 0.02, 0.0, and 4.6 ms.
- Alone, a signature takes 4.5 to 4.7 ms. The first in a process takes 13 ms.
- The model hash is 14 to 42 % of a generation. So the program hashes once
  at load, and keeps the hash with the file size and the change time. The
  receipt then trusts the file system between the hash and the read.

## 2. What does the verifier check, and how long does it take?

Medians of 3 verifications:

| Check | 0.5B BF16 | 0.5B Q8 | 0.5B Q4 | 7B Q8 |
|---|---:|---:|---:|---:|
| Signature | 0.2 ms | 0.2 ms | 0.2 ms | 0.2 ms |
| Request hash | 0.4 ms | 0.4 ms | 0.4 ms | 0.3 ms |
| Model manifest (hash of the files) | 422 ms | 225 ms | 121 ms | 3,561 ms |
| Engine hash | 4.5 ms | 4.5 ms | 4.5 ms | 4.5 ms |
| Token check | 560 ms | 418 ms | 332 ms | 1,708 ms |
| Spot check, 100 pairs | 379 ms | 336 ms | 325 ms | 2,207 ms |
| Re-run (generate again) | 1,596 ms | 1,152 ms | 883 ms | 8,785 ms |

The token check is 35 to 38 % of the generation time on the 0.5B, and 19 %
on the 7B.

## 3. Is the build reproducible?

Yes, with a release script, on one Mac. With the default flags, builds in
two directories with one Cargo home and one toolchain path are equal. They
are not equal with another Cargo home, toolchain path, or `HOME`.
`--remap-path-prefix` removes the paths, but the toolchain path still
changes the UUID (48 bytes). `-Wl,-S` removes that
(`2026-11-30-08ebd10-build.txt`). With `scripts/build-release.sh`, 3 builds
of `27715d7` are equal, also with other compiler flags and other homes
(`2026-11-30-27715d7-release-build.txt`). Not tested: a second machine,
user, or Xcode.

## 4. How easy is it to get a valid receipt for tokens from elsewhere?

Easy. A changed copy of the program took its tokens from another process.
It asked the Secure Enclave to sign a receipt that names the honest program
and model. The change is 17 added lines and 4 removed, with a 6-line script
that reads tokens from llama.cpp. A coding agent wrote it in less than one
hour. The key was a new enclave key that the honest program can also make.
The code is not published.

Of 320 receipts (16 cases of 20 prompts), all pass the signature, key,
engine hash, socket, model, request hash, response hash, and end checks.
Only the token check and the re-run can find them. "Pass" means that no
check fails. The table has 12 of the 16 cases. The others are in
`2026-11-30-911cdaa-attack.txt`.

| Claim | Tokens from | Repeat penalty | Pass | Token check FAIL | Re-run different |
|---|---|---|---:|---:|---:|
| Q8 | Fornace Q8, another process | 1.1 | 20 | 0 | 0 |
| BF16 | Fornace BF16, another process | 1.1 | 20 (weak) | 0 | 0 |
| Q8 | llama.cpp Q8, 0.5B | 1.1 | 0 | 20 | 20 |
| Q8 | llama.cpp Q8, 0.5B | 1.0 | **18** | 1 | 2 |
| Q4 | llama.cpp Q4, 0.5B | 1.1 | 1 | 19 | 19 |
| Q4 | llama.cpp Q4, 0.5B | 1.0 | **19** | 0 | 1 |
| BF16 | llama.cpp BF16, 0.5B | 1.1 | 0 | 15 | 20 |
| BF16 | llama.cpp BF16, 0.5B | 1.0 | 3 | 0 | 17 |
| BF16 | llama.cpp Q8, 0.5B | 1.0 | 1 | 0 | 19 |
| Q8 | llama.cpp BF16, 0.5B | 1.0 | 6 | 9 | 14 |
| Q8 | llama.cpp Q4, 0.5B | 1.0 | 0 | 20 | 20 |
| Q8 | llama.cpp Q8, 1.5B | 1.0 | 0 | 20 | 20 |

- With the same weights and repeat penalty 1.0, 37 of 40 receipts pass
  every check.
- At penalty 1.1, almost all fail. The probable cause is that the two
  programs apply the penalty differently. This was not isolated.
- The one Q8 failure at penalty 1.0 is llama.cpp's `ignore_eos`: it forbids
  the end token. Fornace does not.
- A different model (1.5B) fails for 20 of 20. So the checks find a
  different model or different settings. They do not find a different
  program with the same model and settings.
- The socket check found nothing, because the tokens came from a child
  process over a pipe.

## 5. The trace and the spot check

The program records the residual stream after each layer and the output of
the last norm. It commits to blocks of 16 positions with a Merkle tree for
each stage, and the receipt has the root. The spot check selects random
(stage, position) pairs and computes that layer again from the committed
input. An honest trace gives an error of 0.

Detection rate (%), 20 prompts × 50 random seeds, Q8, against the number of
pairs:

| Cheat | 1 | 5 | 20 | 100 |
|---|---:|---:|---:|---:|
| Q4 trace and tokens, claimed Q8 | 97.5 | 100 | 100 | 100 |
| One layer skipped (trace and tokens) | 3.1 | 17.8 | 54.8 | 98.1 |
| True Q8 trace over tokens from the 1.5B | 1.7 | 8.5 | 27.7 | 78.8 |
| True Q8 trace over tokens from the Q4 model | 1.6 | 7.1 | 27.0 | 75.6 |
| One row of one stage changed by 1 % | 0.4 | 1.6 | 7.3 | 38.2 |
| Honest trace | 0 | 0 | 0 | 0 |

A true trace over tokens that the model would choose, such as the llama.cpp
tokens of section 4, passes. The spot check does not show where a trace was
made.

## 6. What does a zero-knowledge proof cost?

A proof does not need a trusted signer. It proves the integer reference of
the 2 December result, which chose the Metal token at 10,240 of 10,240
positions.

Remainder_CE proved one integer matmul `Z = Q · X` of the size of each
projection of one layer. `Q` holds the int8 weights, and `X` the
activations, random, in the measured ranges. The zero-knowledge path
(Hyrax) commits to `X`, so the verifier does not see it. The weights are
committed once, before the proofs. Sizes are padded to a power of two.
Medians of 3 runs:

| Matmul (padded) | Positions | Prove | Verify | Proof | Peak memory |
|---|---:|---:|---:|---:|---:|
| q_proj, o_proj: 896 × 896 (1024 × 1024) | 1 | 0.20 s | 0.16 s | 73 KB | 0.35 GB |
| q_proj, o_proj: 896 × 896 (1024 × 1024) | 16 | 0.83 s | 0.25 s | 80 KB | 0.36 GB |
| gate_proj, up_proj: 4864 × 896 (8192 × 1024) | 1 | 0.87 s | 0.56 s | 204 KB | 2.8 GB |
| gate_proj, up_proj: 4864 × 896 (8192 × 1024) | 16 | 3.7 s | 1.2 s | 211 KB | 2.8 GB |
| down_proj: 896 × 4864 (1024 × 8192) | 16 | 4.5 s | 0.68 s | 227 KB | 2.8 GB |
| gate_proj with the Q8_0 block scales | 16 | 6.5 s | 2.6 s | 219 KB | 5.2 GB |

- **The commitment to the weights** takes 14 s (1024 × 1024) and 73 s
  (8192 × 1024), once for each matrix.
- **Public weights cost more.** Without a commitment, gate_proj takes 46.6 s
  to prove and 44.4 s to verify, for 16 positions.
- **The tampering checks.** A changed output, a changed weight, and a proof
  for another input were rejected. This does not show that the prover is
  sound. Its README says that it is not for production use.
- **What the proof leaves out.** The rounding of the output, range checks, a
  proof that the committed weights are those of the model file, and all
  operations that are not a matmul.

**The extrapolation to a full answer** (*calc*, from the table; not
measured):

| Part | Estimate |
|---|---|
| The 7 matmuls of one layer, 16 positions | 15.3 s or less |
| The same, with the block scales (×1.74) | about 27 s |
| 24 layers, 385 positions (25 blocks of 16) | 2.6 h, or 4.4 h with the scales |
| `lm_head` (151,936 × 896), 256 output positions | 32 min, or 56 min with the scales |
| Commitment to all weights, once | about 96 min |
| Peak memory of `lm_head` in one proof | about 91 GB. This Mac has 24 GB, so `lm_head` must be split |

The estimate leaves out attention, RMSNorm, SiLU, RoPE, the range checks,
the link of each layer to the next, and the sampler. These can cost more
than the matmuls.

**What a proof shows.** Someone computed the integer reference on these
weights and this input. It can hide the input. It does not show where.

## 7. The claims

| Claim | Supported? | Shown by |
|---|---|---|
| The output was not changed after it was signed | Yes, if the verifier has the receipt and the output | Sections 1, 2 |
| This receipt came from the holder of this key | Yes. The verifier must trust the key from the first contact: macOS has no public API that proves a key is in the Secure Enclave | Section 4 |
| This Mac ran the model | No. A changed program can sign for a different process | Section 4 |
| This program made the output | No. The engine hash is a claim by the program | Sections 3, 4 |
| This model made this output | Only as consistency, for a verifier with the weights. Finds a different model or settings, not another program with the same ones | Section 4 |
| This model computed this output | Only with a full proof, which was not built. One matmul: 3.7 s. A whole answer: hours, with parts left out | Section 6 |
| The trace is of this model over these tokens | With a probability: 75 to 100 % at 100 pairs, except the changed row (38 %) | Section 5 |
| No data left this Mac | No. The socket check is a statement by the program, and it misses a child process | Section 4 |
| The verifier did not see the prompt | Only with a full proof | Section 6 |

**A TEE on the device.** The Secure Enclave cannot run a model. A future
NPU that runs a model and attests its program could change the "this Mac
ran the model" row. This result does not test one.

## What the plan predicted, and what was measured

| Prediction | Measured | Holds? |
|---|---|---|
| Model hash 0.5 to 1 s (0.5B BF16), 4 to 8 s (7B Q8) | 0.42 s; 3.7 s | No, less |
| A Secure Enclave signature 5 to 50 ms | 13 ms first; 4.5 to 4.7 ms alone | Yes |
| A receipt is less than 1 KB | 994 to 1,007 B | Nearly |
| Two clean builds do not have the same bytes | Equal with one home path; equal with the release script | Partly |
| The attack needs fewer than 50 lines and less than one hour | 17 added, 4 removed; less than one hour | Yes |
| The token check costs less than 10 % of generation | 19 to 38 % | No |
| 20 spot checks find a skipped layer in about 60 % | 54.8 % | Nearly |
| A proof of one layer for one position takes minutes | The 7 matmuls: about 3.5 s (*calc*). Other operations not measured | No, seconds |
| Only the token check finds the attack, and only with a different model or settings | With the same weights and penalty 1.0: token check 1 of 40, re-run 3 of 40 | Yes, mostly |

## Cause and workaround

**Why 37 of 40 pass.** llama.cpp with the same weights and settings makes
the same tokens. A verifier with only the weights cannot see which program
made them. The program cannot show its own code to the enclave, because the
enclave has no attestation of a process.

**Workarounds.** The reproducible build lets a verifier compare the
program, if the program is honest. The socket check raises the cost of a
lie. The trace adds a check that a wrong trace fails. None of these makes
the receipt of a changed program fail. A proof does, at a cost of hours.

## What it means if you run models on your own hardware

A signed receipt from a Mac shows two things: the output did not change
after it was signed, and it is consistent with a named model. It does not
show which program or machine made it. Treat it as a record that the sender
signed, not as a proof of what ran. To show the model, give the verifier the
weights and the token check. To show what was computed without a trusted
signer, you need a proof: seconds for one matmul today, and hours for a
whole answer. No receipt or proof on a Mac shows the place.

## What this does not prove

- One Mac, one model family, one prover. A second Mac was not tested.
- The prover is not audited. Its tampering checks do not show soundness.
- The extrapolation is a calculation from one matmul. It leaves out all
  operations that are not a matmul.
- The attack code is not published. A reader can check the attack table
  against the recorded receipts, but cannot repeat it from this repository.

## Reproduce

Commit `911cdaa`, built with `scripts/build-release.sh` (needs `rustc
1.98.1`). `fornace-receipt key > KEYS`, then `generate` and `verify` with
the arguments in `bench/runs/receipt/2026-11-30-911cdaa-cost.txt`. Expected:
the 24 receipts of the costs pass (BF16 token check "weak"). Files:
`2026-11-30-911cdaa-cost-*`, `-verify.jsonl`, `-spot.*`, and `-attack.*`.
The proof: `prove/remainder-matmul/README.md`, at `fdcb039`.
