# A signed receipt for a local model says the Mac signed it, not that the model ran there: 37 of 40 receipts for llama.cpp tokens (Q8 and Q4, repeat penalty 1.0) pass every check, and a zero-knowledge proof of one matmul of the model takes 3.7 s

## Why it matters

A user who runs a model on a Mac can want to show a third party which model
made an output. A receipt, signed by a key in the secure hardware of the
Mac, looks like the answer. It names the model files, the program, the
settings, the prompt, and the output. But the secure hardware signs what the
program gives it. This result measures what a verifier can check on such a
receipt, what each check costs, and how easy it is to get a valid receipt
for tokens that another program made.

**This is evidence, not proof.** The verifier checks that the claims agree
with each other, and that the output is consistent with a model. It does not
show that the named program ran, or that the model ran on this Mac.

## What was measured and how

| Item | Value |
|---|---|
| Machine | Apple M4 Pro, 24 GB unified memory, macOS 27.2.1, on a charger |
| Engine | fornace-receipt at `911cdaa`, Candle `e8540dbb`, Metal, KV cache `prealloc`, fused attention where not stated |
| Model | Qwen2.5-0.5B-Instruct: `bf16`, `q8` (Q8_0), `q4` (Q4_0). Qwen2.5-7B-Instruct Q8_0 for costs |
| Receipt | COSE_Sign1 (CBOR) with ES256. Key: Apple Secure Enclave. Format: `crates/fornace-receipt/FORMAT.md`, version 3 |
| Verifier | 11 checks. Each can pass, fail, be weak, or be "not checked" |
| Output | 256 tokens for the costs and the matrix, and 128 for the attack. Greedy, or temperature 0.8 with seed 42 |
| Prompts | Costs: `bench/prompts/alice-128.txt`. Matrix and attack: 20 prompts in `bench/prompts/receipt/`, and 20 in `receipt-2/` for BF16 |
| Data | `bench/runs/receipt/2026-11-30-911cdaa-*` (tables, one line for each verification) |
| Integer reference | `crates/fornace-prove` at `096d58a`: Q8_0 weights, 16 fraction bits, exact rounding, tables for softmax and SiLU |
| Prover | Remainder_CE `5687fe7f` (GKR, with Hyrax for zero-knowledge), CPU, `prove/remainder-matmul` at `fdcb039` |

A token check runs the prompt and the claimed output through the model in one
forward pass, and compares each token with the choice of the sampler. A near
tie within a tolerance counts as consistent. The tolerances were fixed before
the matrix, and BF16 has one rule of its own (below).

## 1. What does a receipt cost?

Medians of 3 runs. 256 tokens, a 129-token prompt, with the trace. The
signature is the first of the process. The model hash is SHA-256 of the model
files at load.

| | 0.5B BF16 | 0.5B Q8 | 0.5B Q4 | 7B Q8 |
|---|---:|---:|---:|---:|
| Generation (greedy) | 1,596 ms | 1,149 ms | 884 ms | 8,784 ms |
| Model hash | 422 ms | 225 ms | 121 ms | 3,655 ms |
| Model hash as part of generation | 26 % | 20 % | 14 % | 42 % |
| Request hash, response hash, engine hash | 0.02, 0.0, 4.6 ms | same | same | same |
| Signature (first in the process) | 13.3 ms | 13.2 ms | 12.1 ms | 13.6 ms |
| Trace prefill | 604 ms | 485 ms | 397 ms | 1,870 ms |
| Trace prefill as part of generation | 38 % | 42 % | 45 % | 21 % |
| Trace commitment (Merkle) | 14 ms | 14 ms | 14 ms | 66 ms |
| Receipt size | 997 B | 994 B | 994 B | 999 B |
| Trace file | 35.9 MB | 35.9 MB | 35.9 MB | 165.6 MB |

- The seeded runs are near these: 1,639, 1,200, 933, and 8,884 ms. The size
  of a receipt with a trace is 994 to 1,007 bytes.
- Alone, 100 signatures take a median of 4.5 to 4.7 ms. The first signature
  in a process is 13 ms, so a process with one receipt pays 13 ms.
- The model hash is more than 10 % of a generation. So the program hashes
  once at load and keeps the hash with the file size and the change time.
  The receipt then trusts the file system between the hash and the read.

## 2. What does the verifier check, and how long does it take?

Medians of 3 verifications, the same runs, greedy:

| Check | 0.5B BF16 | 0.5B Q8 | 0.5B Q4 | 7B Q8 |
|---|---:|---:|---:|---:|
| Signature | 0.2 ms | 0.2 ms | 0.2 ms | 0.2 ms |
| Request hash | 0.4 ms | 0.4 ms | 0.4 ms | 0.3 ms |
| Model manifest (hash of the files) | 422 ms | 225 ms | 121 ms | 3,561 ms |
| Engine hash | 4.5 ms | 4.5 ms | 4.5 ms | 4.5 ms |
| Token check | 560 ms | 418 ms | 332 ms | 1,708 ms |
| Spot check, 100 pairs | 379 ms | 336 ms | 325 ms | 2,207 ms |
| Re-run (generate again) | 1,596 ms | 1,152 ms | 883 ms | 8,785 ms |

- The token check is 35 % (BF16), 36 % (Q8), 38 % (Q4) and 19 % (7B) of the
  generation time.
- One spot pair takes a median of 2.4 to 2.9 ms on the 0.5B and 21 ms on the
  7B. It reads 0.69 to 0.81 MB, or 2.99 MB on the 7B.

## 3. Does the token check tie the output to the model?

**On true receipts it does, for Q8 and Q4.** Over 640 verifications of true
receipts (20 prompts, 18 settings, then 20 other prompts for BF16), all 320 Q8
and Q4 checks pass, and no check fails. Q8 and Q4 greedy agree with the
sampler at 100 % of 61,440 positions, with no near tie. Their seeded runs have
near ties (Q4 15, Q8 269) and no failure.

**BF16 is not separated from Q8.** Of 160 BF16 receipts with the matrix
prompts and 160 with the second prompts, all are "weak". The failures are 9
of 40,960 positions, and 6 of 40,960. A BF16 check FAILS above 2 % failures.
It is "weak" up to that. A Q8 output with a BF16 claim also gives "weak":
20 of 20 greedy and 20 of 20 seeded.

**What a BF16 check can find.** The sources below were not BF16. A BF16 check
on 256 tokens FAILS above 5 failures:

| Source of the tokens (BF16 claim) | Greedy | Seeded |
|---|---:|---:|
| True BF16 | 0 of 20 | 0 of 20 |
| Q8 of the same model | 0 of 20 | 0 of 20 |
| One random token in a true output | 8 of 20 | 9 of 20 |
| Five random tokens | 20 of 20 | 20 of 20 |
| Q4 of the same model | 20 of 20 | 20 of 20 |
| BF16 output of another prompt | 20 of 20 | 20 of 20 |
| Text of another prompt (not from a model) | 20 of 20 | 20 of 20 |
| Random token IDs | 20 of 20 | 20 of 20 |

So the BF16 check finds a wrong model or a wrong prompt. It does not find a
BF16 output with one changed token in 12 of 20 (greedy) and 11 of 20 (seeded).
The Q8 and Q4 checks have stricter tolerances, and this table does not test
them.

## 4. Is a generation deterministic?

Yes, on one Mac. In the matrix of 20 prompts and 18 settings, 360 of 360
generations equal their warm-up, and all 480 verifications re-run to the same
tokens. The second BF16 set adds 120 generations and 160 re-runs, all equal.
The sets have Q8, Q4, and BF16, greedy and seeded, naive and fused attention,
and batch 1 and 4 for greedy (batch 4 rows are equal, and verified in rows 0
and 3).

- **The settings do not all give the same output.** Naive and fused attention
  give the same greedy output on 1 of 20 prompts in BF16, and on 20 of 20 in
  Q8 and Q4. Batch 1 and batch 4 give the same output on 1 of 20 (naive BF16)
  and 4 of 20 (fused BF16), and 20 of 20 in Q8 and Q4. For seeded sampling,
  naive and fused agree on 0 (BF16), 19 (Q8), and 15 (Q4) of 20.
- A receipt names its settings. A re-run must use them.
- Not tested: a second Mac, another macOS version, another chip.

## 5. Is the build reproducible?

Yes, with a release script, on one Mac. With the default flags, builds in two
directories with one Cargo home and one toolchain path are equal. They are
not equal with another Cargo home, toolchain path, or `HOME`, or with a
target directory in use that has C objects from an older SDK.
`--remap-path-prefix` removes the paths, but the Rust toolchain path still
moves the UUID (48 bytes, with its signature hash). `-Wl,-S` removes that
(`2026-11-30-08ebd10-build.txt`). With the script, 3 builds of `27715d7` are
equal: the repository, the repository with other compiler flags in the
environment, and another directory with other homes
(`2026-11-30-27715d7-release-build.txt`). The script stops with another Rust
version. Not tested: a second machine, user, or Xcode.

## 6. How easy is it to get a valid receipt for tokens from elsewhere?

Easy. A changed copy of the program took its tokens from another process, and
asked the Secure Enclave to sign a receipt that names the honest program and
model. The change is 17 added lines and 4 removed, with a 6-line script that
reads tokens from llama.cpp. From the start of the
work to the first receipt took 127 s. A coding agent wrote the change, so this is its time, not the time of a person. That receipt passed the 8
other checks, and failed the token check and the
re-run. The claim and llama.cpp both had repeat penalty 1.1. The receipts that pass every check came after a change of the
penalty to 1.0, and the time of that change was not measured. The code is not published. The key was a new enclave key that
the honest program can also make. The receipt is signed by the enclave: it
shows who signed, and not which program ran.

Of 320 receipts (16 cases of 20 prompts), 40 are controls with tokens from
another Fornace process. All 320 pass the signature,
key, engine hash, socket, model, request hash, response hash, and end checks.
Only the token check and the re-run can find them. Claims use the same
settings as the real program, except the repeat penalty, which the table
shows. "Pass" means that no check fails. The table has
12 of the 16 cases. The others are in the attack table file.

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

- Q8 and Q4 tokens from llama.cpp with the same weights and the same repeat
  penalty pass every check for 37 of 40 receipts. At penalty 1.1, almost all fail. The probable
  cause is that the two programs apply the penalty differently. This was not
  isolated.
- The one failure of the Q8 cell at penalty 1.0 is llama.cpp's `ignore_eos`:
  it forbids the end token. The program here does not.
- A different model (1.5B) fails for 20 of 20. So the check finds a different
  model or different settings, and not a different program with the same ones.
- The socket check found none, because the tokens came from a child process
  over a pipe. A changed program
  could also write a false count (not tested).

## 7. The trace and the spot check

The program can record the residual stream after each layer and the output of
the last norm, for a forward pass of the prompt and the output. It commits to
blocks of 16 positions with a Merkle tree for each stage, and the receipt has
the root. The spot check selects random (stage, position) pairs. It computes
that layer again from the committed input and compares the whole block. An
honest trace gives an error of 0.

Detection rate (%), 20 prompts × 50 random seeds, Q8, against the number of
pairs. The "one layer skipped" cheat makes its own tokens without one layer:

| Cheat | 1 | 5 | 20 | 100 |
|---|---:|---:|---:|---:|
| Q4 trace and tokens, claimed Q8 | 97.5 | 100 | 100 | 100 |
| One layer skipped (trace and tokens) | 3.1 | 17.8 | 54.8 | 98.1 |
| True Q8 trace over tokens from the 1.5B | 1.7 | 8.5 | 27.7 | 78.8 |
| True Q8 trace over tokens from the Q4 model | 1.6 | 7.1 | 27.0 | 75.6 |
| One row of one stage changed by 1 % | 0.4 | 1.6 | 7.3 | 38.2 |
| Honest trace | 0 | 0 | 0 | 0 |

- A trace of the other model's tokens is found only by the token rows. If an
  attacker computes the true trace over tokens that the model would choose, such as
  the llama.cpp tokens of section 6, the spot check cannot find it. The spot check does not show where a trace was made.
- The trace is 93 KB for each position (26 stages × 896 values × 4 bytes), and
  35.9 MB for 385 positions. The spot check costs 0.34 to 0.38 s for 100 pairs
  on the 0.5B, and 2.2 s on the 7B.

## 8. Does an integer version of the model give the same tokens?

A proof system works with integers, not floats. So a proof is of an
**integer reference**: a definition of the forward pass with exact rules. It
uses the Q8_0 weights, which are already 8-bit integers with a scale for each
block of 32. Each activation is an integer with 16 fraction bits. Each
division rounds to the nearest integer. Softmax and SiLU use tables of 20,481
and 32,769 entries. RoPE uses a table of `cos` and `sin`. The rules are at the
top of `crates/fornace-prove/src/model.rs`. A proof of this reference is not a
proof of the Metal run. This section measures how far apart they are.

The reference runs on the CPU, one forward pass over the prompt and the Metal
output. At each output position it chooses a token, with the repeat penalty,
and the Metal output before it as the context. Q8_0, greedy, 256 tokens:

| Prompts | Positions with the Metal token | Prompts with a difference |
|---|---:|---:|
| `bench/prompts/receipt/` (20) | 5,120 of 5,120 | 0 |
| `bench/prompts/receipt-2/` (20) | 5,120 of 5,120 | 0 |
| Control: a BF16 Metal output, against the Q8_0 reference | 5,015 of 5,120 | 19 |

- **The two do not compute the same values.** The residual stream of the
  reference differs from the Metal values by up to 1.1e-3 (relative L2). At
  the closest position, the two largest logits of the reference were 0.00046
  apart, and the reference still chose the Metal token.
- **The control shows that the method finds a difference.** BF16 weights
  give 105 different positions, with the first at positions 2 to 78.
- **Against an exact float layer.** For each layer, from the same input, the
  reference differs from an `f64` layer with the same weights by 1.9e-6 to
  2.3e-4 (relative L2). The bound of the test is 1e-3.
- **Ranges.** The largest values are about ±1,769 in the residual stream,
  ±1,913 at a matmul input, and ±223 in q, k, and v. A proof needs range
  checks for these.
- **Cost.** The reference takes about 4.5 s for one prompt of about 385
  positions, on 14 CPU cores.
- 40 prompts with no difference do not show that the reference always agrees.
  A near tie can go the other way.

## 9. What does a zero-knowledge proof cost?

Remainder_CE proved one integer matmul `Z = Q · X` of the size of each
projection of one layer. `Q` holds the int8 weights, and `X` the activations.
The weights and the inputs are random, in the ranges above. The
zero-knowledge path (Hyrax) commits to `X`, so the verifier does not see it.
The weights are committed once, before the proofs. Remainder needs
power-of-two sizes, so 4,864 becomes 8,192 and 896 becomes 1,024. Medians of 3
runs:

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
- **Public weights cost more.** If the verifier gets the weights in place of
  a commitment, gate_proj takes 46.6 s to prove and 44.4 s to verify, for 16
  positions. Most of that time is the hash of the weights into the
  transcript.
- **The tampering checks.** A changed output, a changed weight, and a proof
  for another input were rejected. The honest proofs were accepted. This does
  not show that the prover is sound. Its README says that it is not for
  production use.
- **What the proof leaves out.** The rounding of the output, a range check of
  the weights and of `X`, a proof that the committed weights are those of the
  model file, and all operations that are not a matmul.

**The extrapolation to a full answer** (*calc*, from the table; not measured):

| Part | Estimate |
|---|---|
| The 7 matmuls of one layer, 16 positions | 15.3 s or less (k_proj and v_proj taken as the 896 × 896 time) |
| The same, with the block scales (×1.74, as measured on gate_proj) | about 27 s |
| 24 layers, 385 positions (25 blocks of 16) | 2.6 h, or 4.4 h with the scales |
| `lm_head` (151,936 × 896): 32 parts of the gate_proj size, 256 output positions | 32 min, or 56 min with the scales |
| Commitment to all weights, once | about 96 min (from the 73 s, as if linear) |
| Peak memory of `lm_head` in one proof | about 91 GB, as if linear. This Mac has 24 GB, so `lm_head` must be split |

The estimate leaves out the attention (the scores, the softmax table, and the
sum over the values), RMSNorm with its square root, SiLU, RoPE, the rounding
and range check of each value, the link of each layer to the next, and the
sampler. These can cost more than the matmuls. The estimate also assumes
separate proofs of 16 positions. A proof of more positions at once was not
measured. A published system proves the whole Qwen2-0.5B in 2.71 s on 32
server cores, under its own integer rules and with no zero-knowledge (Jolt
Atlas; not checked here).

**What the proof shows, and what not.** A proof shows that someone computed
the integer reference on these weights and this input. It does not show where,
and it does not show the Metal run: section 8 gives that difference. It can
hide the input from the verifier.

## 10. The claims

| Claim | Supported? | Shown by |
|---|---|---|
| The output was not changed after it was signed | Yes, if the verifier has the receipt and the output: the response hash and the signature fail on any change | Sections 1, 2 |
| This receipt came from the holder of this key | Yes. The verifier must trust the key from the first contact: macOS has no public API that proves a key is in the Secure Enclave | Sections 1, 6 |
| This Mac (this chip) ran the model | No. The key is in hardware, and the program is not. A changed program can sign for a different process | Section 6 |
| This program made the output | No. The engine hash is a claim by the program. It finds an honest build that differs, not a changed program | Sections 5, 6 |
| This model made this output | Only as consistency, for a verifier with the weights. Finds a different model or settings. Does not find the same model in another program. Weak for BF16 | Sections 3, 6 |
| This model computed this output | Only with a full proof of the integer reference, which was not built. One matmul: 3.7 s. The estimate for a whole answer is hours, with parts left out. The reference agreed with Metal at 10,240 of 10,240 positions | Sections 8, 9 |
| The trace is of this model over these tokens | With a probability: 75 to 100 % at 100 pairs for the cheats above, except the changed row (38 %) | Section 7 |
| No data left this Mac | No. The socket check is a statement by the program about itself, and it misses a child process | Section 6 |
| The run repeats | Yes on this Mac with the receipt's settings | Section 4 |
| The verifier did not see the prompt | Only with a full proof. The zero-knowledge matmul proof hides its input. A full proof was not built | Section 9 |

**A TEE on the device.** Apple's Secure Enclave cannot run a model. If a future
NPU can run one and attest its program, an attestation of the key and the program
together could replace the last line of the "this Mac ran the model" row. This
result does not test one.

## What the plan predicted, and what was measured

| Prediction | Measured | Holds? |
|---|---|---|
| Model hash 0.5 to 1 s (0.5B BF16), 4 to 8 s (7B Q8) | 0.42 s (0.5B BF16); 3.7 s (7B) | No, less |
| A Secure Enclave signature 5 to 50 ms | 13 ms first in the process; 4.5 to 4.7 ms alone | Yes, at the low end |
| A receipt is less than 1 KB | 994 to 1,007 B | Nearly: 1,007 B is more than 1,000 B (and less than 1,024) |
| Greedy Q8 and Q4 at batch 1 are 100 % repeatable | 100 % (all 320 Q8 and Q4 re-runs, batch 1 and 4) | Yes |
| Batch 4 differs from batch 1 for some prompts | BF16: 16 to 19 of 20 differ. Q8 and Q4: 0 of 20 | Yes, for BF16 only |
| Two clean builds do not have the same bytes | Default flags: equal in two directories, not equal with other home paths. Release script: equal | Partly |
| The attack needs fewer than 50 lines and less than one hour | 17 added, 4 removed; 127 s to a receipt that passes all but the token check and the re-run. The time to a receipt that passes every check was not measured | Yes for the lines; the time only in part |
| The Q4 honest token check finds 100 % top choice or near ties | 20 of 20 receipts, 100 % | Yes |
| The token check costs less than 10 % of generation | 19 % (7B), 35 to 38 % (0.5B) | No |
| A 512-token trace is about 88 MB | 47.7 MB (*calc*: 26 stages × 3,584 B × 512). 35.9 MB for 385 positions, measured | No, less: one boundary for each layer, not two |
| 20 spot checks find a skipped layer in about 60 % | 54.8 % (54.4 % *calc*) | Nearly |
| The integer reference agrees for more than 95 % of tokens, and the differences are at near ties | 100 % (10,240 of 10,240), no difference | Yes |
| A proof of one layer for one position takes minutes | The 7 matmuls of one layer, 1 position: about 3.5 s (*calc*, from the measured matmuls). The other operations were not measured | No, seconds for the matmuls |
| Only the token check finds the attack, and only with a different model or settings | With the same weights and penalty 1.0, the token check found 1 of 40, and the re-run 3 of 40 | Yes, mostly |

## Cause and workaround

**Why 37 of 40 pass.** llama.cpp with the same weights and the same settings
makes the same tokens. A verifier that has only the weights cannot see which
program made them. The one fix in the plan is a check of the tokens, and it
found the other models, and most of the other settings. The program cannot make the
enclave see its own code, because the enclave has no attestation of a
process.

**Workarounds in the receipt.** The reproducible build lets a verifier
compare the program, if the program is honest. The socket check raises the
cost of a lie. The trace adds a check that a wrong trace fails. None of these
makes a receipt of a changed program fail.

## What it means if you run models on your own hardware

A signed receipt from a Mac lets you show that the output was not changed
after it was signed, and that it is consistent with a named model. It does not
show which program or machine made it. Treat it as a record that the sender
signed, and not as a proof of what ran. If you need to show the model, send
the verifier the weights and the token check. If you need to show the place,
you need secure hardware that runs the model. The Secure Enclave cannot. A
zero-knowledge proof can show what was computed and hide the prompt. Today
it costs seconds for one matmul, and hours for a whole answer (an estimate
that leaves parts out), and it does not show the place either.

## Reproduce

Commit `911cdaa` (build with `scripts/build-release.sh`, needs `rustc 1.98.1`
(`48a229cea`)), the Qwen2.5-0.5B-Instruct weights (safetensors, Q8_0, Q4_0),
and the prompts in `bench/prompts/receipt/`.

`fornace-receipt key > KEYS`, then `generate` and `verify` with the arguments
in `bench/runs/receipt/2026-11-30-911cdaa-cost.txt`. Expected: the output hash
does not change from run to run, the 24 receipts of the costs pass (BF16 token
check "weak"), and 320 Q8 and Q4 matrix checks pass. Files: `2026-11-30-911cdaa-cost-*`,
`-verify.jsonl`, `-matrix.*`, `-bf16*`, `-false-outputs.txt`, `-spot.*`, and
`-attack.*`. The integer reference: `cargo build --release -p fornace-prove
--features metal`, then the three commands in
`bench/runs/receipt/2026-12-02-096d58a-agreement.txt`. The proof:
`prove/remainder-matmul/README.md`. The attack copies the program. The copies are not published, so
the attack table can be checked against the recorded receipts but not repeated
from this repository.
