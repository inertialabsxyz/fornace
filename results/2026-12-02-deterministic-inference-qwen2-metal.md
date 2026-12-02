# Q8 and Q4 Qwen2.5-0.5B on Metal give the same greedy tokens at batch 1 and 4 and with both attention kernels, and an integer version of the model chooses the same token at 10,240 of 10,240 positions

## Why it matters

A signature shows who signed an output. It does not show what ran. To
check what ran, a verifier must compute the output again: a re-run, a
check of each token, or a proof. Each one gives the same tokens only if the
model gives the same tokens from a different computation. On a GPU, a change
of batch size or kernel changes the float values. This result measures when
the tokens stay the same.

## What was measured and how

| Item | Value |
|---|---|
| Machine | Apple M4 Pro, 24 GB unified memory, macOS 27.2.1, on a charger |
| Engine | Fornace at `911cdaa`, Candle `e8540dbb`, Metal, KV cache `prealloc` |
| Model | Qwen2.5-0.5B-Instruct: `bf16`, `q8` (Q8_0), `q4` (Q4_0) |
| Settings | 18: three weight types; greedy, or temperature 0.8 with seed 42; naive or fused attention; batch 1 or 4 (greedy only) |
| Output | 256 tokens, repeat penalty 1.1 |
| Prompts | 20 in `bench/prompts/receipt/`, and 20 more in `bench/prompts/receipt-2/` for BF16 |
| Integer reference | `crates/fornace-prove` at `096d58a` |
| Data | `bench/runs/receipt/2026-11-30-911cdaa-matrix.*`, `-bf16*`, and `2026-12-02-096d58a-agreement.*` |

Three checks:

- **The re-run.** A new process generates again with the same settings and
  compares the tokens.
- **The token check.** One forward pass over the prompt and the output. At
  each position, the engine's own sampler chooses a token. A different token
  within a small margin is a near tie. A BF16 check is "weak" up to 2 %
  failures. The tolerances were fixed before the runs.
- **The integer reference.** The model with integers only: the Q8_0
  weights, activations with 16 fraction bits, exact rounding, and tables for
  softmax and SiLU. The rules are at the top of
  `crates/fornace-prove/src/model.rs`. It runs on the CPU, one forward pass
  over the prompt and the Metal output, and chooses a token at each output
  position.

## 1. The same settings give the same tokens

All 360 generations of the first set are equal to their warm-up. All 480
re-runs give the same tokens. The BF16 set adds 120 generations and 160
re-runs, all equal. This is true for all three weight types.

## 2. A different batch or kernel changes BF16, not Q8 or Q4

Prompts (of 20) with the same output in both settings:

| Comparison | BF16 | Q8 | Q4 |
|---|---:|---:|---:|
| Naive and fused attention, greedy | 1 | 20 | 20 |
| Batch 1 and batch 4, greedy, naive | 1 | 20 | 20 |
| Batch 1 and batch 4, greedy, fused | 4 | 20 | 20 |
| Naive and fused attention, seeded | 0 | 19 | 15 |

So a re-run of a BF16 output needs the exact batch size and kernel. A
greedy Q8 or Q4 output does not.

## 3. The token check

| | Positions | Sampler's choice | Near ties | Failures | Result |
|---|---:|---:|---:|---:|---|
| Q8 and Q4, greedy | 61,440 | 100 % | 0 | 0 | pass |
| Q8, seeded | 10,240 | 97.4 % | 269 | 0 | pass |
| Q4, seeded | 10,240 | 99.9 % | 15 | 0 | pass |
| BF16, both sets | 81,920 | | | 15 | weak |

- At greedy Q8 and Q4, the forward pass gives the decode token at every
  position, with no near tie.
- The BF16 check does not separate BF16 from Q8. A Q8 output with a BF16
  claim is also "weak", for 20 of 20 greedy and 20 of 20 seeded.
- The BF16 check finds a wrong model or a wrong prompt in 20 of 20. It finds
  one changed token in only 8 of 20 (greedy) and 9 of 20 (seeded)
  (`2026-11-30-911cdaa-false-outputs.txt`).

## 4. The integer reference chooses the Metal token

Q8_0, greedy, 256 tokens:

| Prompts | Positions with the Metal token | Prompts with a difference |
|---|---:|---:|
| `bench/prompts/receipt/` (20) | 5,120 of 5,120 | 0 |
| `bench/prompts/receipt-2/` (20) | 5,120 of 5,120 | 0 |
| Control: a BF16 Metal output | 5,015 of 5,120 | 19 |

- **The values are not the same.** The residual stream of the reference
  differs from Metal by up to 1.1e-3 (relative L2). The tokens are the same.
- **The closest position.** The two largest logits of the reference were
  0.00046 apart, and the reference still chose the Metal token.
- **The control finds a difference.** BF16 weights give 105 different
  positions, the first at positions 2 to 78.
- **Against an exact float layer.** From the same input, each integer layer
  differs from an `f64` layer by 1.9e-6 to 2.3e-4 (relative L2).
- **Cost.** About 4.5 s for one prompt of about 385 positions, on 14 CPU
  cores.

A proof system works with integers. So this reference is what a proof can
prove, and it agrees with the tokens that the user got.

## Cause and workaround

The cause of the batch and kernel invariance of Q8 and Q4 was not isolated.

Workaround: for an output that someone must check, use Q8 or Q4 and greedy
sampling, and record every setting. For BF16, record the batch size and the
attention kernel, and re-run with both.

## What it means if you run models on your own hardware

If you use quantized weights, a third party with the same weights can check
your output. A re-run gives the same tokens. A token check costs one
forward pass. An integer model, which a proof can cover, chose the same
tokens in every measured position. BF16 is less safe: its output changes
with the batch size and the kernel, and its token check is weak.

## What this does not prove

- One Mac, one chip, one macOS version. A second Mac was not tested.
- One model, 40 prompts, 256 tokens. A near tie can go the other way. 10,240
  positions with no difference do not show that the reference always agrees.
- Batch 4 was tested for greedy only.
- The integer reference is not a proof. The proof and its cost are in the
  next result.

## Reproduce

Commit `911cdaa`, built with `scripts/build-release.sh`. The commands are in
`bench/runs/receipt/2026-11-30-85b92b9-matrix.txt`, run with the `911cdaa`
binary. Expected: all 640 re-runs "same", 320 Q8 and Q4 checks "pass", 320
BF16 checks "weak" (`2026-11-30-911cdaa-matrix.txt`).

The integer reference: `cargo build --release -p fornace-prove --features
metal` at `096d58a`, then the three commands in
`bench/runs/receipt/2026-12-02-096d58a-agreement.txt`. Expected: 5,120 of
5,120, 5,120 of 5,120, and 5,015 of 5,120.
