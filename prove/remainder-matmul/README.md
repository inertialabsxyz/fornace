# remainder-matmul

This package measures the cost of a proof of one integer matmul with
Remainder_CE. The matmul is one matmul of one layer of Qwen2.5-0.5B with
Q8_0 weights.

## What the program proves

The statement is `Z = Q · X`.

- `Q` is an int8 matrix with shape rows × cols. These are the weights.
- `X` is an integer matrix with shape cols × n. These are the activations.
  The program uses random values in [-2^24, 2^24].
- `Z` is the integer product with shape rows × n.

The circuit has one matmul layer. The output layer checks `Q · X − Z = 0`.
All values are elements of the BN254 scalar field.

Remainder needs power-of-two dimensions. The program pads rows, cols and n
with zeros to the next power of two. For example, 4864 becomes 8192 and 896
becomes 1024. Each CSV line gives the padded size.

## Remainder version

- Repository: https://github.com/worldcoin/Remainder_CE
- Commit: `5687fe7f3a077c75c374422ef79f22e3860de9c1`
- `Cargo.toml` pins this commit as a git dependency. The program uses only
  the public API. It does not change Remainder.
- The program enables the `parallel` feature of the Remainder crates.

## Modes

`--zk on` uses the Hyrax path of Remainder. This path is zero-knowledge.

- `X` is in a committed input layer. Remainder commits to it with a Hyrax
  (Pedersen) commitment inside the proof. The verifier does not see `X`.
- `Z` is in a public input layer.
- `--weights public`: `Q` is in a public input layer.
- `--weights committed`: `Q` is in a committed input layer. The program makes
  the Hyrax commitment to `Q` before the proof (a pre-commitment). The
  verifier gets this commitment, and the proof must agree with it. The time
  to make this commitment is in the column `weight_commit_ms`. It is not in
  `prove_ms`, because the weights do not change between proofs.

`--zk off` uses the plain GKR path of Remainder. This path is not
zero-knowledge.

- `X` is in a committed input layer. Remainder commits to it with Ligero.
- `Q` and `Z` are in public input layers.

## Block scales (`--scales`)

With `--scales`, the statement is `y[r] = Σ_b s[r][b] · Z_b[r]`, where
`Z_b` is the dot product of block b (32 values along k), and
`s[r][b] = m[r][b] · 2^(e[r][b] − e_min)` is the integer form of the f16
scale. The program uses random `m` in [1024, 2047] and random
`e − e_min` in [0, 7]. The scales are a public input layer `S`. The circuit
expands `S` to one value for each weight with a data-parallel identity gate.
Then it multiplies `Q` by this value element by element, before the matmul.
The output `Z` in this mode is `y`.

## Commands

Build:

    cargo build --release

One timed run (prints one CSV line):

    ./target/release/remainder-matmul --rows 4864 --cols 896 --n 16 --zk on --weights public --header

Three timed runs, each in its own process, appended to `runs.csv`:

    ./run.sh 4864 896 16 on public 3

`run.sh` waits while a process that matches `fornace-prove|agreement` runs.
It records the 1-minute load before each run. It records the peak memory
from `/usr/bin/time -l`. It stops a run whose resident memory grows past
18 GB.

Soundness checks (prints one line for each check):

    ./target/release/remainder-matmul --rows 64 --cols 64 --n 1 --zk on --check
    ./target/release/remainder-matmul --rows 64 --cols 64 --n 1 --zk off --check

Parts of one proof, and the time to absorb `Q` into a transcript (untimed
helpers):

    ./target/release/remainder-matmul --rows 4864 --cols 896 --n 16 --weights committed --sizes
    ./target/release/remainder-matmul --rows 4864 --cols 896 --absorb-only

All timed runs in `runs.csv` come from `./queue.sh`.

## CSV columns

| Column | Meaning |
|---|---|
| `rows`, `cols`, `n` | The real size. |
| `padded_rows`, `padded_cols`, `padded_n` | The size in the circuit. |
| `zk` | `on` = Hyrax path, `off` = plain GKR path. |
| `weights` | `public` or `committed`. |
| `prove_ms` | Time of the call to `prove`. It includes the commitment to `X`, the absorption of the public inputs into the transcript, and the GKR layers. It does not include the build of the circuit or the copy of the input data. |
| `verify_ms` | Time of the call to the verifier. It includes the absorption of the public inputs into the transcript and the evaluation of their multilinear extensions. |
| `proof_bytes` | Size of the proof with `bincode`, without the public input values. The verifier has these values already. |
| `public_input_bytes` | Size of the public input values (`Q` if public, and `Z`) that Remainder puts in the proof. |
| `weight_commit_ms` | Time of the pre-commitment to `Q` (`--weights committed` only). |
| `peak_rss_bytes_inproc` | `getrusage` maximum resident set size, from the program. |
| `peak_rss_bytes_time_l` | Maximum resident set size from `/usr/bin/time -l`. |
| `load1_before` | 1-minute load average before the run. |
| `remainder_commit` | The Remainder commit. |
| `started_utc` | Start time of the run. |

## Results

Machine: Apple M4 Pro, 14 cores, 24 GB, macOS 27.2.1, rustc 1.98.1.
Release build. Data: `runs.csv`, made by `./queue.sh` on 2 December 2026.
Each cell gives the median of 3 runs and the range (min-max) in brackets.
"Q commit s" is the one-time pre-commitment to `Q`. It is not in "prove s".
"proof bytes" does not include the public input values. With
`--weights committed`, "proof bytes" includes the Hyrax commitment to `Q`
(131,080 bytes for 8192 x 1024), which the verifier holds already.

| rows x cols (padded) | n | zk | Q | scales | runs | prove s | verify s | proof bytes | public input bytes | Q commit s | peak RSS GB | load1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64x64 (64x64) | 1 | on | public | off | 3 | 0.045 (0.045-0.046) | 0.033 (0.033-0.033) | 4516 | 133328 | - | 0.01 (0.01-0.01) | 8.4-8.4 |
| 64x64 (64x64) | 1 | on | committed | off | 3 | 0.029 (0.029-0.029) | 0.021 (0.021-0.021) | 8295 | 2152 | 0.1 (0.1-0.1) | 0.01 (0.01-0.01) | 7.8-8.4 |
| 64x64 (64x64) | 1 | off | public | off | 3 | 0.045 (0.045-0.045) | 0.073 (0.073-0.073) | 99839 | 133120 | - | 0.01 (0.01-0.01) | 7.8-7.8 |
| 64x64 (64x64) | 16 | on | public | off | 3 | 0.091 (0.090-0.095) | 0.042 (0.042-0.043) | 6868 | 164048 | - | 0.01 (0.01-0.01) | 7.3-7.3 |
| 64x64 (64x64) | 16 | on | committed | off | 3 | 0.074 (0.073-0.079) | 0.030 (0.030-0.031) | 10647 | 32872 | 0.1 (0.1-0.1) | 0.01 (0.01-0.01) | 6.8-7.3 |
| 64x64 (64x64) | 16 | off | public | off | 3 | 0.087 (0.087-0.087) | 0.137 (0.136-0.138) | 268339 | 163840 | - | 0.01 (0.01-0.01) | 6.8-6.8 |
| 896x896 (1024x1024) | 1 | on | public | off | 3 | 5.567 (5.560-5.572) | 5.536 (5.515-5.538) | 7636 | 33587408 | - | 0.48 (0.48-0.48) | 5.3-6.7 |
| 896x896 (1024x1024) | 1 | on | committed | off | 3 | 0.197 (0.197-0.204) | 0.161 (0.161-0.162) | 72599 | 32872 | 14.5 (14.1-14.7) | 0.35 (0.35-0.35) | 4.5-5.2 |
| 896x896 (1024x1024) | 16 | on | public | off | 3 | 6.146 (6.116-6.172) | 5.567 (5.554-5.654) | 14596 | 34078928 | - | 0.50 (0.50-0.50) | 4.3-5.6 |
| 896x896 (1024x1024) | 16 | on | committed | off | 3 | 0.828 (0.828-0.836) | 0.254 (0.250-0.255) | 79559 | 524392 | 14.4 (14.0-14.5) | 0.36 (0.36-0.36) | 4.2-5.0 |
| 4864x896 (8192x1024) | 1 | on | public | off | 3 | 43.496 (42.621-43.650) | 43.061 (42.544-43.468) | 8344 | 268697808 | - | 3.64 (3.31-3.67) | 1.7-3.5 |
| 4864x896 (8192x1024) | 1 | on | committed | off | 3 | 0.868 (0.862-0.922) | 0.556 (0.553-0.564) | 204283 | 262248 | 72.1 (71.7-72.8) | 2.76 (2.76-2.76) | 1.7-2.0 |
| 4864x896 (8192x1024) | 1 | off | public | off | 3 | 42.846 (42.570-42.885) | 48.544 (48.478-48.670) | 269494 | 268697600 | - | 3.33 (3.05-4.04) | 2.2-3.5 |
| 4864x896 (8192x1024) | 16 | on | public | off | 3 | 46.604 (46.529-46.902) | 44.414 (44.239-44.418) | 15304 | 272629968 | - | 3.59 (3.30-3.67) | 2.2-2.6 |
| 4864x896 (8192x1024) | 16 | on | committed | off | 3 | 3.747 (3.736-3.774) | 1.216 (1.212-1.218) | 211243 | 4194408 | 73.1 (72.8-73.2) | 2.83 (2.77-2.84) | 2.1-2.9 |
| 4864x896 (8192x1024) | 16 | off | public | off | 3 | 45.433 (45.002-45.533) | 48.892 (47.758-49.589) | 903114 | 272629760 | - | 4.16 (4.16-4.16) | 2.2-2.9 |
| 896x4864 (1024x8192) | 1 | on | public | off | 3 | 43.388 (43.301-43.621) | 43.483 (43.313-43.491) | 12212 | 268468432 | - | 3.78 (3.64-3.78) | 1.9-2.4 |
| 896x4864 (1024x8192) | 1 | on | committed | off | 3 | 0.963 (0.946-1.005) | 0.542 (0.535-0.549) | 208151 | 32872 | 79.7 (79.7-80.4) | 2.76 (2.76-2.76) | 2.6-3.4 |
| 896x4864 (1024x8192) | 16 | on | public | off | 3 | 47.797 (47.653-48.206) | 44.196 (44.095-44.600) | 31460 | 268959952 | - | 3.67 (3.14-3.67) | 2.8-3.5 |
| 896x4864 (1024x8192) | 16 | on | committed | off | 3 | 4.505 (4.439-4.855) | 0.675 (0.674-0.699) | 227399 | 524392 | 81.3 (77.4-82.0) | 2.80 (2.80-2.80) | 3.3-4.5 |
| 4864x896 (8192x1024) | 16 | on | public | on | 3 | 50.623 (50.096-50.726) | 46.884 (46.476-47.142) | 22787 | 281018680 | - | 4.99 (4.92-5.04) | 2.5-3.7 |
| 4864x896 (8192x1024) | 16 | on | committed | on | 3 | 6.511 (6.308-6.567) | 2.635 (2.617-2.679) | 218726 | 12583120 | 74.0 (73.5-74.4) | 5.18 (4.90-5.18) | 2.2-3.3 |
| 896x896 (1024x1024) | 16 | on | public | on | 3 | 6.646 (6.620-6.646) | 5.875 (5.816-5.894) | 21119 | 35127608 | - | 0.73 (0.73-0.73) | 1.7-1.8 |

Notes:

- With `--weights public`, most of the prove time and the verify time is
  the absorption of `Q` into the Fiat-Shamir transcript (Poseidon, and a
  SHA-256 hash chain). `--absorb-only` measures 41.0 s for 8192 x 1024 and
  5.2 s for 1024 x 1024 (one untimed run each, after the timed runs).
- The source of `--sizes` and `--absorb-only` came after the timed runs.
  The code paths of the timed runs did not change.

## Soundness checks

`checks.txt` has the output of the commands in "Commands". Each change
below was rejected. Each honest control was accepted.

- `z_changed_*`: one element of the claimed `Z` changed.
- `q_*weight_changed*`: one weight changed (public `Q`, or committed `Q`
  after the commitment).
- `other_x_*`: a proof for another `X`.
- `*_relabelled` and `*_in_proof_and_verifier`: the public data in the proof
  is changed to agree with the verifier, so that only the cryptographic
  checks can reject.

A rejection in these checks does not show that the system is sound.

## Limits of the measurement

- The proof covers only the integer matmul. It does not cover the f16 block
  scales, the rounding of the output, or the conversion of `X` from the
  activations of the model.
- The circuit has no range check. It does not prove that each value of `Q`
  is in [-128, 127], or that each value of `X` is in [-2^24, 2^24].
- With `--weights public`, the verifier must hold all of `Q`. With
  `--weights committed`, the verifier holds a Hyrax commitment to `Q`. The
  program does not prove that this commitment is to the weights of the
  model file.
- The blinding factors come from `ChaCha20Rng::from_entropy()`. `Q` and `X`
  come from a ChaCha20 generator with a fixed seed (`--seed`, default 1).
- A rejection in the soundness checks does not show that the system is
  sound.
