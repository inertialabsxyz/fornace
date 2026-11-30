# Fornace receipt format, version 3

A receipt is a signed statement about one generation. It names the model
files, the engine binary, the settings, the prompt tokens, and the output
tokens. A P-256 device key signs it.

A valid receipt shows that the holder of the device key signed these claims.
It does not show that the named engine ran, that the model ran on this
device, or that the device key is in secure hardware.

## The message

The receipt is a tagged `COSE_Sign1` message (RFC 9052, CBOR tag 18):

| Part | Value |
|---|---|
| Protected header | `{1: -7}`: `alg` is ES256. No other parameter |
| Unprotected header | Empty |
| Payload | The claims (below), as a byte string |
| Signature | ES256: ECDSA on P-256 over SHA-256 of the `Sig_structure` (RFC 9052, section 4.4), with empty external data. 64 bytes: `r`, then `s` |

ES256 is the only algorithm, because the Apple Secure Enclave signs only with
P-256. The verifier accepts a high `s` value.

## The claims

The payload is a CBOR map in deterministic encoding (RFC 8949, section
4.2.1): the shortest form of each integer, float, and length; definite
lengths; and the keys of each map in the bytewise order of their encodings.
The verifier decodes the claims, encodes them again, and rejects the receipt
if the bytes differ. So a receipt with an unknown claim, a duplicate key, or
keys out of order fails.

The keys 6, 10, and 265 are registered CWT and EAT claims (RFC 8392, RFC
9711). The text keys come from the AIR draft
(`draft-tsyrulnikov-rats-attested-inference-receipt-02`) where it has one.
The other text keys are Fornace claims.

| Key | Name | Type | Source | Meaning |
|---|---|---|---|---|
| 6 | `iat` | uint | CWT | Seconds since the Unix epoch, from the clock of the device |
| 10 | `eat_nonce` | bstr, 16 bytes | EAT | A fresh random value |
| 265 | `eat_profile` | tstr | EAT | `tag:inertialabs.xyz,2026:fornace-receipt-3` |
| `"model_hash"` | | bstr, 32 bytes | AIR | SHA-256 of the deterministic CBOR of `model_manifest` |
| `"model_hash_scheme"` | | tstr | AIR | `fornace-manifest-1` |
| `"model_manifest"` | | array | Fornace | One entry for each model file (below) |
| `"engine_hash"` | | bstr, 32 bytes | Fornace | SHA-256 of the engine binary |
| `"settings"` | | map | Fornace | Each setting that can change the tokens (below) |
| `"request_hash"` | | bstr, 32 bytes | AIR | SHA-256 of the prompt tokens and the settings (below) |
| `"response_hash"` | | bstr, 32 bytes | AIR | SHA-256 of the output tokens (below) |
| `"sockets"` | | map | Fornace | The open sockets during the generation (below) |
| `"trace"` | | map or null | Fornace | The commitment of the trace of the generation (below) |
| `"device_key"` | | bstr, 65 bytes | Fornace | The public key: an uncompressed SEC1 point (`0x04`, `x`, `y`) |

### `model_manifest`

An array of `[name, size, sha256]`, in the order of `name`:

| Field | Type | Meaning |
|---|---|---|
| `name` | tstr | The file name, relative to the model directory |
| `size` | uint | The size in bytes |
| `sha256` | bstr, 32 bytes | SHA-256 of the file |

The manifest holds the weight files that the engine loads, `config.json`,
and `tokenizer.json`. The tokenizer and the configuration change the output
also, so the weights alone do not name the model.

`fornace-receipt generate` hashes the files once, after the load. Before it
signs, it compares the size and the change time of each file with the values
from before the load. It makes no receipt if one changed. So the manifest
trusts the file system from the load to the signature. It does not prove
that the bytes in memory are the bytes of the files.

### `engine_hash`

`scripts/build-release.sh` builds the binary of a commit. On one machine, its
bytes did not change with the directory, the Cargo and Rust homes, or the
compiler flags in the environment. They can change with the Xcode version.
A second machine and a second user account are not tested. A binary from
`cargo build` holds paths of the machine, so another user cannot make it
again from the commit.

### `settings`

A map with text keys. Every key is present. A setting that has no value is
`null`.

| Key | Type | Meaning |
|---|---|---|
| `dtype` | tstr | The weight type, for example `q8` |
| `device` | tstr | `cpu` or `metal` |
| `attention` | tstr | The attention kernel, for example `fused` |
| `kv_cache` | tstr | The KV cache, for example `prealloc` |
| `block_size` | uint | The positions in a block of the paged cache |
| `kv_capacity` | uint or null | The positions that the cache reserves for each row |
| `share_prefix` | bool | The batch prefills the shared prefix once |
| `batch` | uint | The rows in the batch |
| `temperature` | float or null | `null` is greedy sampling |
| `seed` | uint | The seed of the sampler |
| `repeat_penalty` | float | A 32-bit float. 1.0 turns it off |
| `repeat_last_n` | uint | The earlier generated tokens that the repeat penalty sees |
| `max_new_tokens` | uint | The limit on the output tokens |
| `ignore_eos` | bool | The generation does not stop at the end-of-sequence token |
| `chat_template` | tstr or null | The template that made the prompt tokens. `null` is a raw prompt |
| `candle` | tstr | The Candle revision of the engine build |

### `sockets`

| Key | Type | Meaning |
|---|---|---|
| `counts` | uint | The number of times that the engine counted its open sockets |
| `max_open` | uint | The most open sockets in one count |

The engine counts before the generation, each 10 ms during it, and after it.
Each type of socket counts, also a local one, and one that the process got
from its parent. The count does not see:

- a socket that opens and closes between two counts;
- a socket of another process, which can give tokens to this process through
  a pipe, a file, shared memory, or a Mach port;
- a socket before or after the generation.

The engine states this about itself. A changed engine can write any value.

### `trace`

A map, or `null` if the signer made no trace:

| Key | Type | Meaning |
|---|---|---|
| `stages` | uint | The number of stages: the layers of the model, plus 2 |
| `positions` | uint | The prompt tokens and the output tokens |
| `hidden` | uint | The hidden size of the model |
| `root` | bstr, 32 bytes | The root of a Merkle tree over the trace |

The trace is the hidden states of one teacher-forced prefill of the prompt
and the output, made after the generation. Stage 0 is the embedding. Stage
`i` is the residual stream after layer `i`. The last stage is the output of
the last norm. It holds no logits. Each value is a 32-bit float,
little-endian. `generate --trace` writes it to a file (the bytes
`fornace-trace-1` and a newline, then `stages`, `positions`, and `hidden` as
32-bit unsigned integers, then the stages).

A leaf is 16 positions of one stage (the last leaf of a stage can have
fewer). Leaf hash: SHA-256 of `0x00`, the stage and the block number as
32-bit unsigned integers, and the values. Node hash: SHA-256 of `0x01`, the
left hash, and the right hash. The last node of an odd level goes up
unchanged. The leaves are in the order of the stages, then of the blocks.

The trace shows the prompt: stage 0 gives each token.

### The token hashes

A token sequence is encoded as the bytes of each token ID, as a 32-bit
unsigned integer, little-endian, in order.

- `response_hash` is SHA-256 of the output token IDs. It covers the
  generated tokens only, not the prompt.
- `request_hash` is SHA-256 of the deterministic CBOR of the array
  `[prompt, settings]`. `prompt` is a byte string of the prompt token IDs,
  and `settings` is the map above.

The receipt does not hold the prompt. A verifier needs the prompt tokens to
check `request_hash`.

## What the verifier checks

In this order:

1. The message is a tagged `COSE_Sign1`, the protected header is `alg`
   ES256 alone, and the unprotected header is empty.
2. Each claim is present with its type.
3. `eat_profile` and `model_hash_scheme` are the values of this version.
4. `model_hash` is the hash of `model_manifest`.
5. The payload is the deterministic encoding of its claims.
6. The signature is valid for `device_key`.

These checks need only the receipt. `fornace-receipt verify` does more:

| Check | Input | It shows |
|---|---|---|
| `device key` | A list of known keys | `device_key` is in the list |
| `engine hash` | An engine binary | `engine_hash` is the hash of this file. Not that this file ran |
| `sockets` | None | The engine states that no socket was open. Not that this is true |
| `model manifest` | A model directory | The manifest has the files that the engine loads for `settings`, with their hashes |
| `response hash` | The output tokens | The receipt is for these tokens |
| `request hash` | The prompt | The receipt is for these prompt tokens and settings |
| `token check` | All of the above, except the keys and the binary | The sampler of the verifier draws each output token, or the margin is in a tolerance |
| `end of output` | As `token check` | The output has `max_new_tokens` tokens, or the sampler draws the end-of-sequence token after it |
| `spot check` | As `token check`, and the trace | Random parts of the committed trace agree with the model and the tokens |
| `re-run` | As `token check` | The verifier generates the same tokens |

A check without its inputs is "not checked". It is not a pass.

### The token check

The verifier runs one prefill of the prompt and the output, with the claimed
tokens as the context, and draws a token at each output position. At each
position, the result is the sampler's choice, a near tie, or a failure.

A prefill and a decode step give different logits on Metal. So a position is
a near tie if the sampler draws another token, and the claimed token is at
most the tolerance from the choice. Greedy sampling compares logits. Seeded
sampling compares the random draw with the probability range of the token.

For Q8, Q4, and F32, one failure is a failed check. For BF16 the check is
never a pass: a failure at 2 % of the positions or fewer is "weak", and more
is a failed check. A true BF16 output can have a failure.

| Weights | Greedy (logit) | Seeded (probability) |
|---|---|---|
| BF16 | 0.25 | 0.0625 |
| Q8 | 0.05 | 0.002 |
| Q4 | 0.05 | 0.001 |
| F32 | 0.01 | 0.001 |

What it does not show:

- A near tie with seeded sampling does not show that the token is probable.
  The ranges are in the order of the token IDs, and most are very small, so
  many tokens are near each draw.
- For BF16, a "weak" result does not separate the model from a Q8 copy of
  it, and up to 2 % of the tokens can be wrong. The re-run can find both.
- A signer who runs the named model can make an output that passes, on any
  machine. The check ties the output to the model, not to the device.
- A batch is checked as one row. A re-run repeats the batch.
- The checks do not cover a chat template. The prompt must hold it already.

### The spot check

`verify --trace FILE --spot-checks N` selects N random pairs of a stage and a
position, with repeats. For each pair it opens the input of the stage, from
position 0 to the block of the pair, and computes the stage with the engine:

- stage 0: the embedding of the claimed tokens;
- a layer: from the residual stream before it. K and V come from that stream;
- the output: the last norm, and for greedy sampling, the logits and the
  choice of each claimed token in the block.

It compares the block of 16 positions. A row fails if its relative error (L2)
is more than 1e-5. A token fails as in the token check. A BF16 block can have
one token failure, which is "weak". The shape of the trace must be the shape
of `config.json` and of the tokens.

What it does not show:

- A pair finds only an error in its own block. A trace with one changed layer
  passes each pair that does not select it.
- The signer selects the settings and the tokens. A true trace of the named
  model over any tokens passes each stage but the output.
- Seeded sampling has no token check at the output.
- The trace comes after the generation. It does not show that the generation
  used it, or where the trace was made.
- The verifier here reads the whole trace file. It uses only the openings.

## Versions

| Profile | Change |
|---|---|
| `fornace-receipt-1` | The first version. The verifier no longer reads it |
| `fornace-receipt-2` | Adds `sockets`. The verifier no longer reads it |
| `fornace-receipt-3` | Adds `trace` |

## Field names in other formats

| Field | `draft-mw-spice-inference-chain-00` (expired) | AIR (`-02`) | EAT (RFC 9711) |
|---|---|---|---|
| Model hash | `model_fingerprint` | `model_hash` | `measurements` |
| Engine hash | None | None (`enclave_measurements` is for a TEE) | `swname`, `measurements` |
| Input hash | `input_hash` | `request_hash` | None |
| Output hash | `output_hash` | `response_hash` | None |
| Device key | None | None | None (`ueid` is an identifier, not a key) |
| Time | `iat` | `iat` | `iat` |
| Nonce | None | `eat_nonce` | `eat_nonce` |
| Encoding | JWT (JSON) | `COSE_Sign1`, CBOR | JWT or CWT |
| Algorithm | Not given | Ed25519 only | Any |

AIR permits only Ed25519. The Secure Enclave cannot sign with Ed25519, so
this format uses AIR's claim names and ES256.
