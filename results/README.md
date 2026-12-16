# Results

This is the list of results, newest first. The title of each result gives
the result with a number. To write a result, use [TEMPLATE.md](TEMPLATE.md).

| Date | Title | Commit | Link |
|---|---|---|---|
| 2026-12-17 | A 7B model and a prompt with placeholders raise state-masked ledger success on Metal from 32 % to 61 %, and cut false alarms from 178 to 97 of 540 | `6605574`, `f34ef84`, `f804a7e`, `a06b837` | [result](2026-12-17-constrained-sampling-7b-prompt-qwen2-metal.md) |
| 2026-12-03 | A Secure Enclave receipt shows who signed, not what ran: with a 17-line change, 37 of 40 receipts for llama.cpp tokens pass every check, and a zero-knowledge proof of one matmul takes 3.7 s | `911cdaa`, `07733c5`, `fdcb039` | [result](2026-12-03-receipt-qwen2-metal.md) |
| 2026-12-02 | Q8 and Q4 Qwen2.5-0.5B on Metal give the same greedy tokens at batch 1 and 4 and with both attention kernels, and an integer version of the model chooses the same token at 10,240 of 10,240 positions | `911cdaa`, `07733c5`, `096d58a`, `b3b3340` | [result](2026-12-02-deterministic-inference-qwen2-metal.md) |
| 2026-11-20 | A tile kernel makes Candle's Q4_0 matmuls for 8 rows 2× faster on Metal, and lifts Fornace's agent load at Q4 from 318 to 436 tok/s | `6996c8f`, `c0d8372`, `18a032a` | [result](2026-11-20-metal-gap-qwen2-metal.md) |
| 2026-11-13 | A scheduler cuts the slowest first token of 8 agent requests to Qwen2 on Metal from 8.3 s to 0.9 s, and doubles the tokens per second at BF16 | `105e894`, `38171e7` | [result](2026-11-13-scheduler-qwen2-metal.md) |
| 2026-11-13 | With 8 requests at once from one agent, llama.cpp gives 2.5× the tokens per second of Fornace on Metal; with one request, it is only 1.1× faster | `a1fffdc`, `160e5c2` | [result](2026-11-13-comparison-qwen2-metal.md) |
| 2026-11-12 | A 0.5B draft makes Qwen2.5-1.5B decode 1.35× faster on code and 38 % slower on prose on Metal | `9673634` | [result](2026-11-12-speculative-decoding-qwen2-metal.md) |
| 2026-11-12 | Prefilling a shared system prompt once cuts the time to first token of 4 Qwen2 sequences 2.7× on Metal, and a paged KV cache is not needed for it | `bee2196` | [result](2026-11-12-paged-cache-qwen2-metal.md) |
| 2026-11-09 | Q4 weights make Qwen2 decode on Metal 1.85× faster, at a 23 % perplexity cost | `43e280a` | [result](2026-11-09-quantization-qwen2-metal.md) |
| 2026-11-05 | Batch 4 gives 1.6× the total decode speed of batch 1 for Qwen2 on Metal, but each sequence decodes at 0.40× | `dae67a1` | [result](2026-11-05-batching-qwen2-metal.md) |
| 2026-11-04 | Fused attention makes a 4,096-token Qwen2 prefill on Metal 4.5× faster and lowers its peak from 3,403 MiB to 1,470 MiB | `c3693e3` | [result](2026-11-04-fused-attention-prefill-qwen2-metal.md) |
| 2026-11-04 | A 1 MiB KV cache tensor holds a 512 MiB buffer in each layer, and makes a 4,096-token Qwen2 prefill on Metal peak at 14.5 GiB instead of 3.4 GiB | `bd42949`, `243a9a2` | [result](2026-11-04-metal-buffer-reuse-prefill-memory-qwen2.md) |
| 2026-10-29 | A non-contiguous KV cache cuts Qwen2 decode speed by 59 % at 2k context in Candle on Metal | `e76e1ba` | [result](2026-10-29-noncontiguous-kv-cache-qwen2-metal.md) |
