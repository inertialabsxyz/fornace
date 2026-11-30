same as the numbers for one sequence.

With a shared prefix (`shared` in the tag), the prefill computes the
shared tokens once, not B times. `prefill_tok_s` keeps its definition, B × T /
prefill time, so it counts the shared tokens B times. Compare
`ttft_ms` instead.

## Metrics for speculative decoding

A row with a draft has one sequence (batch 1). In each round, the draft
guesses K tokens, one step each, and `--model` (the target) checks them in
one forward pass of K + 1 tokens. Greedy sampling only.

- `ttft_ms`