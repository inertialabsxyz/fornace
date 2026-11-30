The default is the prompt and `--max-new-tokens`, which the
  run knows in advance. `prealloc` reserves this many positions. The
  `paged` pool holds this many positions for each sequence, in blocks.
- `--share-prefix <LIST>`: `false`, `true`, or `false,true`. The default
  is `false`. With `true`, a row with a batch above 1 prefills the tokens
  that all sequences have in common at the start (the shared prefix)
  once, as one sequence. Then it prefills the rest of each sequence as a
  batch. `paged` shares the full