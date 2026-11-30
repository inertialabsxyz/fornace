--repeat-penalty 1.0 \
    --prompts bench/prompts/alice-512.txt
```

- `--concurrency <LIST>`: the requests in flight at the same time,
  separated by commas. The default is `1`. Each value is one level. At
  concurrency C, C threads each send their next request when the last one
  is done.
- `--requests <N>`: the recorded requests of each level. The default is 3.
- `--load <KIND>`: `plain` (every request is the prompt file) or `agent`.
  The default is `plain`. See "The agent load".
- `--port <N>`: the port of the