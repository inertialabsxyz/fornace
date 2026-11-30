server default (8). The rows get `max_batch=<N>` in the
  tag.

Only `fornace` runs with `--transport process`. HTTP runs batch 1,
`prealloc`, and no draft.

The command of each server is in `crates/fornace-bench/src/servers.rs`.
The bench writes it to stderr before each start, and the server output
to a log file in the temporary directory. The server is ready when its
`/health` route gives 200, or the bench stops after 120 s.

- llama.cpp: `llama-server` from `PATH`, with `-ngl 99 -fa on -lm none`,
  `-c` (the slots