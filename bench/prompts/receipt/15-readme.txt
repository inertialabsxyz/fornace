For HTTP rows, `run` is `request` + 1, and `batch` is 1.
- `repeat_penalty`: the repeat penalty of the row. 1.0 is off.

The eight columns from `draft` to `verify_ms` are new on 2026-11-12. The last five are new on 2026-11-13. Older CSV files do not have them. Do not append new rows to an older file.

For HTTP rows, `kv_cache` is `prealloc` for Fornace and empty for the other engines. `load_ms` is the time from the start of the server to its first 200 from `/health`. The tag has `np=<N>` for llama.cpp and mistral.rs,