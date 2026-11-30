one CSV file for each run to `bench/runs/`. Each result gives the
name of its CSV file and the commit.

## Columns

The columns are in this order. Each row is one recorded generation.

- `commit`: the short git commit hash at run time, with `-dirty` if tracked files have changes, or `unknown` if git fails.
- `date`: the date of the run in UTC, in ISO 8601 format (`YYYY-MM-DD`).
- `engine`: the engine name: `fornace`, `mistralrs`, or `llamacpp`.
- `model`: the directory name of `--model`.
- `device`: the device: `cpu`