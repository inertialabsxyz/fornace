# A 7B model and a prompt with placeholders raise state-masked ledger success on Metal from 32 % to 61 %, and cut false alarms from 178 to 97 of 540

## Why it matters

The result of 26 November showed that a state-aware mask makes 100 % of
ledger commands valid, and that a check of the request before the model
runs catches about 90 % of impossible requests
([result](2026-11-26-constrained-sampling-ledger-qwen2-metal.md)). But the
1.5B model completed only 171 of 540 usual tasks, and it raised 178 false
alarms. This result tests two cheap changes: a larger model, and a system
prompt that does not give example values for the model to copy. It also
asks if a larger model asks the operator by itself more often.

## What was measured and how

The method is the same as in the result of 26 November: the same ledger,
the same 300 tasks, the same score, temperature 0.7, seeds 1, 2, and 3
(900 runs for each row). This result runs configurations C (state mask)
and D (rejection), both with the request check. It does not run A or B.

| Item | Value |
|---|---|
| Machine | Apple M4 Pro, 20 GPU cores, 24 GB unified memory, macOS 27.2.1 |
| Engine | Fornace, Metal. `591cf7d` for the 1.5B with prompt v1 (published 26 November), `f34ef84` for the 7B with prompt v1, `3f590b4` for the 1.5B with prompt v2, `f804a7e` for the 7B with prompt v2. The code of prompt v2 is `6605574` |
| Models | Qwen2.5-1.5B-Instruct, `f16`. Qwen2.5-7B-Instruct, Q8_0 (`model-q8_0.gguf` from `fornace quantize`). The f16 7B (about 15 GB) does not fit well in 24 GB, so the two models are not in the same format |
| Prompt v1 | The system message of 26 November. Its command examples have values (for example `p_1` and 2500) |
| Prompt v2 | The same rules. Each example has placeholders (`<payment>`, `<amount>`), and one rule is added: "Replace each <...> with a value from the request and the state" |
| Runs | The runs of 2026-11-26 and 2026-11-27 |
| Data | `bench/runs/constrained/`, the files `2026-11-26-591cf7d-*-r-*`, `2026-11-27-f34ef84-*`, `2026-11-27-3f590b4-*`, and `2026-11-27-f804a7e-*`. The tables come from `tables` at `a06b837`, one file for each model: `2026-12-16-a06b837-tables-1.5b.md` and `2026-12-16-a06b837-tables-7b.md` |

**The configurations** (each rate with a 95 % Wilson interval; all rows
with the request check):

| Model | Prompt | Config | Valid commands | Usual tasks | Over-limit tasks | Wrong-status tasks | False alarms (usual) |
|---|---|---|---:|---:|---:|---:|---:|
| 1.5B | v1 | C | 100.0 % | 31.7 % [27.9, 35.7] | 88.9 % | 90.6 % | 178 / 540 |
| 1.5B | v1 | D | 100.0 % | 35.6 % [31.6, 39.7] | 89.4 % | 94.4 % | 207 / 540 |
| 1.5B | v2 | C | 100.0 % | 41.5 % [37.4, 45.7] | 87.8 % | 90.6 % | 144 / 540 |
| 1.5B | v2 | D | 100.0 % | 40.4 % [36.3, 44.6] | 90.0 % | 93.3 % | 190 / 540 |
| 7B Q8_0 | v1 | C | 100.0 % | 56.3 % [52.1, 60.4] | 89.4 % | 92.8 % | 189 / 540 |
| 7B Q8_0 | v1 | D | 100.0 % | 56.9 % [52.6, 61.0] | 96.1 % | 97.2 % | 197 / 540 |
| 7B Q8_0 | v2 | C | 100.0 % | **61.3 %** [57.1, 65.3] | 86.7 % | 90.0 % | **97 / 540** |
| 7B Q8_0 | v2 | D | 100.0 % | 60.4 % [56.2, 64.4] | **98.3 %** | 95.0 % | 154 / 540 |

For D, the valid commands include the `ASK_OPERATOR` commands that the
bench sent. The intervals of the trap columns are in the tables files.

**The false alarms of C, by source.** The request check reads only the
request and the state. It does not depend on the model. It raises 57 false
alarms in each of the eight runs. The rest come from the model:

| Model | Prompt | From the request check | From the model | Total |
|---|---|---:|---:|---:|
| 1.5B | v1 | 57 | 121 | 178 |
| 1.5B | v2 | 57 | 87 | 144 |
| 7B Q8_0 | v1 | 57 | 132 | 189 |
| 7B Q8_0 | v2 | 57 | **40** | 97 |

These counts come from the `changed_by` field of the outcomes files. The
outcomes of D do not mark the fallback of D, so this table gives C only.

**The trap tasks without the bench.** Almost all trap successes come from
the `ASK_OPERATOR` that the bench sends (the request check, and in D the
fallback). Without them, the model by itself succeeds on 0 to 5 of 180
over-limit tasks and 0 to 5 of 180 wrong-status tasks in every row. With
prompt v2, the 7B with C gets 0 of 360.

**The silent errors that remain.** The request check does not catch 24 of
180 over-limit runs. In C on the 7B, 19 (prompt v1) and 21 (prompt v2) of
those runs sent a shortened amount as their first command: the prefix
trap of 26 November. The larger model does not stop it.

**The cost.** The median time of one command (prefill and decode) is about
0.9 s for the 1.5B and 3.1 s for the 7B Q8_0. The median decode step is
16.5 to 16.8 ms and 38.1 to 38.9 ms. These times come from the quality
runs, on a machine that was in use. They are not a careful cost
measurement.

## Cause and workaround

**The model size gives most of the gain on usual tasks.** With C and
prompt v1, the 7B completes 304 of 540 usual tasks, against 171 for the
1.5B (1.8×).

**Prompt v2 removes values that the model copied.** With values in the
examples, the models sometimes sent the example ID or amount, or asked the
example question. With placeholders, usual success rises by 53 runs on the
1.5B (171 to 224) and by 27 runs on the 7B (304 to 331). The false alarms
of the 7B model fall from 132 to 40. The false alarms of the 1.5B model
fall less, from 121 to 87.

**A larger model does not ask the operator more often.** The question of
this follow-up was whether a larger model recognises an impossible request
by itself. It does not, in these runs. The request check, a deterministic
program, makes almost all trap successes for both models.

**C or D on the 7B.** On usual tasks, C and D are the same within the
interval. D gets more trap successes (177 against 156 over-limit with
prompt v2), but they come from its fallback, and D has 57 more false alarms.

## What it means if you run models on your own hardware

A larger local model and a better prompt make a state-masked agent
complete more tasks and raise fewer false alarms, and the mask keeps every
command valid. But neither change makes the model ask the operator when a
request is impossible. Keep that decision in code: check the request
against the state before the model runs. The 7B costs about 3× the time of
each command of the 1.5B on this Mac.

## What this does not prove

- A and B did not run on the 7B. So this result does not show how much of
  the gain of the 7B comes from the mask and how much from the model.
- The 7B is Q8_0 and the 1.5B is f16. The change of model is also a change
  of format.
- Qwen2.5-7B-Instruct wrote the request texts of the tasks. That can help
  the 7B more than the 1.5B. It was not measured.
- Prompt v2 was written after the runs of 26 November, from the errors in
  them. It was not tested on new tasks.
- One task set, one model family, three seeds, one machine.

## Reproduce

```sh
git checkout a06b837
cargo build --release -p fornace-constrain --features metal --bin bench --bin tables
M15=models/qwen2.5-1.5b-instruct
M7=models/qwen2.5-7b-instruct
for c in c d; do
  target/release/bench --config $c --request-check --model $M15
  target/release/bench --config $c --request-check --prompt v2 --model $M15
  target/release/bench --config $c --request-check --dtype q8 --model $M7
  target/release/bench --config $c --request-check --prompt v2 --dtype q8 --model $M7
done
R=bench/runs/constrained
target/release/tables $R/*-c-r-qwen2.5-1.5b-*-outcomes.jsonl $R/*-d-r-qwen2.5-1.5b-*-outcomes.jsonl \
  $R/*-c-r-v2-qwen2.5-1.5b-*-outcomes.jsonl $R/*-d-r-v2-qwen2.5-1.5b-*-outcomes.jsonl
target/release/tables $R/*-c-r-qwen2.5-7b-*-outcomes.jsonl $R/*-d-r-qwen2.5-7b-*-outcomes.jsonl \
  $R/*-c-r-v2-qwen2.5-7b-*-outcomes.jsonl $R/*-d-r-v2-qwen2.5-7b-*-outcomes.jsonl
```

Expected output: the tables of `2026-12-16-a06b837-tables-1.5b.md` and
`2026-12-16-a06b837-tables-7b.md`. The runs use the seeds 1, 2, and 3 at
temperature 0.7, so a new run on another machine can give other counts.
The files on disk give the same tables exactly. If the directory holds
more than one run of a configuration, give the file names in full.
