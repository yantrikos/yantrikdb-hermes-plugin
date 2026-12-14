# Benchmarks

Three instruments: **recall quality** (`run_recall_bench.py`), **LongMemEval-S
retrieval through the provider hooks** (`longmemeval_retrieval.py`) and **idle
CPU** (`idle_cpu_bench.py`). All run locally against an embedded YantrikDB.

## LongMemEval-S retrieval (through the provider hooks)

The measuring instrument for #168. It does not call the engine directly: for each
question it builds a real `YantrikDBMemoryProvider` (embedded mode, default
config, fresh temp `HERMES_HOME` and store) and replays the haystack through the
hooks a Hermes host calls, so the number describes what the plugin stores and
returns today.

| step | host hook |
|---|---|
| agent start | `initialize(first_session_id, hermes_home=...)` |
| each haystack session (own session id) | `on_session_switch(sid, reset=True)` |
| each exchange (user msg + following assistant msgs) | `on_turn_start(n, user)`, then `sync_turn(user, assistant, session_id=sid, messages=[...])` |
| end of each session | `on_session_end(messages)` (default config runs `think` here) |
| the question, as turn 1 of a new session | `prefetch(question)` -> `prefetch_nonempty`, `prefetch_ranked`, `prefetch_ranked_rid`, `prefetch_ms` |
| | `handle_tool_call("yantrikdb_recall", {"query": q, "top_k": 50})` -> `ranked` |
| | `queue_prefetch(question)` + `prefetch(question)` -> `prefetch_warm_*` |

Since #163 `prefetch` recalls for the question itself, synchronously, under
`auto_recall_deadline_ms`; before, it served only what `queue_prefetch` had computed
for the previous turn, so the turn-1 block was empty on every question.

Data: the public `longmemeval_s_cleaned.json` (277 MB, not in this repo).
Hermes is neither needed nor run: the host imports are stubbed exactly as the
test suite does, plus a `hermes_constants.get_hermes_home()` stub pointing at the
question's temp home. Only the engine is imported (no stdlib `sqlite3`).

```bash
# one process
python benchmarks/longmemeval_retrieval.py longmemeval_s_cleaned.json out/plugin_default_0.jsonl

# sharded: question i goes to shard i % N; output is appended to and resumable
for k in 0 1 2 3 4 5; do
  python benchmarks/longmemeval_retrieval.py longmemeval_s_cleaned.json       out/plugin_default_$k.jsonl --n-shards 6 --shard $k &
done; wait

# auto-recall floor x budget x block size, on the turn-1 block (one ingest per question)
python benchmarks/longmemeval_retrieval.py longmemeval_s_cleaned.json out/sweep.jsonl   --sweep-floors 0.25,0.3,0.35,0.4 --sweep-budgets 600,1200,2000 --sweep-items 5,10,20

# options
#   --config key=value   yantrikdb.json override (repeatable), e.g. --config auto_think_on_session_end=false
#   --backdate           stamp writes with session date + message index (raw harness convention)
#   --top-k N            recall tool top_k (the tool caps it at 50)
#   --limit N            stop after N questions
#   --question-timeout S watchdog (default 900): dump all stacks to stderr and exit 1; rerun resumes
#   --sweep-floors/--sweep-budgets/--sweep-items  rebuild the turn-1 block per combination
#                        through the real prefetch; one engine recall replayed to all of them
#   --sweep-deadline-ms  deadline during the sweep (default 10000: content, not latency)
```

About 3-5 s per question; 500 questions on 6 processes take about 10 minutes.

**Watchdog.** In 2,000+ question runs, one hung for good inside the engine's
`think()` (session-end consolidation, main thread parked on an engine lock, no
plugin thread alive); the same question then passed 40 times in a row. A call
stuck inside the engine cannot be interrupted from Python, so the harness arms
`faulthandler` per question: past `--question-timeout` it prints every thread's
stack and exits with status 1. Rerunning the same command resumes.

**Flushing.** `sync_turn` writes on a background thread. The harness joins
`provider._sync_thread` (no timeout) after every `sync_turn`, and the
periodic-maintenance thread after every `on_turn_start`, before anything is
recalled. Each row then carries `user_turns` and `sync_persisted` (the provider's
own `sync.user|persisted` counter); they must be equal.

**Timestamps.** The plugin stamps records with the wall clock, so a haystack that
spans months is stored within seconds. The raw-engine harness backdated records to
the session date. Every row says which it used (`timestamps`: `live` |
`backdated`) and carries `top_hit_created_at`. `--backdate` wraps the client's
engine handle so writes get `created_at = session date + message index`; no plugin
code changes.

**Mapping hits to sessions.** The recall tool returns no metadata, so each rid is
resolved through the plugin's `yantrikdb_get_memory` tool. Session-end `think`
merges near-duplicate turns into new records without a `session_id`; such a hit
is attributed to the sessions of its `consolidated_from` sources (`merged_hits`,
`merged_cross_session_hits`). Hits that resolve to nothing count in
`unmapped_hits`. Sessions are ranked by first appearance. The prefetch blocks are
mapped by finding each stored user turn's text in the block.

Row fields: `qid`, `type`, `ranked`, `gold`, `n_sessions`, `ingest_s`,
`recall_ms` (same as the raw-engine harness), `prefetch_nonempty`,
`prefetch_ranked`, `prefetch_ranked_rid`, `prefetch_ms`, `prefetch_chars`,
`auto_recall` (the provider's outcome counters), `prefetch_warm_nonempty`,
`prefetch_warm_ranked`, `n_hits`,
`n_ranked`, `merged_hits`, `merged_cross_session_hits`, `unmapped_hits`,
`user_turns`, `sync_persisted`, `top_hit_created_at`, `timestamps`, and `sweep`
(one entry per floor x budget x items) when a sweep was requested.

`prefetch_ranked` maps a block to sessions by finding stored user-turn text in it, so
it cannot see records written by session-end consolidation. `prefetch_ranked_rid`
taps the engine handle for the rows the block was built from and maps every row whose
text is in the block through `yantrikdb_get_memory` (consolidation products are
attributed to their sources' sessions), like the recall tool's hits.

### Scoring

```bash
# any@k / all@k (k = 1, 5, 10) on the 470 non-abstention questions, overall and per type
python benchmarks/metrics.py out/plugin_default_*.jsonl

# paired comparison on shared questions: wins each way + exact two-sided McNemar p
python benchmarks/paired.py out/plugin_default out/full_vault     # arguments are glob prefixes
```

`metrics.py` scores the recall-tool ranking (`ranked`). A block is a set, not a
ranking, so it has its own modes: non-empty share over every question, and the share
of non-abstention questions whose block holds any / all gold sessions.

```bash
python benchmarks/metrics.py --block prefetch_ranked_rid out/plugin_default_*.jsonl
python benchmarks/metrics.py --sweep out/sweep*.jsonl
```

`tests/test_longmemeval_harness.py` runs the harness on a two-session synthetic
haystack so CI keeps it working (skips without the native engine).

## Idle-CPU benchmark

```bash
python benchmarks/idle_cpu_bench.py curve      # idle CPU vs history depth
python benchmarks/idle_cpu_bench.py compare    # 1 engine vs N, same history
python benchmarks/idle_cpu_bench.py gate       # committed thresholds; exits 1 on fail
```

Requires `psutil`. Written to diagnose a field report of the backend burning
~55% of a 32-logical-processor machine **while idle** — the engine's
materializer was polling for unapplied operations using an index that existed
only in a schema migration and never in the base schema, so every database
*created* after that migration walked the whole oplog on every tick
([engine #113](https://github.com/yantrikos/yantrikdb/issues/113)).

Shared instrument: the engine team runs this same code, so neither side
maintains a private measuring stick. Two rules are enforced by the harness
rather than left to whoever runs it:

- **Quiesce on state, not on time.** Sampling blocks until
  `oplog WHERE applied = 0` reads zero. A fixed sleep silently measures the
  materializer *draining* and reports it as idle — that mistake produced a
  12.4%-of-machine reading that was pure artifact, and in another run made 6
  engines look 15× cheaper than 1.
- **Stamp the world.** Every run prints engine version, schema version, and
  host CPU count, so a number that has expired is legible as expired. The
  plugin's own "31.9% → 4.5%" figure stayed reproducible while quietly
  becoming a claim about an engine revision nobody would run again.

The gates: **A** — `cpu(10k) ≤ 1.25 × cpu(1k)` (shape, hardware-independent,
the one that catches the defect returning; pre-fix ≈27×, post-fix ≈1.0×).
**B** — under 5% of one core, median of three.

## Recall benchmark

A reproducible measurement of the YantrikDB Hermes plugin's recall quality —
and of the v0.6 self-tuning lift — against a curated, MIT-clean memory-QA set.
No external or licensed data; everything runs locally against an embedded
YantrikDB with the bundled `potion-2M` embedder.

## Run it

```bash
# baseline recall quality
python benchmarks/run_recall_bench.py

# also measure the self-tuning (reinforcement) lift
python benchmarks/run_recall_bench.py --reinforce

# persist machine-readable + markdown output
python benchmarks/run_recall_bench.py --reinforce --json out.json --markdown out.md
```

Requires the native engine wheel (`pip install 'yantrikdb>=0.7.6'`). The run
is deterministic: same corpus, same embedder, fixed ingest order.

## What it measures

| metric | meaning |
|---|---|
| **recall@k** | fraction of queries where a gold memory is in the top-k |
| **answer-containment@k** | fraction where a top-k result text contains the expected answer substring (stricter, content-level) |
| **MRR** | mean reciprocal rank of the first gold hit |
| **self-tuning lift** | MRR / recall@1 delta after reinforcing each query's gold memory (proves the v0.6 feedback loop improves ranking) |

## How the self-tuning lift is measured

With `--reinforce`, a second provider is built with
`YANTRIKDB_SELF_TUNING_RECALL=true`. Pass 1 scores every query and then calls
`recall(reinforce=[gold_rid])` — simulating an agent marking the memory it
actually relied on. Pass 2 re-scores with no further reinforcement. The MRR
delta between passes is the lift attributable to the feedback loop alone.

Surfaced-only frequency is deliberately *not* a positive boost — only
explicit reinforcement moves ranking, so the benchmark cannot inflate itself
by repeatedly surfacing the same memory.

## Dataset

`dataset.json` — 40 memories and 37 queries across preferences, architecture,
people, work, and infrastructure. Each query paraphrases the fact in its gold
memory; distractors share domain and keywords so recall is non-trivial. Extend
it by adding `{text, domain, importance}` corpus entries and
`{q, gold_ids, gold_substring}` queries.

## Regression guard

`tests/test_recall_benchmark.py` runs the same harness with conservative
floors so a ranking regression (or a broken re-rank) fails CI. It skips
automatically when the native engine wheel isn't installed.
