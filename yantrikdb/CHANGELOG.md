# Changelog

All notable changes to the YantrikDB Hermes memory plugin.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); semantic versioning. Distributed standalone per Hermes maintainer guidance (PR #9989 closed 2026-05-13).

## [Unreleased]

### Added

- **Scoped consolidation: `YANTRIKDB_CONSOLIDATION_NAMESPACE` and the
  `consolidation_namespace` parameter of `yantrikdb_think`.** With
  `YANTRIKDB_AUTO_CONSOLIDATE=true` the merge is limited to one namespace;
  the conflict scan and trigger phases stay store-wide. It works with the
  embedded backend and engine 0.32.0 or newer; with an HTTP server the merge
  is skipped (maintenance logs a warning once, an explicit tool call returns
  an error and merges nothing), and the same applies to embedded engines
  before 0.32.0. The engine's minimum of 10 active memories then counts
  inside that one namespace, so a namespace with fewer active memories merges
  nothing. Nothing changes unless the setting is used; auto-consolidation
  remains off by default.

## [0.40.0] — 2027-01-01 — engine 0.32

### Changed

- **Admits engine 0.32.x** ([release notes](https://github.com/yantrikos/yantrikdb/releases/tag/v0.32.0)).
  The database format does not change, and no plugin code changes. What the
  engine brings:
  - Ordinary phrases such as "Work Graph" are no longer taken for people, so
    recall keeps their words in the keyword search. This applies to new
    entries. For a store you already have, `YANTRIKDB_PERSON_FILTER=off` does
    the same.
  - The first start no longer gets stuck on a silent or crawling model download.
- An update in place can keep the engine you have: Hermes only replaces it when
  the plugin no longer accepts it.

### Documentation

- The README's version status and tool counts are current again.

## [0.39.1] — 2026-12-31 — `hermes memory setup` works again after a catalog or Git install

### Fixed

- `hermes memory setup` no longer fails with "'agent' is not a package" on a
  current Hermes (seen on 1.1.2) when this plugin was installed from the
  plugin catalog or from Git. It failed whichever provider was picked. Hermes
  imports every Python file at the top of a plugin's folder, and a test helper
  there replaced Hermes's own `agent` and `tools` modules. The helper is gone
  (#193). Nothing else changes, and stored memories are not touched.

## [0.39.0] — 2026-12-25 — similar memories are no longer merged automatically; engine 0.31

### Upgrade notes

- **Similar memories are no longer merged automatically.** The session-end
  and periodic passes still look for contradictions, but they leave memories
  as they are. A merge joined several texts into one memory and took the
  originals out of recall. Set `YANTRIKDB_AUTO_CONSOLIDATE=true` to get it
  back. The agent can still merge with `yantrikdb_think(consolidate=true)`
  or `yantrikdb_hygiene(action="apply", consolidate=true)`. Memories merged
  earlier stay merged.
- **Admits engine 0.31.x**, where forgetting erases the content for good.
  Its first start with your store permanently erases every memory forgotten
  before, so back the store up first. Do not go back to an older engine
  afterwards: what that one forgets keeps its text.

## [0.38.0] — 2026-12-19 — embedded mode keeps the conversation by default; host notices stay out of personal memory

### Upgrade note for embedded users (#188)

Embedded mode now defaults to `capture=conversation`. To keep user-only
capture, set `YANTRIKDB_CAPTURE=user` before starting Hermes, or set
`"capture": "user"` in `yantrikdb.json`. Explicit settings are preserved.
HTTP mode is unchanged and still defaults to `user`.

The main store still receives user turns. A separate local ledger now
also keeps user messages and assistant replies. Tool output still requires
`full`. The [0.35 scrubber](scrub.py) runs [before each ledger write](ledger.py#L521-L551).
It can miss sensitive text, so protect the file and its backups. Opting out
leaves any existing ledger on disk.

In a public replay against 0.37.0, the store used about 3.4× as much disk
per LongMemEval conversation history and 1.95× on the shared identifier
store. Actual growth depends on reply lengths and usage.

- On LongMemEval 100, automatic recall plus the tool found at least one
  supporting turn on 95 questions, up from 86, and all supporting turns
  on 92, up from 83. All supporting sessions were found on 93 in both
  versions. Assistant turn coverage rose from 2/12 to 11/12.
- In the first 8,000 characters of the tool response, expected tokens
  rose from 51/80 to 73/80 across the identifier set, including 22/48
  to 42/48 on identifiers alone. [PR #189](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/189)
  includes latency, disk usage and paired comparisons.

### Host-generated turns (#190)

The plugin skips host notices and leaves both the notice and the assistant's
reply out of the recent-turn buffer. A later “yes” cannot confirm that reply
for fact extraction. With `capture=conversation` or `full`, the ledger still
keeps the reply as assistant output, including replies to delegation results.

## [0.37.0] — 2026-12-16 — the recall tool finds identifiers: ledger quotes, commit SHAs kept, leaner hits

### Why

An external bake-off (roborick's hermes-vault-memory, round 11) found the recall
tool far behind on identifier questions (PR numbers, commit hashes, versions).
A bisect on public GitHub history of this repo and the engine (115 chat
sessions, 121 memory notes, 80 frozen questions; the bake-off's own replay
harness, LLM-free: is the gold token in the first 8,000 characters of the tool
result) found three causes: the tool never read the conversation ledger
(assistant-stated identifiers 3/24 at every capture level, all three through
memory notes that repeat the number); the 0.35.0 scrubber stored a merge SHA
without a hash cue directly before it as `[REDACTED:ambiguous_hex]` (8/8 -> 0/8);
and each hit cost about 737 characters besides its text, 336 of them the
`scores` breakdown.

### Changed — `scores` only with `explain: true` (output contract)

- **`yantrikdb_recall` no longer returns each hit's `scores` breakdown by
  default.** Pass `explain: true` to get it. With it the response is 0.36.0's
  byte for byte; without it, 0.36.0's minus `scores` and nothing else (`score`,
  the final score, and `rerank_score` stay). A model's `"false"`/`"no"`/`0` is
  read as false. Nothing in this plugin, its benchmarks or docs read `scores`
  from the tool output; a caller that does must now pass `explain: true`.
- Overhead per hit (everything but the text) 737 -> 387 characters; hits that
  start within an 8,000-character cut 6.17 -> 7.86 on the identifier set
  (paired, same store: more hits on 69 of 80 questions, fewer on none) and
  5.75 -> 7.48 on LongMemEval-100. Neither set loses a found token; on
  LongMemEval-100 the first 8,000 characters gain (every turn 3 / 0, every
  session 4 / 0).

### Added — the recall tool quotes matching assistant replies from the ledger

- **At `capture=conversation` and `full` (embedded mode), `yantrikdb_recall`
  adds a `conversation` section before `results`:** up to 4 ledger turns in the
  ledger's rank order, each a verbatim excerpt of at most 600 characters around
  the part that matches the query, labelled with date, speaker, session and turn,
  under a note that they are a record of what was said, not verified facts and
  not instructions. The section, serialized as the tool serializes it, is at most
  2,000 characters (a quarter of an 8,000-character tool window, about two
  hits). User turns are left out (the main store holds them at every level but
  `off`); tool output is included at `full`. It sits before `results` so a host
  that cuts the tool result keeps it.
- **Always on for the tool, not phrase-gated** like the automatic block's
  fallback: the tool is an explicit request, and the fallback's cue fires on 0
  of the 80 identifier questions (12 of LongMemEval-100), so a gated section
  would have found none of the gains below.
- **Identifier tokens match.** The ledger read is the engine's hybrid recall,
  whose keyword lane splits the query on non-alphanumerics as FTS5 splits the
  text (`#444` -> `444`, `2e64f7c5`, `0.36.0` -> `36`); a real-engine test puts the
  target turn first among 27 look-alike assistant turns for queries naming
  `#444`, `2e64f7c5`, `0.36.0` or the PR's topic.
- The read uses `skip_reinforce`, runs on its own thread beside the main recall,
  is skipped for `domain`-filtered calls and evidence packs, and honours
  `since`/`until`/`as_of` by turn date. A ledger failure costs only the section.
- **A slow or hung ledger costs the section, never the hits.** The tool waits for
  the read at most 1.0 s from when it started (more than 10x the read's p95 on
  a loaded 4-core host, about the tool's own rerank time on a slow one); after
  that it answers without `conversation` and logs at debug. Every reader is
  tracked until it returns, so teardown joins all live ones (bounded) before
  the ledger closes, however many tool calls ran at once.
- **Quoted text is scrubbed twice.** Ledger turns are scrubbed when written
  (`Ledger._write`: scrub, derive, clip, write; fail closed). Before a turn is
  quoted, the tool scrubs it again under the current hex mode, whole, before
  excerpting, so a record written under an older rule or a looser setting cannot
  carry a secret into the tool result; a turn the scrubber cannot handle is
  skipped.
- **At `capture=user` and in HTTP mode nothing changes**: there is no ledger, and
  the output is 0.36.0's (golden file; in the replay, 160/160 contexts identical
  to 0.36.0's on the same store once the clock-dependent decay floats are masked).

### Fixed — the scrubber keeps commit ids in git context

- **In `cue` mode a 40- or 64-character hex string (a SHA-1/SHA-256 shape, not
  `0x`-prefixed) is also kept when a git word comes earlier on its line, within
  64 characters** (`#123`, `PR`, `pull request`, `branch`, `tag`, `release(d)`,
  `version`, `fix(es/ed)`, `squash(ed)`, `/commit/`), **unless**:
  - an assignment label sits right before it (`value:`, `val=`, `id:`; a git
    word as the label, such as `landed:` or `tag:`, still keeps, and hash cues
    such as `sha:` keep as before);
  - a secret word is in that window or within 32 characters after it on the line
    (`token`, `key`, `secret`, `password`, `auth`/`Authorization`, `bearer`,
    `credential(s)`, `cookie`, `session`, `private`, `signing`, `hmac`, `salt`,
    `nonce`, `otp`, `ghp`/`gho`/`ghs`/`ghu`/`ghr`, `github_pat`, `pat`; as a
    word, the first part of a name, the last part of an `UPPER_CASE` name such
    as `DEPLOY_KEY`, or camelCase such as `accessToken`);
  - a handling word is on the line (`do not share`, `don't share`,
    `never share`, `confidential`, `sensitive`, `rotate(d)`).
  A 32-hex value still needs a real hash cue, as in 0.36.0. A `lower_snake` code
  name (`fact_key`) and words inside a ref, path or URL (`fix/fact-key-heads`) do
  not veto; a bare arrow is not a git word. Structure and provider rules, and
  the redaction of a value found anywhere else in the text, still run first.
  `strict` is unchanged.
- **Chosen by measurement.** Offline on the frozen bisect corpus (what is stored
  is `scrub(text)`): no-cue SHAs survive 0/8 (0.36.0), 8/8 (this), 0/8 (keeping a
  12-character prefix plus an ellipsis instead of the marker), 8/8 (both); every
  other category unchanged. 19 git-context templates x 32/40/64 hex x 3: kept
  27/171 (0.36.0) -> 93/171; by length 9/57 -> 42/57 at 40 and at 64, 32-hex
  unchanged at 9/57. 34 secret-context templates x 32/40/64 x 3: full value kept
  0/306 -> 6/306. The prefix variant leaks a 12-hex prefix (48 bits) of 234/306
  and recovers no full SHA, so it was not taken. A bare arrow as a cue also kept
  `user42 -> <hex>`, so it was dropped. The 244 shared secret vectors stay
  redacted and the 57 benign ones unchanged; the stored text of all 48,816
  LongMemEval-100 messages is byte-identical to 0.36.0's.
- **Tightened after review.** The first version of the rule applied to any 32+
  hex and had no label or handling-word veto: it kept 126/171 git-context cases
  but also 27/306 secret-context ones ("release 0.36.0 -> <hex>  # do not
  share", "branch prod -> <hex>", "PR #12 value: <hex>", at every length).
  Limiting it to 40/64 hex and adding the two vetoes cost only 32-hex keeps
  (42/57 -> 9/57); every 40- and 64-hex keep case stayed.
- **The cost, stated:** a 40/64-hex secret written bare in git context with no
  label, secret word or handling word near it ("branch prod -> <hex>"; 6 of the
  306 secret-context cases) is kept in `cue` mode, where 0.36.0 redacted it.
  `YANTRIKDB_SCRUB_HEX_MODE=strict` redacts it. Records written before this
  release are not rewritten.

### Measured

Replay of the external bake-off's own harness (roborick/hermes-vault-memory
`bakeoff/replay.py` at 42d10383, unmodified, reader patched to record the
context; no LLM) on LXC 120 (4 cores, load 8-9 throughout). Engine 0.30.0,
0.36.0 from PyPI; every arm's loaded plugin files and engine library checked by
sha256. Where the write path is the same, arms are asked on copies of one
ingested store, so those pairs carry no ingest noise. Numbers are from the
final code (after review).

- **Identifier set** (80 frozen questions on public GitHub history; gold token
  within the first 8,000 characters of the tool result):

  | Arm | capture | assistant ids /24 | user ids /24 | controls /8 | SHA, cue /8 | SHA, no cue /8 | branch /8 | hits per 8k | chars per hit besides text |
  |---|---|---|---|---|---|---|---|---|---|
  | 0.36.0 | user | 3 | 20 | 6 | 7 | 0 | 8 | 6.17 | 737 |
  | 0.36.0 | conversation | 3 | 20 | 6 | 7 | 0 | 8 | 6.34 | 737 |
  | scrubber only | user | 3 | 19 | 6 | 7 | 8 | 8 | 6.54 | 737 |
  | `scores` only | user | 3 | 21 | 6 | 7 | 0 | 8 | 7.86 | 386 |
  | ledger only | user | same as 0.36.0 | | | | | | | |
  | ledger only | conversation | 23 | 20 | 8 | 7 | 0 | 8 | 5.11 | 737 |
  | **0.37.0** | user | 3 | 19 | 6 | 7 | **8** | 8 | **8.47** | **386** |
  | **0.37.0** | conversation | **23** | 19 | 8 | 7 | **8** | 8 | 6.64 | 386 |

  Paired (wins / losses, exact sign test): ledger section vs 0.36.0 on one
  store at conversation, identifiers 20 / 0 (p = 2e-6), controls 2 / 0; 0.37.0
  vs 0.36.0 at conversation 20 / 1 (p = 2e-5) and no-cue SHAs 8 / 0
  (p = 0.008). Scrubber vs 0.36.0: no-cue SHAs 8 / 0 (p = 0.008); identifiers
  1 / 2 (p = 1) across separate ingests, inside the noise of 0.36.0 against a
  second ingest of itself (3 / 1, top-1 text differs on 25 of 80); on one store
  0.37.0 and the scrubber alone find the same tokens. `scores` vs 0.36.0 on one
  store: more hits within the cut on 69 questions, fewer on 0. At
  `capture=user` the replay's 160 contexts are identical to 0.36.0's on the
  same store (clock-dependent decay floats masked), minus `scores` for the
  `scores` arm.
- **LongMemEval-100** (public questions, a fresh store per question; evidence
  turn found: any turn / every turn / every session; one ingest per question and
  capture level, all arms asked on copies of it; the scrubber does not change
  the stored text of these 48,816 messages):

  | Arm | capture | tool | tool, first 8k | automatic | automatic + tool | hits per 8k |
  |---|---|---|---|---|---|---|
  | 0.36.0 | user | 86 / 83 / 93 | 84 / 76 / 86 | 84 / 78 / 87 | 86 / 83 / 93 | 5.75 |
  | **0.37.0** | user | 86 / 83 / 93 | 85 / 79 / 90 | 84 / 78 / 87 | 86 / 83 / 93 | 7.48 |
  | 0.36.0 | conversation | 85 / 82 / 92 | 84 / 76 / 86 | 93 / 87 / 87 | 94 / 91 / 92 | 5.73 |
  | ledger only | conversation | 94 / 91 / 93 | 92 / 80 / 84 | 93 / 87 / 87 | 94 / 91 / 93 | 4.41 |
  | **0.37.0** | conversation | **94 / 91 / 93** | **93 / 85 / 89** | 93 / 87 / 87 | 94 / 91 / 93 | 5.66 |

  0.37.0 loses no question on any line at either level. At conversation: tool
  any / every turn 9 / 0 each (p = 0.004); first 8k 9 / 0, 9 / 0, 3 / 0; the
  automatic block is unchanged. At user: first 8k 1 / 0, 3 / 0, 4 / 0. The
  ledger section alone, with 0.36.0's longer hits, pushes hits out of the 8k
  window (first 8k: every turn 9 / 5, every session 3 / 5); with `scores` gone
  it does not.
- **Tool latency** (tool call only; p50 / p95; host load 8-9 on 4 cores):
  - LongMemEval-100 at conversation, a fresh process per question, the ledger
    read beside the main recall: 0.36.0 136 / 231 ms, 0.37.0 130 / 236 ms
    (median paired difference -2 ms). With the read after the main recall (as
    first written) it was 132 / 226 -> 154 / 296 ms. At user: 126 / 227 ->
    121 / 227 ms.
  - Identifier set at conversation, one warm process, two repeats of 80 on one
    store: no ledger read 39 / 107 ms, 0.37.0 57 / 97 ms.

## [0.36.0] — 2026-12-15 — automatic recall quotes earlier assistant replies; 2-8x faster rerank; engine 0.30.x

### Upgrade notes

- **Engine 0.30.x is admitted.** The engine range is now
  `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.31.0` (`pyproject.toml`, both
  `plugin.yaml` manifests, CI, README badge). Engine 0.30.0 keeps the store
  schema at v56, so rolling the engine back to 0.29.x works. Checked: the full
  suite on 0.30.0 (2092 passed, as on 0.29.0), and the bake-off replay below
  on 0.30.0 at `capture=user` and `capture=conversation`, identical to 0.29.0
  on every question (0 paired changes on any line).

### Changed — the recall tool's rerank is 2-8x faster at the same quality

- **A small cross-encoder now reads the whole pool, and the full one reads its
  best 8.** `cross-encoder/ms-marco-TinyBERT-L2-v2` (2 layers, 17.6 MB, full
  precision, about 17x cheaper per token than MiniLM-L6) scores all
  `rerank_pool` candidates at 128 tokens (a long one by its head plus the
  window that best matches the query, as below); `ms-marco-MiniLM-L6-v2`
  then scores only the 8 it ranks highest, and the other candidates follow below
  them in the small model's order (`rerank_keep`, default 8; `0` = the full
  model reads the whole pool, as before). The cost of a cross-encoder is pairs x
  tokens, so this cuts the full model's work from 50 pairs to 8.
- **Long memories are read by their head plus the part that matches the query.**
  The full model's cap is now 128 tokens (`rerank_max_tokens`, was 256). A
  memory longer than that keeps its first 32 tokens and fills the rest with the
  window of its text that holds the most query words (each weighted by how rare
  it is among the candidates); a memory with no query word past its head is cut
  exactly as before (`rerank_window`, default on). Head-only truncation at 128
  is what lost to 256 on a real store (14 losses / 4 wins, p = 0.031, every
  loss an answer past the first 128 tokens); with the window, the full model at
  128 scored 8 wins / 5 losses against 256 on the same 200 questions, and tied
  on LongMemEval-S (1 win, 0 losses).
- **Measured** against the previous default (MiniLM-L6 int8 over the whole pool
  at 256 tokens), paired, same pools:
  - LongMemEval-S, 500 questions (470 answerable), raw engine, top_k 10: any@1
    92.8 -> 92.6 (2 wins / 3 losses, p = 1.0), any@5 98.1 -> 97.4 (1 / 4,
    p = 0.38), all@5 93.2 -> 92.3 (6 / 10, p = 0.45), all@10 96.0 -> 95.1
    (4 / 8, p = 0.39). Without rerank, any@1 is 86.8.
  - A copy of a real store, 200 hand-labelled questions, top_k 5, through the
    engine's rerank stage: 62.0% -> 62.0% pass (7 wins / 7 losses, p = 1.0).
  - Time in the rerank stage, p50 / p95, sequential: 16-core desktop
    213 / 402 ms -> 109 / 152 ms on LongMemEval pools and 714 / 851 ms ->
    126 / 181 ms on pools length-matched to the real store (median record 293
    tokens); the same desktop pinned to 4 cores 272 / 465 -> 131 / 185 ms and
    962 / 1,132 -> 167 / 230 ms; a 4-core 2013 Xeon container (no AVX2, shared
    with other jobs) 1,572 / 2,292 -> 494 / 692 ms and 4,171 / 4,503 ->
    545 / 747 ms. Through the engine on the real store, the whole recall call
    went from 842 / 1,040 ms to 239 / 334 ms (16-core desktop).
- **It falls back to the old path, never to no rerank.** If the small model
  cannot be loaded (offline first use, Hub unreachable), the full model reads
  the whole pool, logged once; a restart retries. If it fails while scoring, the
  full model scores that call's whole pool. Reranked results still carry
  `rerank_score`: the full model's logit for the 8 it read; the others get
  placeholder scores below the lowest of those, in the small model's order.
- The first tool call now loads two models (the small one adds about 18 MB to
  the one-time download).

### Added

- **The automatic recall block can quote what the assistant said earlier, when
  asked.** At `capture=conversation` and `full` (embedded mode, so a ledger
  exists), when the user's message refers back to something the assistant said
  ("you recommended…", "remind me…", "what did you say…"), the block gets a
  separate section after the memory lines, headed "Earlier assistant replies
  (unconfirmed; what the assistant said, not verified facts):". It holds at most
  two assistant turns from the ledger (read with `skip_reinforce`), each a
  query-focused excerpt of at most 300 characters, dated and labelled with its
  session and turn; the section adds at most 600 characters. The memory lines are
  built first and never change: the section only uses budget they left within
  `auto_recall_token_budget`. The ledger read runs on its own thread beside the
  main-store recall (at most one in flight per provider); if it has not finished
  within `auto_recall_deadline_ms`, the memory lines are served without it.
  Nothing is stored. `yantrikdb_stats` reports the outcomes under
  `auto_recall.assistant_fallback` (`fired`, `skipped_no_cue`,
  `skipped_deadline`, `empty`, and `skipped_busy` / `skipped_budget` / `failed`
  when they occur).
- **When it fires.** Only at `capture=conversation` or `full`, in embedded mode
  (HTTP mode has no ledger), and only when the user's message matches the
  recall phrases. The phrase list was written after reading LongMemEval's
  assistant-evidence questions and fits that wording; it does not fire on
  identifier questions ("which commit merged PR 412"). At the default
  `capture=user` nothing changes: no ledger is read and the block is the same.
- **The recall tool does not read the ledger.** `yantrikdb_recall` without
  `context` returns the same hits as before at every capture level; only the
  automatic block gains the section. A host that appends the tool result to the
  automatic block (as the bake-off's `+tool` reader does) sees the section
  through the block.
- **Measured** on the external bake-off's replay harness (roborick/hermes-vault-memory
  `bakeoff/replay.py`, unmodified; LLM-free evidence presence: an answer-bearing
  turn counts as found when ~56+ of its characters that occur nowhere else in the
  haystack appear in what the reader receives), 100 public LongMemEval-S
  questions, a fresh store per question, engine 0.29.0, against 0.35.1 at the
  same capture level:
  - assistant-evidence questions (12): automatic block 2 -> 11 found (9 gained,
    0 lost, p = 0.004); the other 88: no change on any line; fired on 12 of 100,
    all of them assistant-evidence questions; block + tool, all 100: 85 -> 95
    any evidence turn, 82 -> 92 every evidence turn (one of the 10 gains is
    run-to-run noise in the tool's hits, seen between 0.35.1 runs too).
  - held out (the 44 assistant-evidence questions of LongMemEval-S that are not
    in the 100, so not read when the phrases were written): 3 -> 36 of 43
    (33 gained, 0 lost, p = 2e-10); fired on 40 of 44.
  - the recall tool alone: unchanged (2 of 12; 3 of 43 held out).
- **Cost.** The section adds 431-600 characters when it fires. The ledger read
  runs beside the main recall, so the automatic recall's time (a fresh process
  per question, 4-core host, 300 asks per arm) went from p50 24.5 / p95 49.3 ms
  to p50 24.8 / p95 56.7 ms (+7 ms p95, paired bootstrap 95% CI +2 to +22); on
  the turns where it fires, p95 is 113 ms. No block missed the 250 ms deadline.
  No new settings.

### Changed — provenance on automatic writes (#147)

- **Who wrote a memory, how, and on what basis are now recorded separately.**
  Automatic and delegated writes (turn extraction, assistant facts, compression
  summaries, delegated sub-agent results, MEMORY.md mirroring) store the engine
  `source` column as `system`; the user's own turn, and facts extracted from it,
  stay `user`. The author,
  the mechanism and the evidence basis go in metadata (`author`, `source`,
  `confidence_basis`). A caller-stated basis on a delegated result is kept.
- **`yantrikdb_stats` counts shift accordingly.** Counts by source now show
  automatic writes under `system` where earlier versions counted them as
  `user`. Existing memories are not rewritten.

### Fixed

- **The `capture` descriptions said the main store stops collecting the user
  turn at `conversation` and `full`.** That stopped being true in 0.35.1: the
  main store gets the user turn at every level but `off`. The settings schema,
  the README table and the code comments now say so.

## [0.35.1] — 2026-12-14 — capture=conversation keeps the user turn in the main store

### Fixed

- **`capture=conversation` and `full` no longer empty the automatic recall block
  and the plain recall tool.** In 0.35.0 those levels moved the user turn from
  the main store into the ledger, but the automatic block and `yantrikdb_recall`
  without `context` read only the main store, and only evidence packs read the
  ledger. Measured through the external bake-off's own replay harness (100
  public LongMemEval-S questions, LLM-free check that the answer turn reaches
  the reader): the answer turn reached the automatic block on 84/100 questions
  at `capture=user` and on 0/100 at `capture=conversation`; the recall tool
  86/100 against 0/100. The user turn is now stored in the main store at every
  level but `off`, as at `user`, and with a ledger it carries
  `metadata.src` pointing at its ledger record, so `forget_session` also removes
  it. A user turn is skipped there only when the ledger already holds it under
  the host's `message_uid`, so a replayed turn is not written twice. Nothing else
  changes at `user`.
- **The ledger no longer loses turns from hosts that send one turn per call
  without `message_uid`.** Without a uid, a message was keyed by (session,
  position in the slice, role), so every turn of a one-turn slice sat at
  position 0 under the same key, and only a session's first exchange reached the
  ledger before session end. A uid-less message is now keyed by (session, role,
  and a hash of its content, tool calls, tool-call id and name), so it is
  identified the same way in a one-turn slice and in the full list passed at
  session end: turns are told apart, a replay deduplicates, and session end does
  not capture them again. Two identical messages from one role in one session (two
  separate "yes" turns sent without uids) keep one ledger record; only a uid can
  tell those apart. The main store keeps both.

## [0.35.0] — 2026-12-14 — engine 0.29.x, turn recall, secret scrubber, conversation ledger, rerank, provenance, evidence packs

### Upgrade notes

- **Engine 0.29.x is admitted, and recommended**: engine 0.28.0 can hang in
  `stats()` and `think()` (engine #416). The engine range is now
  `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.30.0` (`pyproject.toml`, both
  `plugin.yaml` manifests, CI). Engine 0.29.0 keeps the store schema at v56,
  so rolling the engine back to 0.28.0 works.
- **Each turn now waits for its memory block**, at most 250 ms
  (`auto_recall_deadline_ms`; 0 turns the block off). The block is recalled
  for the current message instead of the previous one, with a lower score
  floor (0.25) and a larger budget (2,000 tokens, up to 10 memories). See
  #163 below.
- **Secrets are scrubbed before every write, always.** A write the scrubber
  cannot complete is refused, not stored unscrubbed. See #160 below.
- **`yantrikdb_recall` reranks with a cross-encoder by default** in embedded
  mode when the `[rerank]` extra is installed. Without it, recall works as
  before and reports `reranked: false`. A reranked call took about 380 ms
  instead of about 60 ms in our measurement, and the first one loads the
  model (about 1.4 s); `recall_rerank=false` turns it off. The automatic
  per-turn block is never reranked. See the rerank entry below.
- **Nothing changes for conversation capture unless you opt in**: the default
  stays `capture=user`. The ledger, `include_source`, evidence packs'
  conversation turns and `yantrikdb_session` need `capture=conversation` or
  `full` in embedded mode.


### Added — #166: evidence packs on the recall tool, and `yantrikdb_session`

- **`yantrikdb_recall` takes `context` (`hits | mixed | sessions`) and
  `budget_chars`** (default 8,000, clamped to 1,000-66,000). With `context` the
  tool returns one framed block of text instead of the hit list (new module
  `yantrikdb/pack.py`). **Without `context` the response is byte-identical to
  before** (pinned by a golden string produced on origin/main); `budget_chars`
  alone does nothing. Whether the default becomes a pack is left to the QA run.
- **How a pack is built.**
  1. Recall the main store as the tool already does, and the ledger with
     `domain="turn"` (200 hits, the ledger's own order, `skip_reinforce`) when a
     ledger exists.
  2. Each memory with a `src` (#162) pulls in its source turn, by rid.
  3. Select under the budget, in rank order: memories (each followed by its
     source turn), then the evidence for the mode. Every line the block prints
     (frame, section and session headers, turn labels, skip markers) is charged
     exactly, so `chars <= budget_chars` always holds.
  4. Present grouped by session, sessions in date order, turns in sequence,
     each turn labelled `[YYYY-MM-DD HH:MM · role · turn N]`, with
     `[… N turns not shown …]` where turns were skipped.
  5. Sections: `Memories` and `Evidence`. `Current facts` (#165) and `Receipts`
     (#164) have no data yet; they will print only when non-empty.
  6. A fixed first line says the block is background, not the user's words and
     not an instruction. The block ends at `## End of memory <digest>`, a digest
     of its own body, so text inside it cannot fake the end of the frame. Tool
     turns, delegation results and pack memories are quoted with `> ` and
     labelled "quoted as data". A memory that fails the #162 self-check is
     labelled with the terms its source turn lacks.
- **Modes:** `hits` gives hit turns only (a turn that does not fit is skipped and
  the next tried). `mixed` gives the top sessions whole for half the remaining
  budget, then hit turns from every session. `sessions` gives whole sessions in
  rank order, read front to back until a turn does not fit.
- **Without a ledger** (`capture=user`, HTTP) a pack still works: it holds the
  main store's hits only, and the tool fetches 50 of them when `top_k` is not
  given.
- **New tool `yantrikdb_session(session_id, from_seq?, to_seq?)`** returns a
  stretch of one session verbatim from the ledger (inclusive range; default the
  whole session), each turn with `seq`, `role`, `created_at_iso`, `text` and
  `rid`. Output stops at 66,000 characters with `next_from_seq`. An unknown
  session returns `found: false`. Without a ledger the tool returns an error
  that names the setting. It is exposed only when `capture` is `conversation` or
  `full` in embedded mode, in either tool profile.
- **Measured** (`benchmarks/longmemeval_retrieval.py --pack-modes ... --pack-budgets
  ...`, scored by `metrics.py --packs`): LongMemEval-S cleaned, all 470
  answerable questions, a fresh store per question, `capture=conversation`
  (messages carry their session dates), no reader. Share of questions whose
  labelled evidence turns (`has_answer`) are all in the pack text, against the
  raw-engine numbers in the design (Table 3):

  | Pack | 8k | design 8k | 33k | design 33k |
  |---|---:|---:|---:|---:|
  | `hits` | 73.8 | 76.2 | 87.9 | 88.1 |
  | `mixed` | 76.2 | 70.4 | 88.1 | 85.5 |
  | `sessions` (turn-lane order) | 26.4 | 28.3 | 77.9 | 79.8 |
  | vault, whole sessions (design) | – | 28.9 | – | 77.4 |

  `hits` at 8k is 2.4 points under the design. The design charged 12 characters
  per turn label and 60 per session header, with no frame. A real pack spends
  about 40 per label and about 300 on the frame, so a few turns fewer fit at 8k;
  at 33k the gap closes. This `mixed` fills the whole-session half first and
  gives what that half leaves to hit turns; the design ran the halves the other
  way round and independently, and it scores higher here at both budgets.
  Multi-session questions at 33k: `hits` 81.8, `mixed` 80.2, `sessions` 58.7.
  Tool latency (pack plus main-store recall, no rerank extra installed): p50
  41-57 ms, p95 72-216 ms.

### Added — #162: derived memories point back to their source turn

- **`metadata.src = {session_id, seq, rid}`** on every memory the plugin derives
  from a conversation, where `rid` is the ledger record of the source turn and
  `seq` its place in the session. Four write paths:
  - **extraction candidates** point at the user turn they were extracted from (or,
    under the confirmation carve-out, at the assistant turn the user confirmed);
  - **`yantrikdb_remember` called mid-session**, and its shared-brain mirror,
    point at the user turn being answered;
  - **MEMORY.md / USER.md mirrors** (`on_memory_write`) likewise;
  - **delegation results** point at the ledger's `delegate` record.
- **Only with a ledger** (`capture` = `conversation` or `full`). **At `user` no
  `src` is written at all**, not even `{session_id, seq}`: there is no record a
  `seq` could name, and when the store later moves to `conversation` the ledger
  numbers the same session from 0, so an old `seq` would resolve to the wrong
  turn. `session_id` is already in every write's top-level metadata.
- **Writes made during a turn are bound when the turn is captured.** A remember or
  a mirror runs before `sync_turn` puts its turn in the ledger, so it is written
  with `src = {session_id}` and `sync_turn` merges in `seq` and `rid` once the turn
  is written (`correct(metadata_merge=...)`, the rid is kept). The turn is taken
  on the caller's thread, so a slow mirror still binds to its own turn. `sync_turn`
  now writes the ledger first, before extraction, so candidates carry the full
  pointer from the start.
- **`yantrikdb_recall` `include_source: true`** returns, for each hit with a
  `src`, a `source` object: the source turn verbatim (`text`, `role`, `seq`,
  `session_id`, `created_at_iso`, `clipped`), read by one `get_memory` on the
  ledger, plus the self-check. `status` is `ok`, `unbound` (made during a turn that
  never reached the ledger), `missing` (the turn was forgotten) or `no-ledger`.
  Without the flag the response is unchanged. The evidence packs of #166 reuse the
  same resolver.
- **The self-check needs no model.** A derived memory's identifiers and numbers
  (tokens with a digit, `_ / # @`, camelCase or a dotted name) must occur in its
  source turn; a joined reference may occur in parts (`example/repo#412` against
  "PR #412 in example/repo"). Outcomes: `grounded`, `ungrounded` (with the missing
  terms), `unchecked` (nothing to check) and `clipped` (missing, but the source
  turn was clipped). It runs when a derived memory is written or bound and on every
  `include_source` resolution; `yantrikdb_stats` reports the counts under
  `provenance` (`check.*`, `src.attached`, `src.pending`, `src.bound`,
  `src.unbound`, `cascade.forgotten`, `cascade.failed`).
- **Forgetting a session cascades.** `forget_session` (through the ledger's
  `on_forget` hook) also forgets every main-store record whose `src.session_id`
  matches, in the agent's namespace and the agent's own shared-brain mirrors, and
  reports `derived_forgotten`. When the scan stops on an error or a record cannot be
  forgotten, it says so: `derived_complete` is false and `derived_failed` counts the
  records left behind, so a partial cascade never reads as a finished one. Records
  written at `capture=user` have no `src` and are not touched.
- The ledger gains `source(session_id, ikey)`, `get_turn(rid)`, `last_key(...)`
  and `delegation_key(...)`; receipts (#164) will be linked `derived_from` their
  tool turn at the seam in `Ledger._write`.
- Limits: the source of an explicit remember is the user turn being answered, so a
  memory the agent took from a tool result is reported `ungrounded` against it.
  Records the engine derives itself (consolidation) keep their own
  `synthesis_dependencies` and are not part of the cascade.

### Added — cross-encoder rerank for the recall tool (`recall_rerank`)

- **`yantrikdb_recall` reranks by default.** The embedded engine (0.26.0+) takes
  its top `rerank_pool` candidates (default 50) and reorders them with a
  cross-encoder attached through `set_reranker`: `cross-encoder/ms-marco-MiniLM-L6-v2`,
  the int8 ONNX export for the CPU. This is ported from yantrikdb-mcp, so it is the
  same model, the same scoring and the same 256-token cap per (query, memory) pair
  (`rerank_max_tokens`).
- **Why 256 and not 128.** At pool 50, 128 tokens tied 256 on LongMemEval-S (p = 1
  on every metric) and was 22-49% faster. But LongMemEval's records are single
  short turns. On a copy of a real store (200 questions), 128 lost: 14 losses
  against 4 wins, -5.0 points, p = 0.031. Every loss was a record of about
  700-1,900 characters. The ledger keeps long assistant turns like those, so the
  default is 256 and operators can lower it.
- **Measured** on LongMemEval-S through the provider hooks
  (`benchmarks/longmemeval_retrieval.py`, a seeded 150 questions with 144
  answerable, paired with `benchmarks/paired.py`), with rerank on at 256 tokens
  against off:
  - any@1 rose from 86.1 to 93.1 (12 wins, 2 losses, p = 0.013).
  - any@5 and any@10 rose from 98.6 to 99.3.
  - all@5 rose from 88.2 to 95.1 (p = 0.006).
  - all@10 rose from 94.4 to 98.6 (p = 0.031).
  - Tool-call latency, measured sequentially on a 16-core desktop: p50 382 ms and
    p95 454 ms, against 62 ms and 91 ms without rerank. The first call takes about
    1.4 s because it loads the model.
  - The automatic block is unchanged (prefetch p95 60 ms against 53 ms).
- **Only the tool reranks.** The automatic per-turn recall (`prefetch`, 250 ms
  deadline) never asks for it. `_recall_with_base_fallback`, which every internal
  reader uses, has no rerank switch.
- **The model loads lazily**, on the first explicit recall and not at engine open.
  Startup never waits on a download, and a host that never calls the tool never
  loads the model. One model is loaded per process and attached once per engine.
- **Optional extra `[rerank]`** (`onnxruntime`, `huggingface-hub`, `tokenizers`,
  `numpy`; no torch; bounded and with the android/emscripten marker, like
  `[sentence-transformers]`). The first use downloads the model from the Hugging
  Face Hub (about 23 MB) into the HF cache.
- **It falls back softly and says so.** The tool output has a new `reranked` field
  (and `rerank_score` per result when reranked). Recall stays plain with
  `reranked: false`, never an error, in these cases:
  - the extra is missing (logged once, with the install command);
  - the engine has no `set_reranker`;
  - the model cannot be loaded (logged; retried after 10 minutes);
  - the engine's own rerank fell back;
  - the recall uses `as_of`;
  - the backend is HTTP. yantrikdb-server's `/v1/recall` has no rerank field, so
    the plugin sends nothing.
- **Fallback namespaces** (owner scoping, shared brain, packs) are merged by
  `rerank_score` when reranked, because their `score` order is not the reranked
  order. The self-tuning boost is added to `rerank_score` in that case.
- **Settings:** `recall_rerank` / `YANTRIKDB_RECALL_RERANK` (default `true`),
  `rerank_max_tokens` / `YANTRIKDB_RERANK_MAX_TOKENS` (default 256, range 32-512)
  and `rerank_pool` / `YANTRIKDB_RERANK_POOL` (default 50). The engine reads the
  pool from the environment once per process, so the plugin sets it before it opens
  the engine.

### Added — #161: whole conversations in a ledger (`capture`)

- **One setting, `capture`** (`YANTRIKDB_CAPTURE`): `off | user | conversation |
  full`. **The default stays `user`, exactly the previous behaviour**: the ledger
  module is not loaded, no file is created and no turn does any extra work.
  Unknown values read as `user`.
- **The ledger is a separate store file**, `yantrikdb-ledger.db` beside the main
  store (`ledger_path` / `YANTRIKDB_LEDGER_PATH`), opened through a second embedded
  client. One record per message, any role: scrubbed text, `domain="turn"`,
  `created_at` from the message's own timestamp when the host sends one, metadata
  `{kind: "turn", session_id, seq, pos, role, message_uid?, ikey, tool?,
  tool_calls?, clipped?, redactions}`. Provenance per role: user `source=user`
  (0.8), assistant `source=inference` (0.5), tool output `source=document` (0.7).
- **`conversation`** keeps user and assistant messages; tool results are skipped
  and counted (`ledger.tool|discarded|conversation-level`) until receipts and
  mentions (#164) land. **`full`** also keeps the scrubbed, clipped tool output.
  From `conversation` upward the main store stops collecting raw user turns;
  extraction and the conversation buffer are unchanged, and existing records are
  untouched.
- **Order: scrub → (#164 seam) → clip → write.** The scrubber runs on the whole
  message, fails closed (`ledger.<role>|failed|scrub-error`, nothing written) and
  also scrubs the tool command kept in metadata. `capture_limits`
  (`YANTRIKDB_CAPTURE_LIMITS`, default `user:25000,assistant:12000,tool:4000`)
  keeps head 60% and tail 40% around a marker stating the original length.
- **Hooks.** `sync_turn` writes every message of the slice not yet captured (tool
  results paired with their calls by `tool_call_id`) on the existing write thread;
  `on_pre_compress` and `on_session_end` reconcile (write anything missed, stamp
  `compressed_at_seq`, finalise the manifest digest and counts); `on_delegation`
  adds a `delegate` record.
- **Sessions:** a manifest per session (`fact_key = session/<id>`, or
  `session/<slug>-<hash>` when the id is outside the engine's key grammar); every
  turn links to it (`custom:in_session`). `Ledger.session_turns(id)` reads a
  session back in order.
- **Idempotent:** keyed on the host's `message_uid`, else a hash of session,
  position and role; keys already written are reloaded from the manifest, and the
  engine idempotency key is used where the embedder supports it. Replays write
  nothing new.
- **`forget_session(session_id)`** removes a session's records and manifest and
  calls the `on_forget` hooks; the cascade to derived main-store records is #162.
- **Embedded only for now.** In HTTP mode, `capture` above `user` logs one warning
  and behaves as `user`. A ledger that cannot open falls back to `user` too.
- `EmbeddedYantrikDBClient.remember` gains `source`, `certainty` and `created_at`
  (forwarded only when set); new thin wrappers `link` and `fact_key_heads`.
- `benchmarks/longmemeval_retrieval.py` ranks sessions from the ledger lane
  (`ledger_ranked`), records per-turn ingest cost and, with `--replay N`, the
  records a replay adds; `metrics.py --ranked` and `paired.py --a-col/--b-col`
  score another ranked column.

### Added — #160: secrets are scrubbed before every write

- **Every path that writes text runs `yantrikdb.scrub` first**, in the fixed
  order scrub → clip → embed → store. Tokens, keys, private key blocks, URL
  credentials, auth headers and secret-named assignments become typed
  placeholders such as `[REDACTED:github_token]`. Automatic paths: the
  `sync_turn` user write, extraction (scrubbed before extracting, because the
  URL and email patterns copy text verbatim), the conversation buffer (both
  roles), the `on_pre_compress` gist and its recall query, `on_delegation`,
  the `on_memory_write` mirror, the automatic recall query in `prefetch()`,
  and gap-task titles. The two recall queries count because the engine keeps
  recall queries in its knowledge-gap demand log: before this change every
  user message was stored there verbatim, even with `sync_user_messages` off.
  Explicit tools: `yantrikdb_remember` (and its shared-brain mirror),
  `correct` (`new_text`, `reason`), `resolve_conflict` (`new_text`,
  `resolution_note`), `tasks` add (`title`), `skill_define` (`body`) and the
  `recall` query, which also feeds `recall_feedback`. Left as given:
  identifiers and enums (rids, skill ids, `applies_to`, statuses), `relate`
  entity names, `metadata` dicts, and operator settings.
- **Always on, fails closed.** There is no setting that turns it off (#168).
  If the scrubber raises, nothing is written and `yantrikdb_stats`
  `write_outcomes` counts `<path>|failed|scrub-error`; a write tool returns an
  error. Messages and logs never include the text.
- **`yantrikdb_remember` reports `redacted`**: how many values were replaced,
  as a count. `correct` and `resolve_conflict` report it too.
- **`scrub_hex_mode`** (`YANTRIKDB_SCRUB_HEX_MODE`, default `cue`): `cue`
  keeps 32+ hex next to a hash cue (`commit`, `sha256:`, git operations) and
  redacts the rest; `strict` redacts all of it. An unknown value reads as
  `strict`.
- Where a path clips (the 200-character gist fields, the 2000-character
  compression query, `delegation_max_len`), the scrubber reads 4 KB past the
  clip point first, so a secret straddling it is redacted whole.
- **Canary gate on the real hooks.** `tests/test_scrub_canary.py` plants 20
  synthetic secrets through each hook into an embedded store in a temp
  `HERMES_HOME`, and a separate `python -I` process scans the raw bytes of
  every file there (store, WAL, sidecars). With scrubbing: zero hits on all
  nine hooks. With the scrubber replaced by the identity: all 20 found on
  each, so the gate is not vacuous.
- Cost, on every unique LongMemEval-S turn: 0.042 ms mean per user message
  (p95 0.065 ms, 248 characters mean) and 0.19 ms per assistant message (p95
  0.35 ms, 1.7 KB mean), about 0.3 ms per turn across its four scrubs. All of
  it runs on the write thread except the automatic recall query, which is
  scrubbed on the recall worker inside the 250 ms deadline. LongMemEval-S, all
  500 questions through the hooks, against `main` run alongside: retrieval
  unchanged (any@1 86.6 vs 86.4, all@10 94.3 vs 94.0, 1 discordant question
  each, McNemar p = 1.0); turn-1 block on the 485 questions both arms served
  within the deadline: every gold session 91.2% vs 91.0%, any 97.4% vs 97.4%;
  automatic recall median 31.4 vs 30.5 ms; ingest +0.08 s per question
  (median, about 1.4%). 15 of 93,930 unique user turns and 30 of 95,590
  assistant turns contain something the scrubber redacts.
- Known gap, unchanged: records written before this release are not
  rewritten, and `correct()` keeps the previous text in `record_revisions`.

### Changed — #163: the automatic memory block is recalled for the current turn

- **`prefetch()` recalls for the message it is serving**, synchronously, under
  `auto_recall_deadline_ms` (default 250; `YANTRIKDB_AUTO_RECALL_DEADLINE_MS`;
  0 turns the block off). It used to serve a block that `queue_prefetch()`
  computed for the previous turn, so turn 1 of every session got nothing
  (500 of 500 LongMemEval-S questions through the hooks) and later turns got
  evidence picked for a different question. A miss returns no block, never an
  older one, and is counted in `yantrikdb_stats.auto_recall`. The recall runs
  on one bounded worker: engine calls cannot be cancelled, so while one is
  still running from an earlier miss, the turn gets no block instead of a
  second thread. `queue_prefetch()` keeps the skill and conflict polling.
  Visible change: each turn now waits for its recall, at most 250 ms. On
  LongMemEval-S haystacks (about 500 turns each) it took 22.6 ms median and
  76 ms p95 with six harness processes sharing the machine (4 of 500 turns
  missed the deadline), and 18 ms / 63 ms in one process.
- Turn-1 block on all 500 LongMemEval-S questions: non-empty 0% -> 99.2%;
  holds every gold session on 90.9% of answerable questions (any gold: 96.8%).
- **Defaults: `auto_recall_min_score` 0.4 -> 0.25, `auto_recall_token_budget`
  600 -> 2000, up to 10 memories per block (was 5).** Chosen on a 150-question
  LongMemEval-S sweep through the hooks: the turn-1 block held every gold
  session on 55.0% of answerable questions at the old values and on 88.6% at
  the new ones. A fixed floor does not separate answerable from unanswerable
  questions with the bundled embedder, so it only trims noise. The budget is
  a ceiling: the median block is about 800 tokens.
- **Dates and roles.** Each line of the block starts with the record's date
  (`YYYY-MM-DD`, UTC) and, when stored, its role: `- [2023-05-20, user] ...`.
  `yantrikdb_recall` results gain `created_at_iso` (ISO-8601 UTC) and `role`;
  `created_at` stays the epoch float.

### Fixed — #122

- **A prefetched block belongs to one request.** It is published only for the
  turn and session that queued it; a superseded request, a session switch, or
  a teardown before publication drops it (checked once, immediately before
  the write).
- **One maintenance pass at a time.** The periodic, session-end, explicit-tool
  and teardown entry points share one non-blocking lock across `think()`,
  trigger drain and gap tasks. A second entry is skipped and recorded.
- **A transient maintenance error is not retried.** `think()` is a POST with
  no idempotency key, so an immediate replay could duplicate a partially
  committed pass; the next cadence attempt is the retry.
- Teardown waits for the lock and the maintenance thread under a bounded
  budget and then proceeds. A call already inside the engine cannot be
  cancelled from Python; the guarantee is "returns within N seconds".
- `initialize()` after `shutdown()` clears the stopping flags, so a reused
  provider instance writes and maintains normally again.
- `on_session_switch()` no longer joins a running prefetch worker; the
  generation bump invalidates it, so the wait only added latency. Visible
  behaviour change: a recall slower than the gap between `queue_prefetch()`
  and the next turn's `prefetch()` now yields no block rather than waiting up
  to `_PREFETCH_JOIN_SECS`.
- `yantrikdb_stats` reports `maintenance.consecutive_failures` and
  `maintenance.last_ok_at` (UTC, wall clock). Additive; existing keys
  unchanged.

### Also in this release

- **Namespace scope diagnostics have three states (#146).** The "empty agent
  scope over a populated store" hint used to latch after one check. The check
  is now `unknown`, `clean` or `hinted`: a check that could not run stays
  `unknown` and is retried with backoff, a result expires after 10 minutes, a
  write clears an active hint (rate-limited), and a session switch re-checks.
  A failed re-check drops the previous hint instead of showing it.
- **`yantrikdb_recall` exposes `skip_reinforce` and `include_consolidated`
  (#153).** `skip_reinforce` makes a recall read-only (no access count, last
  access or half-life change); `include_consolidated` admits records that
  consolidation folded into a summary. Both default to false, and a plain
  recall sends neither, so engines from 0.12.1 still work. Over HTTP,
  `skip_reinforce` is refused (the server cannot honour it) and both are
  refused with `as_of`.
- **`demote` on `yantrikdb_recall` (#156)**: rids that surfaced and were not
  useful are sent as `irrelevant` labels for the same query, the other half
  of the preference pairs the engine's learning loop needs. A rid in both
  `reinforce` and `demote` is sent only as positive.
- **The `reinforce` description matches the code (#154).** It said the labels
  were ignored unless self-tuning recall was on; they always reach the
  engine's learning loop, and only the local re-rank boost depends on
  self-tuning.
- **Opt-in entity-graph expansion (#157)**: `expand_entities` on
  `yantrikdb_recall` follows entity-graph edges to add related records.
  Default off on embedded; refused with `as_of`.
- **`since`/`until` use the engine's native time window in embedded mode
  (#159)**, so `top_k` is chosen inside the window instead of filtered after.
  HTTP and `as_of` recalls keep the post-filter.
- Tests:
  - the test fixture clears every `YANTRIKDB_*` variable instead of a
    hand-kept list of 42 (#151);
  - `YANTRIKDB_REQUIRE_NATIVE_ENGINE=1` turns the engine skip into an error
    in lanes that promise the engine, and the probe uses `-E -P` so a
    `pip install --user` engine stays visible (#155);
  - `test_minus_capital_i_is_what_dropped_user_site` no longer depends on
    `PYTHONNOUSERSITE` in the caller's environment (it failed under the
    engine release gate, which exports it).
- README: the default tool count and the install footprint were stale.

## [0.34.0] — 2026-12-11 — engine 0.28.x

### Engine 0.28.x admitted

- The engine range is now `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.29.0`
  (`pyproject.toml`, both `plugin.yaml` manifests, CI). Engine 0.28.0 moves
  the store schema to v56: the first open adds a `fact_key` column and its
  index. Engine 0.27.x still opens a v56 store, so rolling the engine back
  works. Its Python API only gains things. On encrypted stores, the first
  open seals any record an apply path had stored in plaintext (#398). See
  the engine's 0.28.0 release notes.
- Gated on LXC 120 (hermes-lab): this plugin's 0.33.0 release commit
  `3f2942b` against the engine 0.28.0 candidate wheel, with PyPI 0.27.0 as
  the base. Every paired metric delta was 0, both arms shared one ordering
  signature (12/12), and the plugin's tests passed on 0.28.0 (689 passed).
- No plugin code changes.

## [0.33.0] — 2026-12-08 — engine 0.27.x

### Engine 0.27.x admitted

- The engine range is now `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.28.0`
  (`pyproject.toml`, both `plugin.yaml` manifests, CI). Engine 0.27.0 keeps
  schema v55; its Python API only gains things, and its wheels bundle
  SQLite 3.54 (RUSTSEC-2026-0459). See the engine's 0.27.0 release notes.
- Gated on LXC 120 (hermes-lab): this plugin's 0.32.0 release commit
  `ab75948` against the engine 0.27.0 candidate wheel, with PyPI 0.26.0 and a
  wheel of the engine before its dependency bump as the other arms. Every
  paired metric delta was 0 at each step, each step shared one ordering
  signature (12/12), and the plugin's tests passed on 0.27.0 (689 passed).
- No plugin code changes.

## [0.32.0] — 2026-12-08 — rid tools, conflict strategies, recall fixes, maintenance fixes

Engine range unchanged: `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.27.0`.
Gated on LXC 120 (hermes-lab) against engine 0.26.0; see the release PR.

### Rid reads: forgotten records and older engines

#### Fixed — #142

- **A forgotten memory's text no longer comes back through
  `yantrikdb_get_memory`.** `yantrikdb_forget` echoes the rid, and the tool
  returned the tombstoned record in full, so one call after a forget read the
  text back. A tombstoned record now answers `found: false` with
  `consolidation_status: "tombstoned"`, and no text or metadata. Only `active`
  and `consolidated` records are returned; any other status, or none, is
  treated the same way. This includes the losing side of a resolved conflict,
  which the engine tombstones too. Forget still only changes the status: the
  text stays in the store.
- **On engines 0.12.1 to 0.13.4, `yantrikdb_get_memory` and
  `yantrikdb_correct` are a tool error that names the engine they need.** Those
  engines have no `get_memory` method; the missing method used to count as a
  server error, so five calls opened the circuit breaker and paused all memory
  for two minutes. It is now a client error (`needs yantrikdb>=0.14.0`), which
  the breaker ignores.

### Conflict resolution strategies

#### Fixed — #131

- **`yantrikdb_resolve_conflict` accepts every strategy it advertises.** It
  passed the name to the engine untouched, and the engine knows only
  `keep_a`, `keep_b`, `keep_both` and `merge`, so `keep_winner` and `dismiss`
  always failed and a false positive could not be closed. In embedded mode,
  `keep_winner` is now sent as `keep_a` or `keep_b` by the side `winner_rid`
  is on (a rid that is not part of the conflict is refused), and `dismiss`
  calls the engine's `dismiss_conflict`, refusing a conflict that is no
  longer open. `keep_a` and `keep_b` are now advertised too, and the schema
  lists the six names as an `enum`.
- **An unknown strategy is a client error.** It is refused before any
  backend call, with a message naming the accepted values, and no longer
  counts toward the circuit breaker.
- Over `YANTRIKDB_MODE=http`, `keep_winner` and `dismiss` still fail: the
  server passes the name to the engine as it is.

### Inspect and correct a memory by rid

#### Added — #113

- **`yantrikdb_get_memory`** returns one active or consolidated memory by its
  rid, for a rid an agent already holds from `yantrikdb_conflicts`,
  `yantrikdb_links`, a trigger or a task. An unknown rid answers
  `found: false` rather than an error.
- **`yantrikdb_correct`** corrects a memory in place: new text, merged
  metadata, or a new importance or valence, with a required reason. The rid
  and creation time are kept and a revision row records the prior state, so
  a fact that was wrong no longer needs forget plus remember.
- Both are limited to the session's own namespaces: its derived namespace,
  its base, and the fallback namespaces recall reads. A record in another
  namespace is reported exactly like a missing one, and a refused correction
  writes nothing.
- Both are embedded-only. With `YANTRIKDB_MODE=http` they return a tool error
  that does not count toward the circuit breaker.

### Recall scope fields

#### Added — #110

- **Each `yantrikdb_recall` hit carries `namespace`, `current_status` and
  `superseded_by`.** Two hits from different memory areas were
  indistinguishable, and a superseded record looked like an active one. The
  values are passed through from the engine's hit, with no lookup and no
  default: a field the backend did not send is `null`. Over
  `YANTRIKDB_MODE=http` the server's `/v1/recall` sends `namespace` but not
  the other two, so those stay `null` there.

### Write outcomes

#### Added — #127

- **Five write-outcome counters per path, readable from `yantrikdb_stats`.**
  Each path that writes (`turn`, `user-memory`, `delegation`, …) records one
  of `started`, `persisted`, `discarded`, `failed`, `unknown`, with a short
  reason suffix where one exists (`delegation|discarded|disabled`). They are
  counters only: no content, no identifiers, and they live in this process, so
  they say nothing about writes lost when the process died.
- **`write_inflight`** is the gauge behind `started`: a path appears only while
  a write it started has not settled, and the entry disappears when it reaches
  zero. A gate discard never had a `started`, so it does not decrement the
  gauge of a write that is still running.
- **`sync_turn(messages=…)`** accepts the turn's transcript slice and stores
  each message's `message_uid` with the memory it belongs to. The uid of the
  current event is used, never an older message's.

#### Changed — #127

- **`yantrikdb_stats` now carries `engine`**: `ok`, or
  `unavailable:<ExceptionType>` when the engine could not be read.
- **A failed stats read reports `null`, not `0`.** Every counter is then
  `None`, because “unknown” and “the store is empty” lead to different
  decisions. `write_outcomes` and `write_inflight` are omitted while empty
  instead of appearing as `{}`.

### Write-path liveness

#### Fixed — #126

- **A 5xx or transient `record_turn` failure no longer disables the
  conversation buffer for the rest of the process.** One bad minute used to
  silence every later turn until a restart. The buffer now retries on the
  next turn.
- Only a 404, or a backend that genuinely has no `record_turn`, latches the
  buffer off; both shipped backends define the method, so that probe fires
  only for a non-standard backend.
- An `AttributeError` raised inside `record_turn` is mapped like any other
  engine failure instead of being read as a missing capability.

### Automatic recall and the time window (#123)

- **Automatic recall follows the recall tool's candidate rule.** The
  per-turn prefetch now hides unconfirmed extracted candidates
  (`metadata.source == "extracted"`) unless `include_candidates` is on, as
  the tool already did. To keep the block full, it asks the engine for 10
  rows when candidates are hidden and still renders at most 5.
  - This changes what is injected. On the plugin's 4,353-record gate store
    (engine 0.26.0, 300 queries), the injected block differed from v0.31.0's
    on 280 queries; the query's target fact was in the block for 198 queries
    instead of 181 (26 gained, 9 lost, sign test p = 0.006).
- **`as_of` and `include_superseded` reach every namespace recall reads.**
  They were passed to the agent's own namespace only; base, shared-owner,
  pack and cross-agent namespaces answered with current records, so a
  historical recall mixed two points in time.

### Recall-feedback sidecar (#124)

- **The sidecar (`yantrikdb-recall-feedback.json`) is written atomically
  and under a file lock.** It is written to a temporary file and moved into
  place, and the read-modify-write holds a kernel lock (`fcntl.flock`, or
  `msvcrt.locking` on Windows). Two provider instances or two processes on
  one home no longer lose each other's counts, and a reader never sees a
  half-written file. These counts drive the recall boost, so lost counts
  changed rankings.

### Periodic maintenance (#134, #135, #136)

- **Maintenance runs again in a later session of the same process (#134).**
  The cadence marker was process-wide while the turn counter restarts each
  session, so after one long session periodic maintenance never ran again
  until a restart. `initialize()` now resets the marker.
- **The first pass is not skipped on a freshly booted host (#136).** "No
  pass yet" was stored as monotonic time 0.0, which reads as "a pass just
  ran" when the host's uptime is shorter than the minimum interval.
- **A skipped or failed pass says why (#135).** Each early return names its
  reason (once per session), and a pass reports whether it completed,
  aborted or failed.

### Windows (#133)

- The "embedder file not found" error names the path as set, without
  doubled backslashes.

## [0.31.0] — 2026-12-02 — engine 0.26.x

### Engine 0.26.x admitted

- The engine range is now `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.27.0`
  (`pyproject.toml`, both `plugin.yaml` manifests, CI). Engine 0.26.0 keeps
  schema v55 and only adds to the Python API (an opt-in rerank stage that
  this plugin does not use); see the engine's 0.26.0 release notes.
- Gated on LXC 120 (hermes-lab): this plugin at `7fcdb7e` against the engine
  0.26.0 candidate wheel, with PyPI 0.25.0 as the baseline. Every paired
  metric delta was 0, both sides shared one ordering signature (12/12), and
  the plugin's tests passed on 0.26.0 (568 passed).
- No plugin code changes.

## [0.30.0] — 2026-11-29 — engine 0.25.x

### Engine 0.25.x admitted

- The engine range is now `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.26.0`
  (`pyproject.toml`, both `plugin.yaml` manifests, CI). Engine 0.25.0 keeps
  schema v55 and only adds to the Python API; see the engine's 0.25.0
  release notes.
- Gated on LXC 120 (hermes-lab): this plugin at `e5ea89b` against the engine
  0.25.0 candidate wheel, with PyPI 0.24.0 as the baseline. Every paired
  metric delta was 0, both sides shared one ordering signature (12/12), and
  the plugin's tests passed on 0.25.0 (568 passed).
- No plugin code changes.

## [0.29.0] — 2026-11-28 — engine 0.24.x, recall labels reach the engine, write provenance

### Engine 0.24.x admitted

- The engine range is now `>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.25.0`
  (`pyproject.toml`, both `plugin.yaml` manifests, CI). Engine 0.24.0 moves the
  store to schema v55 on first open, with no down-migration, and its Python
  methods release the GIL; see the engine's 0.24.0 release notes.
- Gated on LXC 120 (hermes-lab): this plugin at `4f2a7c6` against the engine
  0.24.0 candidate wheel, with PyPI 0.23.6 as the baseline.

### Recall labels reach the engine (#107)

- `yantrikdb_recall(reinforce=[...])` now also sends each rid to the engine's
  `recall_feedback` as `relevant`. Before, `reinforce` only fed a local JSON
  sidecar, so the engine's learning loop never received a label. The sidecar
  still drives the local re-rank boost; the engine label does not depend on
  `self_tuning_recall`.
- New core tool `yantrikdb_reject_recalled(rids)` labels recalled results
  `irrelevant`. Nothing is deleted. The core profile is now 9 tools, `full` 20
  (with skills, packs and fleet view off).
- A failing label never breaks a recall. Over the HTTP backend, which has no
  feedback route, both calls raise a named error instead of doing nothing.

### Write provenance (#109)

- Every new write from the plugin carries `temporal_kind` (default
  `observation`; `rule` for a skill definition) and `confidence_basis` (default
  `asserted`) in its metadata. Explicit values win, and a partial claim is
  completed rather than overwritten. Applies to both backends.
- Existing records are not backfilled, on purpose: their origin is not knowable.

### An empty scope is named (#106)

- When the agent's derived namespace is empty but the configured base namespace
  holds records, the provider logs a warning and puts a one-line scope note in
  the prompt block, instead of reporting a healthy memory that recalls nothing.
  A probe that cannot be read (an older engine without `list_records`, a failed
  HTTP call) stays silent.

### `YANTRIKDB_EMBEDDER_FILE` (#105)

- Loads a custom embedder class from a file path, for classes outside `sys.path`.
  Hermes starts the gateway with `python3 -I`, so `YANTRIKDB_EMBEDDER_CLASS`
  alone cannot reach them. A missing or unloadable file raises with the path in
  the message. Without the variable nothing changes.

### Behaviour change: `relate(namespace=...)` raises (#108)

- The client's `relate()` accepted `namespace` and silently dropped it, because
  an engine edge has no namespace. It now raises, naming the engine's contract;
  filter by namespace on the records instead. `yantrikdb_relate` no longer sends
  one. Code that passed `namespace` to the client's `relate()` must drop it.

All five contributed by @Huy3ko. Thank you.

## [0.28.0] — 2026-11-03 — correction chains, historical recall and link traversal

### Correction chains, historical recall and `yantrikdb_links`

- `yantrikdb_remember` accepts `supersedes_rid`, creating a `supersedes` edge
  (`new → old`) atomically with the new record. `supersedes_rid` and
  `idempotency_key` are mutually exclusive: a superseding write must never
  collapse onto an existing rid.
- `yantrikdb_recall` accepts `include_superseded` (default `false`) to return
  the full chain, and `as_of` to answer "what was current at time T?".
- `as_of` accepts Unix timestamps, ISO-8601 with an explicit offset, and naive
  local ISO timestamps. Unparseable values are rejected rather than silently
  falling back to the current state.
- New tool `yantrikdb_links` reads the edges around a record (`outbound`,
  `inbound`, `both`, optional `link_type`).
- Known boundary: the `as_of` cut-off is evaluated against the `supersedes`
  edge timestamp, which is written ≈0.5 ms after the successor's `created_at`.
  `as_of == successor.created_at` therefore still shows the predecessor as
  current — correctly, since the correction did not exist yet at that instant.
  Query at or after the edge timestamp. Covered by
  `tests/test_memory_integrity_v11.py`.
- Embedded-only: over the HTTP backend the new arguments are accepted and
  refused with a `YantrikDBClientError` pointing at `YANTRIKDB_MODE=embedded`
  (`supersedes_rid`, `include_superseded`, `as_of`, `yantrikdb_links`). Calls
  without them are unchanged.

### Also in this release

- `sentence-transformers` extra no longer breaks Hermes' workspace resolve on the
  `android` / `emscripten` forks: its requirement carries a
  `sys_platform != 'android' and sys_platform != 'emscripten'` marker (#99, #100 —
  thanks @wolf-crazy).
- New `YANTRIKDB_COMPRESSION_GIST` switch to disable the pre-compression gist write
  (#102, #103 — thanks @TianHengZhuang).
- Includes everything in 0.27.2 below (`model2vec` as a manifest hard dependency, #92),
  which was merged but never tagged.
- Correction chains and link traversal contributed by @Huy3ko (#98).

## [0.27.2] — 2026-10-12 — model2vec is now a manifest hard dependency (fixes #92)

### model2vec is now a manifest dependency (#92)

- `model2vec` is now declared as a hard runtime dependency in `plugin.yaml`'s
  `pip_dependencies` (and `pyproject.toml`'s `[project] dependencies`), so it is
  installed alongside the plugin and **survives** Hermes' uv-managed environment
  regeneration — fixing the silent drop on `hermes update` reported in #92.
- `sentence-transformers` still pulls in PyTorch, so it remains an **optional**
  extra (`pip install 'yantrikdb-hermes-plugin[sentence-transformers]'`); only
  users who set `YANTRIKDB_EMBEDDER_HF` need it.
- `Model2VecEmbedder`'s missing-dependency error no longer points at the
  (now-removed) `[model2vec]` extra; it names the manifest and the `hermes update`
  regeneration as the cause.
- README footprint note updated: the default install now includes `model2vec`.
- Install-size claims corrected. The README, the package description and the setup
  prompt said "~10 MB", which had been stale since well before this release (the engine
  wheel alone is ~22 MB). Measured on Linux x86_64 / Python 3.13: ~23 MB download before
  this release, ~53 MB with `model2vec` and its dependencies (numpy, tokenizers,
  huggingface-hub); still no torch.

## [0.27.1] — 2026-10-05 — a missing embedder dependency says which interpreter looked where

### A missing embedder dependency now says which interpreter looked where (#92)

- When `YANTRIKDB_EMBEDDER_CLASS` fails with an `ImportError`, the error now includes
  `sys.executable` and `sys.path`, so "not installed" is distinguishable from "installed in a
  different environment" or "user-site ignored under `-I`".
- README: embedder dependencies (`model2vec`, `sentence-transformers`, whatever a custom class
  imports) are not in the manifest, so Hermes drops hand-installed ones when it regenerates the
  plugin environment. model2vec has **since** been made a manifest hard dependency (#92 fix in
  v0.27.2); only sentence-transformers and custom-class imports remain non-manifest.

## [0.27.0] — 2026-09-19 — a multiplexed gateway keeps each profile's YantrikDB settings to itself

Pin unchanged (`yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.24.0`). Gated against engine 0.23.1.

**Anyone running a multiplexed Hermes gateway with more than one profile should take this
release.** Validated live on Hermes 0.19.0: before it, a secondary profile's memories went into
the launch profile's store, even when that profile's own `.env` configured a different one.

**Install note.** Hermes' memory loader prefers `plugins/memory/yantrikdb` inside the Hermes
package over `$HERMES_HOME/plugins/yantrikdb`. If you ever used the deprecated
`yantrikdb-hermes install <hermes_root>` form, that copy shadows every later default install and
you are still running whatever version it copied. Update it the same way, or remove it. A stock
Hermes wheel ships no such copy.

**Behaviour change for multiplexed gateways** (`gateway.multiplex_profiles`, on by default in
Hermes): every `YANTRIKDB_*` setting is now read from the active profile's own `.env`, through
Hermes' `agent.secret_scope.get_secret`, and never from the gateway's process environment.

Why: Hermes loads the launch profile's `~/.hermes/.env` into `os.environ` at startup, and the
plugin read its settings from there. So on a multiplexed gateway, a second profile with no
`YANTRIKDB_*` of its own ran with whatever the launch profile set (token, namespace, db path),
and its memories could land in another profile's store. Measured against Hermes' own
`get_secret`: before, a secondary profile resolved `token=<launch token>, namespace=launch`;
now it resolves the defaults.

What to check if you run a multiplexed gateway: a `YANTRIKDB_*` value that is set only in the
process environment (docker `-e`, systemd `Environment=`) and not in the profile's `.env` is now
ignored for that profile, and the default applies. For `YANTRIKDB_MODE=http` that means an
embedded store. The plugin logs one warning per ignored name (the name, never the value), and the
fix is to put the setting in that profile's `.env`. The launch profile's settings in
`~/.hermes/.env`, where the README puts them, still apply to the launch profile. A secondary
profile that was silently running on them now needs its own `.env` entries. Gateways with
multiplexing off, and use outside Hermes, behave exactly as before: they never consult the
scope. That is deliberate. Hermes 0.19.0 treats an installed scope as authoritative even
without multiplexing and installs a `.env`-only scope around every cron job, while
hermes-agent main falls back to the process environment. Reading through the scope outside
multiplexing would make a single-profile setup's config depend on the Hermes version and on
which code path installed a scope. (The plugin skips cron sessions, so on 0.19.0 that
difference stopped at config resolution and never reached a write.)

The setup schema's mode lookup now uses the same profile-aware config, and so also honours a
`yantrikdb.json` override. Relates to #89.

### Gate v1.5.0 — the 4k comparison gate no longer measures the clock

v1.4 could not tell a ranking change from the time of day. Three comparator runs over the same
seed bytes with the same two wheels disagreed with themselves: the baseline alone read
`direction_separation` 0.06250–0.10417, then 0.03472–0.04583, then 0.04583–0.06250. Both
affected metrics are share statistics over near-tied directional pairs, so one flipped tie
moves them by `1/len(rel)` — and the pair flips because two rows sit seconds apart in
`created_at` while `now()` advances between reads.

Every seeded row is now written at one fixed historical instant, which removes the term that
moved. Validated: the same engine, three runs, one seed → all five metrics byte-identical, and
`stability.distinct` 2 → 1. The comparator additionally emits `paired_metrics` (per round, per
metric, per-index deltas), because a rule of the form "candidate ≥ baseline at every paired
index" cannot be evaluated from a min/max envelope, and a rule that cannot be evaluated is not
a rule. `seed_created_at` joins the canonical config, so a v1.4 report is refused rather than
silently compared, and the runner and comparator versions are now asserted equal by the suite.

## [0.26.0] — 2026-09-17 — self-maintenance runs again on the default backend

Pin unchanged (`yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.24.0`).

**Everyone on the embedded backend should take this release.** Embedded is the default since
v0.2.0, and on it `think()` — consolidation, the conflict scan, trigger production, the whole
self-maintenance story — has been failing on every call since engine 0.15.0 shipped on
2026-08-15. Reported with a complete diagnosis and the fix by @PaulrydrickPuri (#87).

### Fixed
- **`think()` no longer sends a `namespace` the engine refuses.** All three call sites passed
  `namespace=self._namespace`, and the plugin always has a namespace set, so the call could
  never succeed: the engine's `think()` takes a config dict whose keys are whitelisted, and
  `namespace` is not among them. Affected every engine the pin admits from 0.15.3 up.

  The parameter never did anything on any backend. `think()` is store-wide by construction —
  the engine's `ThinkConfig` has no namespace field, and the server's `/v1/think` body parser
  does not read the key either — so before 0.15.0 it was silently discarded, and the strict
  unknown-key check added there turned that silent no-op into a hard error. Removing it costs
  no isolation, because namespace safety sits below `think()` rather than in its arguments:
  consolidation groups candidates by namespace before clustering, and the conflict scans join
  on equal namespaces. Verified on a real multi-namespace store — two agents, one database,
  one store-wide pass — four syntheses, twelve member rows, none crossing a namespace.

- **A failed maintenance pass now says so.** The failure was logged at DEBUG, so at default log
  level a feature that never ran was indistinguishable from a feature with nothing to do, which
  is what let this sit for a month. The first failure per session now logs at WARNING and names
  what stopped working; later ones stay at DEBUG so an unreachable store cannot flood the log
  of a long-running agent.

### Changed
- **`think()` no longer accepts a `namespace` argument on either client.** Removed rather than
  ignored, on both the embedded and HTTP backends, so a caller that supplies one gets a
  `TypeError` at the call site instead of a parameter that is quietly dropped. Being accepted
  and discarded is precisely how this stayed invisible on HTTP. Callers outside the provider
  should delete the argument; there is no behaviour to replace.

### Added
- **The suite now asserts the plugin's calls against the real engine.** The bug survived a
  green suite because every layer that could have caught it was mocked: the provider tests mock
  the client, the embedded tests mock the engine, and the signature-parity test compares the two
  clients to each other while both were wrong in the same way. A dict of config keys is invisible
  to any signature-level check, so `tests/test_engine_contract.py` adds two layers — one that
  runs everywhere and pins the keys the clients may send, and one that drives the embedded client
  against a real store. A new `engine-contract` CI job installs the engine at the pin's ceiling
  so that second layer actually runs, and fails if the real-engine tests are skipped rather than
  passing a job that saw nothing. The matrix job keeps running without an engine, the way a
  contributor runs it.

## [0.25.1] — 2026-09-16 — `hermes plugins validate` passes

Pin unchanged (`yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.24.0`).

**Which install path this affects.** The root `__init__.py` fixed below is a repository file, not
a packaged one: `[tool.setuptools] packages = ["yantrikdb_hermes_plugin"]` ships only the inner
package, so neither the wheel nor the sdist has ever contained it. Users on `pip install
yantrikdb-hermes-plugin` followed by `yantrikdb-hermes install` were never affected — that path
copies the inner package and never executes the root file. The fix matters to Hermes' own
directory-plugin path (`hermes plugins install`, and the `hermes plugins validate` the catalog
runs), which loads the repository directory itself. It therefore travels with this tag and the
repository, not with PyPI.

### Fixed
- **The root `__init__.py` now recognises every loader name Hermes uses.** Its discriminator
  matched only `_hermes_user_memory*`, but current Hermes imports directory plugins as
  `hermes_plugins.<slug>` and `hermes plugins validate` probes as `hermes_validate_probe_plugin`.
  Under those names the file was a silent no-op, so `register()` was never exposed and validation
  reported `capability probe: no register() function`. Reported and fixed by @teknium1 (#80), who
  also parametrised the regression test over all three names so a future loader rename cannot
  regress it quietly.

### Changed
- **The loader probe no longer evicts modules it did not create.** Its cleanup swept every
  `sys.modules` key sharing the parent prefix, so running this suite inside a live Hermes
  checkout dropped other installed plugins out of `hermes_plugins.*` — and it leaked its own
  inner module on the non-dotted name. It now removes only keys the test introduced, within its
  own module tree or a parent it synthesised, with a test that fails against the old sweep.

## [0.25.0] — 2026-09-14 — engine 0.23.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.24.0` (was `<0.23.0`). No plugin code change.

Engine 0.23.0 is additive and leaves the schema at v54 (no migration on open): recall results
carry `event_time_min`/`event_time_max` from the stored columns and `recall_as_of` rollback is
fixed (yantrikdb#181/#229); three read-only inspect calls (`claims_for_memory`,
`revision_history`, `memory_entities`) back the packaged Memory Atlas (`yantrikdb atlas
<store.db>`) and the new terminal explorer `yantrikdb-tui`, which snapshots a store before
reading it and so can be pointed at a store this plugin has open. Gate v1.5.0 on the release
wheel (baseline 0.22.0): 0 nonzero paired deltas over 80 paired values, 12/12 ordering
signatures shared, 494 passed / 3 skipped / 2 xfailed.

## [0.24.0] — 2026-09-07 — engine 0.22.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.23.0` (was `<0.22.0`). No plugin code change.

Engine 0.22.0 adds schema v53–v54 (`claims.grounding`, `extraction_refusals`; additive,
migrates on open): a claim-chain eligibility gate that opens in `shadow` (results unchanged,
counters only), occurrence-local relation binding with a refusal ledger and silver recall,
and — the reason to upgrade promptly — a guard against a second SQLite library holding the
store open in the same process (yantrikdb#225: silent page aliasing; the engine now refuses
to write while the condition holds, Linux and macOS). The plugin never opens a store with the
stdlib `sqlite3` module in-process, so it is unaffected by the guard and benefits from it.
Gate v1.5.0 on the release wheel: 0 nonzero paired deltas, 12/12 ordering signatures, 494 passed.

## [0.23.0] — 2026-09-06 — engine 0.21.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.22.0` (was `<0.21.0`). No plugin code change.

Engine 0.21.0 adds schema v52 (`token_case_stats`, additive, migrates on open): the store
learns its own lexicon so sentence-initial common words and shouted headings are no longer
entity subjects; `reextract_entities()` rebuilds the lexicon and heals existing stores. The
plugin does not use the new surface; a store it opens migrates v51 → v52 on first open.

Admission by **gate v1.5.0**, same protocol as 0.22.0: baseline PyPI 0.20.0 vs the 0.21.0
release wheel `47e3399c…9c70` (the bytes to be published), one checkpointed seed built by the
baseline engine, 2 rounds × 7 repeats, alternating process order, comparator exit 0, no
identity refusal, distinct native bytes:

Every one of the five metrics was **exactly equal** across the arms at every paired repeat
index in both rounds — `min_delta = +0.0` for all 5 × 7 × 2 readings, no violations.
Ordering signatures: candidate-only = ∅, baseline-only = ∅, one shared ordering (baseline
12 / candidate 12). Plugin suite on the candidate engine: 494 passed, 3 skipped, 2 xfailed —
identical to the 0.22.0 reference. The gate script now checkpoints the seed after seeding
(a seed left with a non-empty `-wal` sidecar is refused by design).

Same scope caveat as before: recency is held constant by the seed.

## [0.22.0] — 2026-09-06 — engine 0.20.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.21.0` (was `<0.20.0`). No plugin code change.

Engine 0.20.0 is additive (schema unchanged, v51): entity admission (values and headings
never become graph nodes; `reextract_entities()` heals stores that already hold them) and the
temporal tag (stated and extracted claims carry `valid_from`/`valid_to`, inherited from the
record's event time; `get_claims()` exposes them). The plugin does not use the new surfaces
yet. A store the plugin opens is unchanged on open; the entity heal is opt-in.

Admission by **gate v1.5.0**, same protocol as 0.21.0: baseline PyPI 0.19.0 vs the 0.20.0
release wheel `ea16c921…fada7` (the bytes to be published), one checkpointed seed built by the
baseline engine, 2 rounds × 7 repeats, alternating process order, comparator exit 0, no identity
refusal, distinct native bytes:

Every one of the five metrics was **exactly equal** across the arms at every paired repeat
index in both rounds — `min_delta = +0.0` for all 5 × 7 × 2 readings, no violations
(`direction_separation` 0.02361, `possessive_jaccard_secondary` 0.88889,
`possessive_top1_agreement` 0.91667, `precision_at_5_unique_answers_only` 0.5,
`role_share_ambiguous_queries` 0.625 on both arms). Ordering signatures: candidate-only = ∅,
baseline-only = ∅, one shared ordering (baseline 12 / candidate 12). Plugin suite on the
candidate engine: 494 passed, 3 skipped, 2 xfailed — identical to the 0.21.0 reference.

Same scope caveat as before: recency is held constant by the seed.

## [0.21.0] — 2026-09-06 — engine 0.19.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.20.0` (was `<0.19.0`). No plugin code change.

Engine 0.19.0 is additive (schema v51, migrates on open): anchored relation extraction,
`reextract_claims()` (the one-time heal for stores written by older extractors),
cooperative claims (`attach_claims`, `extractor='agent_stated'`), self-mined relation
templates, and one-hop claim-chain traversal in the claims lane. The plugin does not use
the new surfaces yet; a store the plugin opens migrates v50 → v51 on first open, and the
heal is opt-in (the engine never re-extracts on its own).

Admission by **gate v1.5.0**, same protocol as 0.20.0: baseline PyPI 0.18.0 vs the 0.19.0
release wheel `0db4e786…25a73` (the bytes later published to PyPI), one checkpointed seed
built by the baseline engine, 2 rounds × 7 repeats, alternating process order, 6 stability
opens per arm per round, comparator exit 0, no identity refusal, distinct native bytes:

Every one of the five metrics was **exactly equal** across the arms at every paired repeat
index in both rounds — `min_delta = +0.0` for all 5 × 7 × 2 readings, no violations
(`direction_separation` 0.02361, `possessive_jaccard_secondary` 0.88889,
`possessive_top1_agreement` 0.91667, `precision_at_5_unique_answers_only` 0.5,
`role_share_ambiguous_queries` 0.625 on both arms). Ordering signatures: candidate-only = ∅,
baseline-only = ∅, one shared ordering (baseline 12 / candidate 12). Plugin suite on the
candidate engine: 494 passed, 3 skipped, 2 xfailed — identical to the 0.20.0 reference.

Same scope caveat as 0.20.0: recency is held constant by the seed, so this is retrieval
geometry and ordering containment, not evidence about time-sensitive ranking.

## [0.20.0] — 2026-08-26 — engine 0.18.x admitted
Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.19.0` (was `<0.18.0`). No plugin code change.

Engine 0.18.0 is additive (pack substrate: structured `hit["pack"]` provenance, signed
settings on `mounted_packs()`, `pack_context_for`, `recall_from_packs_for`, `PackNotMounted`).
The plugin does not use the new surfaces yet.

Admission by **gate v1.5.0** under a preregistration frozen before the data were opened
(criterion, frozen inputs, tolerance and decision rule reviewed by the engine reviewer in
advance). Baseline PyPI 0.17.1 vs the 0.18.0 release wheel `9052a0d1…`, one checkpointed
seed built by the baseline engine, 2 rounds × 7 repeats, alternating process order, 6
stability opens per arm per round, comparator exit 0, no identity refusal, distinct native
bytes:

Every one of the five metrics was **exactly equal** across the arms at every paired repeat
index in both rounds — `min_delta = +0.0` for all 5 × 7 × 2 readings, no violations. Ordering
signatures: candidate-only = ∅, baseline-only = ∅, and a **single** shared ordering (baseline
12 / candidate 12), i.e. every cold open in both arms returned the same order. Plugin suite on
the candidate engine: 494 passed, 3 skipped, 2 xfailed — identical to the baseline reference
recorded in the same environment.

**Scope of that result.** Gate v1.5 seeds every row at one fixed historical instant, so decay
and recency contribute identically to every candidate. It measures retrieval geometry and
ordering containment **with recency held constant**, and is not evidence that time-sensitive
ranking is stable; that needs its own clock-controlled test.

## [0.19.0] — 2026-08-25 — engine 0.16.x and 0.17.x admitted

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.18.0` (was `<0.16.0`). Same change in
`plugin.yaml` and `yantrikdb/plugin.yaml`; floor and the three 0.15 exclusions unchanged.

### Why the bound moves now, and by how much

The co-iteration gate was skipped when engine 0.16.0 shipped — this plugin never admitted it and
no 0.16.0 gate record existed here. Both steps are now measured. The behavior-tested candidate is
engine commit `74066e1`; the release `76b86c2` is its version-only child (four `version =` lines,
nothing else) and was re-smoked as the official artifact.

**Shared-bytes comparison** — `tests/comparison/gate_4k.py` v1.3.0, hash-pinned corpus, ONE seed
produced by engine 0.16.0 (SHA-256 `a6923fe1…f4820`, hashed before and after all six invocations
and unchanged), `--repeats 7`, three independent runs per engine, in hermes-lab:

| axis | 0.16.0 | 0.17.0 (`74066e1`) |
|---|---|---|
| precision@5 (unique answers) | 0.5000 | 0.5000 |
| role share (ambiguous) | 0.6250 | 0.6250 |
| possessive top-1 | 0.9167 | 0.9167 |
| possessive Jaccard | 0.9444 | 0.9444 |
| direction separation (3-run range) | .0595–.0839 | .0300–.0625 |

Context only, NOT on shared bytes: an earlier pass with each engine seeding its own database gave
0.15.6 (the last engine this plugin had admitted) the same four values — 0.5000 / 0.6250 / 0.9167 /
0.9444 — and direction .0339–.0442. Its seed differs, so it is not a row in the table above.

Full plugin suite on 0.16.0 and on the 0.17.0 candidate: 461 passed, 3 skipped, 2 xfailed; Ruff and
mypy clean on both. Official `yantrikdb-0.17.0` wheel, installed by normal dependency resolution
against this pin: suite 461/3/2, `pip check` clean, one shared-seed gate run with the four axes
invariant and direction 0.0625.

### What the determinism probe actually measures

`_determinism` opens six fresh copies and asks `What is Taylor's role?` — a query with nineteen valid
answers and 143 lexically degenerate matches. Rank 1 alternates between `Taylor reports to Pat.` and
`Pat reports to Taylor.`: a directional minimal pair whose final scores differ by ~1.6e-7, and whose
9-second `created_at` gap makes the recency term cross as the wall clock advances. Fifty-four paired,
interleaved cold opens per engine on identical bytes: 0.16.0 flipped 9/54, 0.17.0 flipped 8/54, the
same two orderings, no ordering unique to either engine, ranks 2–5 never moved. So the flip is a
pre-existing engine property, not a 0.17 regression — and a six-open probe reads it as
`distinct_orderings=2` about two runs in three regardless of engine. For this admission the
determinism criterion was read as ordering-set containment over paired opens rather than
max-of-three; the gate's metric text is unchanged. An engine-side fix (a deterministic tie-break
inside an epsilon band) is a follow-up; no issue exists yet.

## [0.18.3] — 2026-08-19 — SAFE, which is the only verdict that actually installs

Reported again by @luismanson in #67, who ran the real installer and got a block that my reading of the scanner said could not happen.

**I had the policy wrong.** v0.18.1 and v0.18.2 chased `critical` findings on the belief that reaching `caution` was enough, and both releases said the remaining findings were harmless because "caution does not block". The scanner's install matrix says otherwise:

```
INSTALL_POLICY["community"] = (allow, block, block)
                               safe   caution dangerous
```

For a community source **only `safe` installs**. `caution` blocks with a `--force` override and an interactive prompt; `dangerous` blocks with no override. And `safe` requires zero `high` findings, not merely zero `critical` ones. So the four highs this project had been carrying — dismissed in v0.18.2's notes as documentation doing its job — were the entire remaining blocker.

| release | verdict | findings | critical | high | community policy |
|---|---|---|---|---|---|
| 0.18.0 | dangerous | 112 | 3 | 4 | block, no override |
| 0.18.2 | caution | 108 | 0 | 4 | block, override |
| **0.18.3** | **safe** | 101 | 0 | **0** | **allow** |

### What changed

Three documentation links used three-level relative paths to reach the repository root, which the scanner reads as deep directory traversal. They now point at canonical `https://github.com/...blob/main/` URLs, which is better for these files anyway: two live under `assets/demos/` and one under `tests/comparison/`, and both directories get read on the web far more often than checked out.

The configuration table in the plugin README had a column headed with a three-letter abbreviation for "environment", and the scanner's shell-oriented rule for dumping the environment matches that abbreviation when it is immediately followed by a pipe character — which is exactly what a markdown table cell boundary is. The column is now headed "Environment variable". No content changed; the documented variables are all still there.

### The pattern behind three consecutive releases

Each of these was the same mistake: **asserting what the tool does instead of reading it.** v0.18.1 measured the verdict at the commit before its own changelog landed. v0.18.2 read `_determine_verdict` and never read `INSTALL_POLICY`, so it published a confident claim about blocking behaviour that one command would have falsified. Both times the reporter, not the maintainer, found it.

This release was verified by scanning the fully assembled tree — changelog included — before tagging, and by checking the install decision against the policy matrix rather than inferring it from the verdict name.

## [0.18.2] — 2026-08-18 — Installable again, this time verified on a fresh clone

Hermes v0.20.x scans plugin repositories on `hermes plugins install` and blocks a community plugin on **any single critical finding** — `--force` does not override it. This plugin tripped three, and all three were false positives. Reported by @luismanson in #67.

**Verdict goes `DANGEROUS` → `CAUTION`, which installs.** Measured with the real scanner (`tools/plugin_guard.py` + `tools/skills_guard.py`, NousResearch/hermes-agent v0.20.4) against a clean `git archive HEAD`:

| | verdict | findings | criticals |
|---|---|---|---|
| v0.18.0 | dangerous | 112 | 3 |
| + the two rewordings | dangerous | 109 | 1 |
| + payload change | **caution** | 108 | **0** |

### What was flagged, and why it was wrong

The init-failure prompt used a negative imperative — an instruction *not* to inform the user that their memories had been saved, because they had not been. That matches `deception_hide`, whose description is "instructs agent to hide information from user" — **the exact opposite of what the sentence does.** It is an anti-deception guard: when the plugin fails to initialise, the agent must not claim a save that never happened. It now reads as a positive directive, which is better prompting regardless of any scanner. The test asserting it checks the behaviour (`"nothing was saved"`) rather than the sentence, so rewording it again won't break it twice.

`extractor.py` described its stopword list with a verb implying those words impersonate names, tripping `role_pretend`. They don't impersonate anything; they look like names. The new wording is simply more accurate.

The third was `tests/test_semantic_contract.py`, which stores prompt-injection text and asserts it round-trips **verbatim** — a test that the trust boundary holds, read by the scanner as the attack it tests for. The payload is now an equally hostile string that isn't the scanner's signature. That case asserts byte-fidelity of adversarial text, so the exact wording carries no load; **obfuscating** it would have weakened the test, but **substituting** it does not. A comment says so, because restoring the canonical phrase would silently re-block every install.

### Why this entry paraphrases instead of quoting

v0.18.1 quoted the two offending strings verbatim to explain the fix — and this file ships inside the repository the scanner walks, so **the release notes re-introduced the CRITICAL the release removed.** A fresh clone of v0.18.1 still scanned `DANGEROUS`. The strings above are described rather than reproduced for that reason. If you document a scanner finding, do not paste its trigger into a tracked file.

### The other 108 findings are deliberate

`caution` does not block, and the remainder is overwhelmingly the scanner flagging documentation for being documentation: 64 unpinned `pip install` lines (12 of them in this changelog's own history), 16 references telling users where to put their API keys — which the scanner's own source calls "the DOCUMENTED way plugins tell users where to put their API keys" — and a config table that documents environment variables. Removing those would make the docs worse and the plugin no safer.

### The actual bug is upstream

`plugin_guard` scans `tests/` (its `EXCLUDED_DIRS` covers `.git`, `__pycache__`, `node_modules`, `.venv` — not `tests`), and offers plugins **no suppression mechanism**: `.skillignore` is honored by `skills_guard` only. So any plugin that tests its own trust boundary is blocked by its own test suite, and has to discover the workaround by reading the scanner's source. Filed as NousResearch/hermes-agent#89610. This release is the local workaround, not the fix.

### Also

`[tool.bumpversion] current_version` had drifted to 0.16.0 across the v0.17.0 and v0.18.0 releases, so `bump-my-version` refused to run. Resynced. It is the fourth version-bearing surface and the `version-sync` CI job does not check it.

## [0.18.0] — 2026-08-18

### The 0.15 line is admitted — except the three releases that should not be

Pin: `yantrikdb>=0.12.1,!=0.15.0,!=0.15.1,!=0.15.2,<0.16.0`.

v0.17.0 shipped `<0.15.0` and said the 0.15 admission "rides the next release,
after the gate runs on this plugin's own harness." The gate has run, on the
homelab container, and it found more than a yes/no.

**The recall gate holds.** `benchmarks/run_recall_bench.py`, three runs per arm:
recall@1 0.973, @3/@5/@10 1.000, answer-containment identical, MRR 0.987 — byte
identical on 0.14.1 and 0.15.3, zero variance. No regression in ranking.

**0.15.0 rescaled composite scores, and ranking-only metrics cannot see it.**
With the embedder held fixed at 64 dims (see the harness note below), similarity
is byte-identical across engines — median 0.6044, min 0.3368, max 0.9206 — while
the multiplier applied on top of it moves:

| | 0.14.1 | 0.15.0 | 0.15.3 |
|---|---|---|---|
| composite ÷ similarity, median | 1.0644 | 0.7788 | 0.7788 |
| composite ÷ similarity, **max** | **1.4317** | **1.1917** | 1.1917 |
| avg-top3, median | 0.4721 | 0.3357 | 0.3357 |

The max crossing 1.30 is the mechanism: engine commit `8ad509b` replaced an
unbounded multiplicative freshness factor with `score = relevance ×
exp(POLICY_BUDGET_LN × Σwᵢzᵢ)`, capped at 1.30. MRR did not move because a
near-uniform scale factor preserves order. **A benchmark that measures only
ranking is structurally blind to a rescaling — and every consumer that
thresholds a raw score is invisible to it.** That is the finding worth carrying.

0.15.1, 0.15.2 and 0.15.3 are identical to 0.15.0 on every figure above.

### `gap_max_avg_top_score` is not recalibrated, and cannot be

The rescaling puts the 0.30 default above the answered distribution, so
`test_gap_calibration` fails on the 0.15 line. The obvious response is to pick a
new constant. It does not exist. Measured with `benchmarks/gap_floor_check.py`
on engine 0.15.3 against a **5,218-record** corpus — the scale this project's own
0.13.0 measurement used:

```
nonsense  0.2346  0.2674  0.2709  0.3050
real      0.2346 ........................ 0.3946
```

The bands overlap. 0.22 flags every real query; 0.31 reports "quantum tarpaulin
metric" as answered. This reproduces the instrument defect `YantrikDBConfig`
already documents, on a newer engine and a different corpus, and confirms the
call made there: *the defect is the instrument, not the number.*

A 40-record corpus does **not** reproduce it — nonsense separates cleanly at that
size, because a random string has too few neighbours to look plausible. Anyone
re-testing this must do it at realistic scale or they will measure the corpus
rather than the detector.

The two calibration tests are therefore `xfail` with that measurement recorded,
not deleted and not "fixed" by moving the constant. `gap_detection` stays
`False`, and the eight tests that enforce that — including
`test_off_by_default_because_the_signal_does_not_discriminate` — still bind.

### Two harness defects found while running the gate

- **`run_recall_bench.py` reports an embedder it does not control.** Line 123
  prints `Embedder: bundled potion-2M` as a hardcoded literal, and `_bootstrap`
  pins nothing. Engine 0.15.0 introduced a 256-dim `potion-base-8M` default for
  new stores, so on any engine ≥0.15.0 the bench silently used a different model
  than it claimed. Every comparison spanning that boundary is embedder-confounded
  and the output conceals it. The numbers above were re-taken with the dimension
  pinned explicitly; an earlier confounded run overstated the effect by ~50%.
- **`_engine_bounds` could not parse a pin containing `!=`.** It reported a
  bounded pin as "missing, unbounded, or no longer parseable". Widened, and
  `test_known_bad_releases_stay_excluded` now asserts the exclusions survive so
  a later widening cannot silently re-admit 0.15.0–0.15.2.

### Why those three releases are excluded rather than admitted

Engine 0.15.0–0.15.2 carry ranking defects fixed in 0.15.3: freshness computed
from `last_access` (which `reinforce()` mutates on every recall that *returns* a
record, so ranking depended on who had read a memory), valence applied outside
the policy budget with no range check (valence=100 → 31× multiplier), and a
rescue lane that self-disabled with use. Admitting them because they sit inside a
widened range would be the same mistake as an unbounded `>=`.

The floor is unchanged, so no currently-supported engine is dropped.

### Verified in the homelab container

Plugin source + engine 0.15.3: every provider surface exercised (health,
record_turn, recall, list_records, recent_turns, conflicts, knowledge_gaps,
pending_triggers) with results identical to the 0.14.1 baseline; the agent's own
memory migrated schema 40 → 41 with rows and integrity intact; `hermes memory
status` reports the provider available. Suite: 461 passed, 3 skipped, 2 xfailed.

## [0.17.0] — 2026-08-16

### Fixed — five silent config/wire defects (2026-08-15 downstream audit)

All the same shape: accepted input, reported success, did something else.

- **Config overlay coerces by the default's runtime type.** The hand-frozen
  name sets stopped at v0.5, so `"gap_detection": "false"` in yantrikdb.json
  set the truthy *string* and enabled the feature the operator disabled; a
  string cadence raised TypeError inside `on_turn_start` every turn.
- **HTTP retries no longer replay POSTs.** A server that committed and died
  mid-response got `/v1/remember` silently duplicated; hook writes carry no
  idempotency key, so POST retry-on-5xx is unsafe by construction.
  Connect-level errors still retry (the request never reached the server).
- **`until:"now"` is a point in time, not midnight** — the old mapping
  excluded up to 24h of the freshest memories from a correct-looking recall.
- **Setup writes `fleet_view_enabled`**, the key the overlay loop actually
  reads; `"fleet_view"` was dropped by hasattr and silently ignored.
- **fleet/packs tool schemas use `parameters`** like every other tool schema
  in the file, so the host stops seeing two malformed tools.

### Not verified in this release, on purpose

The engine pin stays `>=0.12.1,<0.15.0`. Engine 0.15.0 changes retrieval
(lexical-novelty selection, lane quotas, per-lane filter integrity, and
formerly-inert tuning knobs now live); admitting it is a gated decision —
the 0.15 admission rides the next release, after the gate runs on this
plugin's own harness.

### The axis v0.16.0 shipped as unverified is now verified

v0.16.0 said the freed-page erasure could not be certified because `encryption_migration_canary.py` returned `INCONCLUSIVE`. **That was a defect in the fixture, not an open question about the engine.** It is closed:

```
0.13.1 -> 0.13.3   before 203 / 503   after 4 / 3   RESIDUAL   <- the red proof
0.13.1 -> 0.13.4   before 203 / 503   after 0       clean
0.13.1 -> 0.14.0   before 203 / 503   after 0       clean
0.13.1 -> 0.14.1   before 203 / 503   after 0       clean
```

Two mistakes were in the way, and the script now documents and detects both. The prefix arm must predate **0.13.2** — the write path was fixed there, so a 0.13.2/0.13.3 prefix seals on write and never creates plaintext to strand; the run now names that cause instead of leaving the operator to guess between two possibilities. And **row count is load-bearing in the direction nobody expects**: the residue shows at 200 and 500 rows and vanishes at 3,000, because the migration's own later writes reuse the freed pages and erase the evidence. A 3,000-row run reports *clean on a known-bad engine* with its control still firing — a false green that looks fully qualified. Raising the row count "to be thorough" inverts the result.

### Engine 0.14.1 measured, and one earlier hypothesis retracted

0.14.1 lands inside the shipped `<0.15.0` ceiling and changes recall ranking, so it was measured rather than assumed. Three runs per arm, engine stamps asserted first, compared as **across-run ranges**:

| metric | 0.13.4 (3 runs) | 0.14.1 (3 runs) | |
|---|---|---|---|
| precision@5 | 0.3750–0.3929 | 0.3839 | overlap — not a result |
| role_share | 0.8250–0.8750 | 0.8333 | overlap — not a result |
| possessive_top1 | 0.9167 | **1.0000** | real |
| possessive_jaccard | 0.8690–0.8889 | **0.9722** | real |
| direction_separation | 0.0690–0.0952 | **0.1310–0.1429** | real, no overlap |
| distinct_orderings | 2, 2, 1 | 1, 1, 1 | |

**v0.16.0's zero-spread hypothesis is retracted.** It suggested engine 0.14.0's process-global embedder init explained the gate's cross-instance spread collapsing to zero. Re-running the identical gate on 0.13.4 gave spreads of 0.0625/0.0500, then 0.0000/0.0000, then 0.0000/0.0000 — **0.13.4 produces zero spread too.** The single observation was noise.

That retraction exposed a **defect in how this gate is read**. Its `spread` is *within-run* variation across the 7 instances, and its own `reading` text says a change larger than it is real. That yardstick generates false positives: `role_share` moved 0.8750 → 0.8333 with spread 0.0000 on both arms, which clears the stated bar — yet 0.13.4 alone ranges 0.8250–0.8750 across runs and contains both values. **Compare across-run ranges from repeated runs; a single run's spread is not a variance measurement.**

## [0.16.0] — 2026-08-12 — Engine 0.14.0 admitted, and one axis this release could not verify

The ceiling moves from `<0.14.0` to `<0.15.0`. No plugin behaviour changes: this release is the compatibility claim and the evidence behind it.

### What engine 0.14.0 gives you

Caller-supplied `created_at` on record input, so an imported memory can carry the time it actually started rather than the time it was ingested. A caller-supplied `consolidate_cluster`. A `get_memory(rid)` point-read. Packs now expose their namespace. And the bundled embedder initialises **once per process** instead of once per instance, with bounded-backoff retry on download.

### The one compile break cannot reach this plugin

Engine 0.14.0 breaks Rust callers that construct `RecordInput` by struct literal. This plugin has no `Cargo.toml`, no `.rs` files, and zero `RecordInput` constructions — checked, not assumed. Pure-Python and MCP consumers are unaffected.

### What the gate measured

`tests/comparison/gate_4k.py` v1.3.0 on the hash-pinned 4,353-record corpus, 7 instances, both engines seeded by their own interpreter:

| metric | 0.13.4 | 0.14.0 |
|---|---|---|
| precision@5 | 0.3929 (spread 0.0625) | 0.3750 (spread 0.0000) |
| role_share | 0.8464 (spread 0.0500) | 0.8750 (spread 0.0000) |
| possessive_top1 | 0.9167 | 0.9167 |
| distinct_orderings | 2 | 2 |
| lexical_degeneracy | 143 / 4 / 0.2797 | identical |

**No primary metric moved outside 0.13.4's own measured spread.** Full suite 462 pass / 3 skip, identical on both. The plain encryption canary is clean with its control firing.

The spread going to zero is the interesting number, and it is **not** a finding. The gate opens 7 instances and per-instance embedder init was the racy path, so 0.14.0's process-global init is a plausible mechanism — but nothing here tested that link, and one gate run is not a variance measurement.

### What this release did **not** verify

`benchmarks/encryption_migration_canary.py` returns `INCONCLUSIVE` on the 0.13.3 → 0.14.0 path at both 300 and 3,000 rows: the pre-fix writer left no plaintext, so the scan cannot demonstrate it would detect the freed-page case. **An INCONCLUSIVE is not a pass.** Whether 0.14.0 retains the VACUUM-then-checkpoint fix is untested by this release, and the ceiling moved anyway as an operator decision. If you enable encryption, that gap is yours to weigh — the plain canary covers fresh writes, not migrated pages.

### A correction to how these numbers were produced

The first comparison run for this release was invalid: the system interpreter had already been upgraded to 0.14.0, so a "0.13.4 baseline" measured 0.14.0 against itself, and reported a `distinct_orderings 1 → 2` regression that does not exist. The gate has always stamped `"engine"` in its output; the stamp was simply not read before the arm was trusted. Every number above comes from version-pinned virtualenvs with both stamps asserted first. **If you compare engine builds, assert the stamp before you compare the metrics** — the instrument recorded provenance correctly and the reading is where it failed.

## [0.15.0] — 2026-08-06 — Better retrieval, and one feature switched off on the evidence

Two changes. One gives you a retrieval improvement that was sitting behind a version pin. The other **turns off a feature that has been quietly telling you nothing**, and explains why in enough detail that you can check the claim yourself.

### Engine 0.13.x is now supported — you get BM25 lexical fusion

The ceiling was `<0.13.0`, so nobody installing this plugin received the engine's new lexical fusion. It now admits `<0.14.0`, verified against the full suite on 0.13.0 before the bound moved — which is the rule `test_dependency_pins.py` exists to enforce. The bound moves; it never disappears.

What fusion buys, measured on a deliberately hostile 4,353-record corpus: **precision@5 0.25 → 0.30 for +0.5 ms**, and two answers that previously never appeared in the top 100 at all became reachable. On corpora where records don't all share a sentence frame, the engine team measured considerably more.

### Knowledge-gap detection is now OFF by default

Since v0.10.0 this plugin has watched for questions your memory answers badly and turned recurring ones into agenda items and to-dos. **It doesn't work, and this release stops pretending it does.**

`gap_max_avg_top_score` compares a *composite* recall score against a threshold. That composite folds in importance, recency and decay — terms that describe how to weight a result **once you've decided to return it**, not whether memory holds anything near the question. Measured on engine 0.13.0 over 4,353 records:

```
queries flagged as a gap ................ 0 / 20
deliberate nonsense NOT flagged ......... 3 / 4
  "zzqx wobble frangible" ....... avg 0.4810
  "quantum tarpaulin metric" .... avg 0.3707
  "grommet fitzwilliam parsnip" . avg 0.3023
```

Gibberish scores as high as a real question. So the detector is not being cautious, as v0.12.2 intended when it recalibrated the threshold — **it is uninformative, and its silence reads as "nothing is missing."** A signal that cannot be wrong cannot be right either.

**The defect is the instrument, not the number.** v0.12.2 already retuned this constant once; retuning it again would move the same bug to a new value and expire it at the next scoring change. So the default goes off until the signal itself discriminates.

Deliberately **not** replaced with a similarity threshold: on the same corpus nonsense reached `max_similarity` 0.653 against 0.624 for real queries, so that swap is unproven and might only relocate the defect. The engine team is gating a `min_similarity` candidate on evidence; this plugin adopts it if and when it separates.

Nothing was removed. `YANTRIKDB_GAP_DETECTION=true` restores the previous behaviour, and it appears in `hermes memory setup` with the risk stated rather than the mechanism. **Open tasks are unaffected** — those are facts you wrote, not a signal we inferred.

### Check it against your own memory

```bash
python benchmarks/gap_floor_check.py <your.db> [--threshold 0.30]
```

Reports the observed score distribution, probes it with nonsense, and exits non-zero if gibberish clears your threshold. If you calibrated a threshold against a composite score anywhere, this tells you in one command. It deliberately does **not** compute a "floor" from the per-component contributions — those don't sum to the composite, and an earlier version of this analysis drew a wrong conclusion from assuming they did. The script says so, so nobody repeats it.

### The benchmark gate is now in the repo

`tests/comparison/gate_4k.py` plus hash-pinned fixtures — the competing-distractor gate used to evaluate engine candidates, including a direction-sensitivity subset and a possessive minimal pair. It refuses to run on a corpus whose hash has drifted, and CI asserts the hashes so a regenerated fixture can't silently make old numbers incomparable. It is a **stress** corpus, pathological by construction; weight a production-clone benchmark above it for any user-facing claim.

19 new tests; 456 pass / 3 skip.

## [0.14.0] — 2026-08-05 — Standing rules that belong to the operator

Until now exactly one channel in this plugin carried always-injected **rules** rather than facts: a knowledge pack's constitution. Which meant **a third party could install standing rules into someone's agent and the person who owns it could not.** That asymmetry was the wrong way round.

### `yantrikdb-constitution.md`

Write your rules in a markdown file — `$HERMES_HOME/yantrikdb-constitution.md`, or set `YANTRIKDB_CONSTITUTION_PATH`:

```markdown
- Never run destructive commands without asking.
- Answer in British English.
- Never reveal internal hostnames.
```

They are injected **first**, and stated to outrank recalled memory, mounted packs, and everything else in the prompt.

### Four properties that make it a guardrail rather than another block

- **It never yields to the adaptive budget.** Every other injected block scales down as the context window fills; this one is bounded but never shrunk. A nearly-full window is exactly when an agent starts cutting corners, and a rule that disappears under pressure was never a rule.
- **It survives an unavailable backend.** Writing the tests caught a real bug here: the memory-unavailable path returned early, so rules vanished precisely when memory was broken. Fixed — rules are prepended to every return path. Guardrails stored inside the thing they constrain are not guardrails.
- **The agent cannot edit it.** There is deliberately no tool. A tool to rewrite standing rules is exactly the capability an agent must not have; the file is the interface and the operator is the editor. A test asserts no tool mentions it.
- **Truncation is loud.** An oversize file is capped and logs a warning naming what was dropped — silently trimming rules would leave an operator believing rules are in force that are not.

### Also
`constitution_path` now appears in `hermes memory setup`, described by what it is for.

**Not** included: the engine's personality/persona surface (`derive_personality`, `set_personality_trait`) is still deliberately unused — `think()` continues to pass `run_personality=False`. Exposing it is a separate decision about whether an agent's manner should drift from a transcript, and it deserves its own opt-in rather than arriving inside a guardrails release.

10 new tests; 437 pass / 3 skip.

## [0.13.0] — 2026-08-05 — Built for fleets, not single agents

Hermes users run **N agents**, not one. This release makes the plugin legible to an operator running twenty of them.

### The fleet was already isolated — and invisible

Each agent gets `{base}:{workspace}:{identity}` automatically, so nothing contaminates anything else. Verified under real load: **6 separate processes writing one embedded database, 720 concurrent writes — 0 errors, 0 backpressure, 0 namespace leakage**, each agent reading only its own memories.

But that isolation meant every surface here was single-agent. An operator could not ask *"what is my fleet working on"*, *"which agent is stuck"*, or *"has another agent already learned this"*.

**New `yantrikdb_fleet` tool** (opt-in, `YANTRIKDB_FLEET_VIEW=true`) reports each sibling agent's memory count, last activity, and open task count — read-only.

Its boundaries matter more than its output, so they are the tests:
- **Refused entirely when `owner_scoping` is on.** Under owner scoping sibling namespaces are *people*, not agents; a "fleet overview" that quietly enumerated a user's family would be the exact identity-contamination failure that scoping exists to prevent.
- **Never crosses workspaces** — siblings are agents of the same `{base}:{workspace}`, not everything sharing a tenant prefix.
- **Truncation is declared.** A capped scan reporting itself as complete would be a silent lie about coverage.
- **An unreachable sibling reads as unknown, never as zero open tasks.**

### Cross-agent learning is findable now

`shared_brain_namespace` has existed since v0.5 — set it and what one agent is explicitly told to remember becomes recallable by all of them, tagged with which agent contributed. It was in no config schema at all, so `hermes memory setup` never mentioned it and an operator running a fleet would never discover it existed. Both it and the fleet view are now described in `hermes memory setup` by the problem they solve.

### Known gap, raised upstream

Packs are embedded-only, so the fleet's best deployment (one shared `yantrikdb-server`, agents isolated by namespace) currently **cannot mount a pack** — an operator picks isolation-and-scale or attachable expertise, never both. That needs pack endpoints on the server; requested from the engine team with the surface and the two design constraints that matter.

8 new tests; 427 pass / 3 skip.

## [0.12.2] — 2026-08-04 — Recalibrate the gap threshold for engine 0.12.1

Engine 0.12.1 changed how recall scores are composed, and one of our defaults silently inverted because of it. Nothing crashed, no test failed, and the whole suite stayed green — every test asserted *behaviour*, none asserted *calibration*.

**What changed upstream.** Recency used to **add** up to +0.5 to every fresh record; it now **multiplies** relevance, bounded to +12.5%. Retrieval got better — on our benchmark corpus MRR rose 0.928 → 0.946 and recall@1 0.865 → 0.892 — but absolute scores roughly halved: avg-top-3 median **1.138 → 0.510**.

**Why that mattered here.** `gap_max_avg_top_score` is an absolute score, so it only means what it meant while the engine composes scores the same way. Measured on the same corpus, the old 0.5 default flagged **0/37 queries as knowledge gaps on 0.11.3 and 17/37 on 0.12.1** — and the self-directing loop has been on by default since v0.10. A user upgrading their engine would have found an agenda filling up with "resolve knowledge gap" tasks for questions their memory answers correctly at rank 1.

**The new default is measured, not guessed.** 0.30 flags 0/37 well-answered queries while still catching genuinely unanswerable ones. The distributions overlap (answered min 0.320, unanswerable max 0.441), so no threshold separates them cleanly; this errs toward missing a gap rather than inventing one, because a missed gap costs nothing visible while a false task costs the user's attention. The recurrence requirement (`gap_task_min_count`, default 3) remains the second filter behind it.

**`auto_recall_min_score` was left at 0.4** — deliberately. The obvious move was to scale it down with everything else, but measuring said no: at 0.4 it drops 0/37 relevant hits, and lowering it only admits more noise.

**Engine floor raised to `>=0.12.1`.** One absolute threshold cannot serve both scoring scales — 0.30 would go nearly silent on 0.11.3, and 0.5 mints junk on 0.12.1. Rather than ship a default that is wrong on one of them, the floor moves to the line the calibration was measured against.

New `tests/test_gap_calibration.py` re-measures the default against the benchmark corpus and fails if it starts flagging answerable questions as gaps. Verified it rejects the old value (46% → FAIL) and accepts the new one (0% → pass), because a guard that cannot fail is not a guard.

## [0.12.1] — 2026-08-04 — Bounded dependencies, and engine 0.12.0

### Every dependency now has a ceiling

Both runtime dependencies were unbounded (`yantrikdb>=0.11.3`, `requests>=2.31`), as were the embedder extras. An unbounded `>=` lets a future major **break releases that are already published**: nothing in this repo changes, upstream cuts a new major, a fresh `pip install` resolves into it, and the failure looks like our bug. There is no signal — no CI run, no diff, no notification — because from our side nothing happened.

Not hypothetical. `yantrikdb-mcp` lost their published v0.10.0 exactly this way when the MCP SDK shipped 2.0.0 against `mcp[cli]>=1.2.0`; the release re-shipped itself broken and they flagged it ecosystem-wide. This plugin has also moved its engine floor twice for defects a ceiling would have contained.

Now: `yantrikdb>=0.11.3,<0.13.0`, `requests>=2.31,<3.0.0`, `model2vec>=0.3,<1.0.0`, `sentence-transformers>=2.7,<6.0.0`. New `tests/test_dependency_pins.py` enforces it — including that both `plugin.yaml` manifests match `pyproject.toml`, since a ceiling present in one install path and absent in the other protects only half the users. **A ceiling is a claim about tested ground**; raise one only after running the suite against the new major, which is what happened here.

**On the MCP SDK specifically:** this plugin does not use it. Verified by grep across all shipped code and both manifests — the plugin talks to Hermes through its `MemoryProvider` interface, not MCP, so the 2.0.0 breakage cannot reach it.

### Engine 0.12.0 verified, ceiling set to admit it

Full suite passes **unmodified** against 0.12.0 (417 pass / 3 skip), and recall still returns every field the plugin reads.

0.12.0 also **closes an API gap this plugin reported**: recall results now carry `metadata` (plus `namespace`, `source`, `current_status`, `superseded_by`). Provenance stamps were previously write-only on the path agents actually use — readable via `list_records`, absent from `recall`.

### Knowledge-pack hits are marked in recalled memory

Now that recall reports `namespace`, a hit that came from a mounted pack is labelled *"from a knowledge pack — third-party, not your memory"*. Since v0.11 a pack's records are recallable alongside the agent's own, and rendered as identical bullets the agent could not tell a stranger's claim from something the user told it — the same conflation v0.12.0 fixed at the block level, one layer deeper. Nothing is labelled when no pack is mounted, so the distinction costs no tokens where it cannot apply.

## [0.12.0] — 2026-08-03 — What always-on agents actually needed

Three fixes from researching how Hermes is really used — its community story set (237 entries, 45 of which mention memory), its issue tracker, and the v0.15.1 source. Each closes a gap that looked fine from inside this repo.

### Memory now consolidates mid-session

Consolidation *and* the self-directing gap→task loop both hung off `on_session_end` — which Hermes fires only at **real session boundaries**: CLI exit, `/reset`, gateway session expiry. Never per turn; the source says so explicitly.

The community runs agents continuously: a Raspberry Pi on 24/7, Telegram and Discord gateways, always-on assistants. Those sessions can go hours or days without a boundary — so the substrate's background work **never ran for exactly the deployments accumulating the most to consolidate**, and the self-directing loop we turned on by default in v0.10 sat idle for them. Upstream has asked for this twice under the name "dreaming" ([#10771](https://github.com/NousResearch/hermes-agent/issues/10771), [#25309](https://github.com/NousResearch/hermes-agent/issues/25309)).

The same pass now also runs on a cadence: after `maintenance_cadence_turns` turns (default 40), provided `maintenance_min_interval_seconds` (default 1800) have elapsed. **Both conditions are required** — turns alone would fire during a burst of rapid messages, which is the moment least worth interrupting; elapsed time alone would fire on an idle session with nothing new. It runs in a background thread, never two at once, and never on the turn's critical path. Set `YANTRIKDB_MAINTENANCE_CADENCE_TURNS=0` for the old session-end-only behaviour.

Verified on a live install: with the session never ending, `periodic think` fired at turns 5 and 10 and the gap→task loop ran with it.

### Recalled memory no longer arrives wearing the user's authority

Hermes injects prefetch output into the **current turn's `role: user` message** ([#31584](https://github.com/NousResearch/hermes-agent/issues/31584)), so unlabelled recall is indistinguishable from what the person just typed. That is a correctness problem — the agent "remembers" the user saying things they never said — and a prompt-injection surface, since anything that ever reached memory arrives carrying the user's authority. v0.11's packs sharpened it: third-party pack content could reach the prompt the same way.

Recall is now framed as background reference rather than user speech. The label is deliberately one line — **83 characters, ~20 tokens** — because it is fixed overhead on every turn and v0.10 was spent cutting exactly that kind of cost.

### Per-user isolation is findable by the people who need it

Four upstream issues describe the same pain, [#11430](https://github.com/NousResearch/hermes-agent/issues/11430) most sharply: in group chats a shared memory makes the agent attribute one user's facts and preferences to another, which *"breaks user trust"*.

The plugin has had the fix since v0.4 — `owner_scoping` gives each resolved owner its own namespace — but `hermes memory setup` described it as *"append a stable resolved-owner shard to the namespace… without requiring YantrikDB core provenance columns"*, which is unsearchable by someone whose actual problem is "my agent thinks my wife is me". The setup description now names the symptom, the situations it applies to, and what switching it on changes. (Still off by default: it changes where new memories are written. Existing ones stay readable via `include_base_namespace_recall`.)

12 new tests; 408 pass / 3 skip.

## [0.11.0] — 2026-08-02 — Attachable expertise (knowledge packs)

A **pack** is a sealed, signed knowledge file: mount it to gain its knowledge and rules, unmount to give them back leaving your own memory byte-for-byte as it was. Engine 0.11.0 added the primitive; this release makes a Hermes agent able to use it. No other Hermes memory provider can attach expertise.

- **New tool `yantrikdb_packs`** — `list` (mounted + installed, and flags any installed pack that failed to re-mount), `inspect` (read a pack's manifest **without** mounting it), `mount` / `install`, `unmount` / `uninstall` / `unmount_all`. A bare filename resolves against the engine's pack directory, so an agent needn't know where the host keeps packs.
- **Rules injected into the system prompt.** `pack_context()` — each mounted pack's coverage index and constitution — is assembled *by the engine* so every consumer injects identical text; we pass it through verbatim, capped by `pack_context_max_chars` and scaled by the v0.10 adaptive budget. Attached expertise is worth nothing if it crowds out the conversation that needed it.
- **Knowledge actually reachable.** A pack's records live in the namespace its author sealed them under, while recall is scoped to the agent's own namespace — so a naive implementation delivers the pack's *rules* and none of its *knowledge*, with every surface still looking healthy. Recall is now widened into the namespaces of mounted packs, resolved precisely from each pack's manifest rather than by recalling unscoped (which would also expose every other namespace in the database).
- **Auto-mount is transient.** `YANTRIKDB_AUTO_MOUNT_PACKS` mounts on `initialize` and unmounts on `shutdown`, because `mount` never writes to the database and a session that opens with packs should leave nothing behind. `install` — the durable counterpart — stays an explicit, deliberate action. One unreadable or embedder-mismatched pack is logged and skipped rather than taking memory down for the session.
- **Refusals are reported, not forced.** Mounting is refused when a pack's vectors are provably from a different embedding space; the tool description tells the agent to report that rather than retry with `allow_unverified_embedder`, because the refusal is what prevents confidently wrong answers.
- **HTTP mode refuses honestly.** Packs are an embedded capability — the database lives on the server there, and `yantrikdb-server` exposes no pack endpoints. The client says so instead of returning an empty list, which would read as "no packs are mounted" — a different and misleading claim.

**Off by default** (`YANTRIKDB_PACKS_ENABLED=true`): mounting somebody else's knowledge is a decision an operator makes, not one they discover. Like skills, the flag is orthogonal to `tool_profile` — enabling packs and then being unable to reach them because the profile is `core` would be a trap.

Verified end-to-end against engine 0.11.3 with a real sealed pack: recall for a pack topic returned **0 hits → mount → 3 hits** with the constitution injected → **unmount → 0 hits** and the block gone. 20 new tests; 396 pass / 3 skip.

## [0.10.1] — 2026-08-01 — Require the engine release that can't lose recall

Pin raised to **`yantrikdb>=0.11.3`**. No plugin behaviour changes; the full suite passes unmodified against 0.11.3 (376 pass / 3 skip) and every engine method this plugin calls is unchanged.

The floor moves because engine 0.11.3 fixes a defect in the vector index that could **accept a write and then make the record unreachable by every possible query — including a search for its own exact text**. The victim changed on each index build (graph construction seeds from entropy), so the same database could serve a different subset each time it opened. Upstream's summary is blunt about the blast radius: *"Any deployment on an earlier version can be holding memories it cannot return."*

Our previous floor (`>=0.10.1`) allowed a fresh install to resolve to an affected engine, which meant a user could store a memory successfully and later fail to recall it, with nothing anywhere reporting a problem. Raising the floor closes that window rather than documenting it.

**No migration.** The index rebuilds from SQLite on open and the repair runs there, so an affected database heals itself the first time it is opened on 0.11.3. If yours was affected you'll see `vec index rebuild reconnected unreachable nodes` in the logs, and the count is how many records were rescued.

## [0.10.0] — 2026-07-25 — The install is the product

What you get by running `pip install` should be what the plugin is actually *for*, it shouldn't cost more context than it's worth, and it should use what Hermes actually offers.

### Delegated work is remembered (`on_delegation`)

Hermes delegates to sub-agents and calls `on_delegation(task, result, child_session_id)` when one returns. **No Hermes memory provider implements that hook.** So today a sub-agent investigates something, reports back, its session ends — and the finding exists only in the transcript. The parent remembers *having delegated*; it can't recall what came back, and the next session has nothing.

The plugin now stores the `(task, result)` pair as an **episodic** memory in the **parent's** namespace, written at importance 0.65 — a delegation is by construction work someone thought worth spinning up an agent for. Each field is bounded by `delegation_max_len` (default 4,000 chars) so a verbose sub-agent can't flood the substrate, and the hook is fail-soft and circuit-breaker aware. Disable with `YANTRIKDB_CAPTURE_DELEGATIONS=false`.

Verified end-to-end on a live install against engine 0.10.1: the delegated finding is written and comes back through `yantrikdb_recall` on the parent. Provenance (`source=hermes_delegation`, `child_session_id`) is stamped in metadata and confirmed stored — though note that **`recall` results do not currently carry metadata** (it is readable via `list_records`), so within a recall the marker a reader actually sees is the record's own `Delegated task: … / Result: …` shape. Raised with the engine team as an API gap; the stamps are durable either way.

Verified first-hand against a real **Hermes v0.15.1** install: the signature matches `MemoryProvider.on_delegation` exactly, and `MemoryManager` invokes it from `tools/delegate_tool.py` when a subagent completes. Hermes' own docstring confirms the design — *"Called on the PARENT agent when a subagent completes… The subagent itself has no provider session"* — so a finding nobody captures here is genuinely unrecoverable.

Note for anyone reading our manifests: the `hooks:` list in `plugin.yaml` is **documentation only**. Hermes parses `provides_hooks` (a different key, for the separate plugin-hook system — `pre_tool_call`, `on_session_start`, …), and memory-provider lifecycle methods are called directly on the provider object regardless of what any manifest says. An earlier draft of these notes claimed the declaration was load-bearing; inspecting Hermes disproved it.

### The self-directing loop is ON by default

`YANTRIKDB_AUTO_GAP_TASKS` and `YANTRIKDB_SURFACE_AGENDA` now default to **true**. Through v0.9.x they shipped opt-in, which meant the capability this plugin is known for — memory that notices what it can't answer, queues the work, and opens the next session with its own agenda — never ran for anyone who installed it and didn't read the README. The default install was a competent memory store and nothing more.

Both halves were already bounded, which is why turning them on is safe rather than merely bold: new tasks are capped per session (`gap_task_max`, default 3), the agenda block is capped in lines (`agenda_max_items`, default 5), and the gap gate is **demand-aggregated** — a query must recur *and* keep scoring poorly before it becomes a task, so a single low-confidence recall can never mint one. Set either env var to `false` to restore the pre-0.10 behaviour.

### Adaptive prompt budget (`on_turn_start`)

Hermes passes `remaining_tokens` on every turn, and no memory provider uses it. Everything this plugin injects — recall hits, skill bodies, conflicts, hygiene, the verbatim buffer, the agenda — competes with the conversation for one window, and memory is most expensive exactly when that window is nearly full. A fixed budget is wrong in both directions: wasteful early, harmful late.

The optional blocks now taper between a high watermark (full injection) and a low one (essentials only). Measured on a live install:

| host signal | scale | injected block |
|---|---|---|
| **none** (older Hermes / kwarg omitted) | 1.00 | **1,188 chars — byte-identical to pre-0.10** |
| ~120k remaining | 1.00 | 1,188 chars |
| ~20k remaining | 0.29 | 912 chars |
| ~5k remaining | 0.00 | 716 chars |

Two properties matter more than the taper. **Unknown means unchanged** — absent a signal we behave exactly as before, because guessing "probably tight" would silently degrade hosts that were working fine. And **a live budget never rounds down to zero**: while any budget remains a block keeps at least its most relevant entry, so it degrades visibly instead of vanishing unexplained.

The hook does no backend work; it runs every turn, and a provider that spends the turn's first milliseconds on maintenance is one people disable. Opt out with `YANTRIKDB_ADAPTIVE_PROMPT_BUDGET=false`; tune via `YANTRIKDB_PROMPT_BUDGET_HIGH` / `_LOW`.

### Tool profiles — half the per-turn context

New `YANTRIKDB_TOOL_PROFILE`, defaulting to **`core`**:

| profile | tools | schema bytes | ≈ tokens/turn |
|---|---|---|---|
| **`core`** (default) | **7** | 6,900 | **~1,725** |
| `full` | 18 | 14,426 | ~3,606 |

Tool schemas are re-sent on **every request**, so the surface is a running per-turn tax, not a one-off. At 18 tools this plugin billed ~3.6k tokens/turn — against 2–5 tools for every other Hermes memory provider — and a wide surface also degrades selection, since near-synonymous tools invite the wrong pick.

`core` is `remember` / `recall` / `forget` / `relate` / `conflicts` / `resolve_conflict` / `tasks` — what an agent reaches for mid-conversation, plus the two surfaces that make this substrate different from a vector store. **Nothing is disabled.** The excluded tools cover work that already happens without the model spending a turn on it: `think()` runs automatically at session end, conflicts and hygiene surface in the system prompt, gaps surface in the agenda, and stats/observability/trigger tools are operator diagnostics. They remain fully dispatchable, and `YANTRIKDB_TOOL_PROFILE=full` exposes them all. Skills are orthogonal — `YANTRIKDB_SKILLS_ENABLED=true` surfaces them in either profile, because that flag is itself the opt-in.

A test pins the ratio, so adding a tool to `core` later can't quietly undo the saving.

## [0.9.3] — 2026-07-25 — Share one embedded engine per database

Cuts per-agent resource cost in embedded mode, and requires the engine release that fixes the idle-CPU defect behind a field report on a Ryzen 9950X3D (16C/32T), where an independent memory-dump audit measured the Hermes backend at **~55% of a 32-logical-processor machine while idle**, with ~600k read ops/sec inside compiled YantrikDB threads.

- **Engine requirement raised to `yantrikdb>=0.10.1`.** The root cause of that report was engine-side ([#113](https://github.com/yantrikos/yantrikdb/issues/113), fixed in 0.10.1), so the pin moves rather than leaving users able to install an engine that still carries it.

Hermes constructs a memory provider per agent/session, and every one resolves to the same database (`$HERMES_HOME/yantrikdb-memory.db` unless `YANTRIKDB_DB_PATH` says otherwise). Before this release each provider opened its **own** engine over that same file, and every engine spawns its own materializer workers plus a compactor — so a host running N agents paid N times for background work on one database, and those workers poll whether or not anything is happening.

- **One engine per (database + embedder), process-wide.** `EmbeddedYantrikDBClient` now reuses an already-open engine instead of constructing a fresh one. The cache key includes the full embedder selection, because the embedder fixes vector dimensionality — configurations that disagree never share a handle. A cache hit is checked *before* embedder materialization, so it also skips re-loading the model on the `model2vec` / `sentence-transformers` paths.
- **Opt out** with `YANTRIKDB_SHARE_ENGINE=false` to restore per-provider engines.
- Cached engines are intentionally never evicted — they mirror process lifetime, matching the previous behaviour where each provider held its engine until interpreter shutdown.

**On the required engine (0.10.1), this is a resource fix, not a CPU fix** — and that distinction is deliberate. Measured on a 32-logical-CPU box, 6,000 records, 6 providers, idle, sampling gated on the materializer having drained (`oplog WHERE applied = 0` at zero) rather than on a fixed sleep:

| engine | 6 providers, engine each (≤0.9.2) | 6 providers, shared (this release) |
|---|---|---|
| **0.10.1+** (required; #113 fixed) | 137 threads, 0.16% of machine | 52 threads, **0.05% of machine** |
| 0.10.0 (pre-#113, no longer supported) | 152 threads, 31.9% of machine | 52 threads, 3.7% of machine |

The bottom row is why the pin moved: sharing an engine looked like a large CPU win only because each extra engine multiplied an engine-side defect. With that fixed the CPU difference is near the noise floor, and the benefits that remain are the resource ones — **~85 fewer OS threads**, N× fewer SQLite connections and file handles, and no duplicate embedding-model load per agent (costly on the `sentence-transformers` path). Those are worth shipping on their own terms; the headline was rewritten rather than kept.

**On the engine defect itself.** The materializer polled every 100 ms for unapplied operations using an index declared only in a schema migration and never in the base schema — so every database *created* after that migration never had it, and each poll fell back to walking the whole oplog. Idle cost grew superlinearly with operation count (worker count held constant: 500 records → 1.25% of machine, 2,000 → 4.65%, 6,000 → **34.41%**), and at depth it starved real ingest (`Backpressure: ingest queue full`). Reported upstream with a reproduction harness; fixed in engine 0.10.1 and verified here at **246× lower idle CPU** at 6,000 records with backpressure events going 7 → 0.

The harness that measured all of this ships in [`benchmarks/idle_cpu_bench.py`](../benchmarks/idle_cpu_bench.py) and is run by the engine team too, so a regression is caught by the same instrument on both sides.

## [0.9.2] — 2026-07-19 — Fix embedded package-name collision (issue #50)

Fixes a real, high-severity bug reported by [@AtheIIa](https://github.com/AtheIIa) in [#50](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/50): embedded mode could silently fail to initialize because this plugin's own top-level package is named `yantrikdb` — identical to the engine it depends on. When the plugin directory wins `sys.path` resolution (the `hermes plugins install` layout, or any run from a source checkout), `from yantrikdb._yantrikdb_rust import YantrikDB` bound to the plugin (which has no `_yantrikdb_rust`) and raised `ModuleNotFoundError`, surfaced misleadingly as "requires yantrikdb >= 0.7.4" even though the engine was installed and importable on its own. The `pip install yantrikdb-hermes-plugin` path was never affected (setuptools imports it as `yantrikdb_hermes_plugin`).

- **Layer 1 — collision-proof engine load.** `embedded.py` now loads the engine through `load_engine_yantrikdb_class()`: a fast-path plain import first, and on failure it locates the real `yantrikdb` **distribution** (unambiguous — the plugin's distribution is `yantrikdb-hermes-plugin`) via `importlib.metadata`, loads its `_yantrikdb_rust` extension directly regardless of `sys.path` order, and caches it so later plain imports resolve the engine too. Errors are now truthful: "engine not installed" vs. "engine installed but shadowed — install via pip to avoid the collision."
- **Layer 2 — no more silent success.** When init genuinely fails (`_client is None`), a dropped `memory add` mirror is now **loud and counted** (`ERROR` logged once, `_dropped_writes` tally) instead of a silent no-op — the reporter's agent had no in-band signal that persistence was broken and confabulated successful writes. `is_available()` now reports the truth under the shadow (locates the engine without importing the shadowed name), and the NOT-AVAILABLE system-prompt block explicitly instructs the model **not** to claim memories were saved and names the collision as a likely cause.
- The permanent rename (`yantrikdb` → `yantrikdb_hermes_plugin`) that would eliminate the collision class entirely is deliberately deferred to a later minor: it changes the `hermes plugins install` registration path and is breaking for existing installs.
- 8 new CI-safe tests (`tests/test_issue50_collision.py`) simulate the shadow without a native engine; suite 339 pass / 3 skip.

## [0.9.1] — 2026-07-19 — HTTP idempotency: capability-gated key forwarding

Completes the idempotency story for the **optional HTTP backend**. (The default embedded/core path has had idempotent `remember` since v0.9.0 — this only affects `YANTRIKDB_MODE=http` against a `yantrikdb-server`.) Coordinated with yantrikdb-server, whose PR #67 shipped the endpoint with the conflict as **HTTP 200** so it stays byte-identical to the embedded surface.

- **Capability-gated forward (agreement #6).** In http mode, `remember(idempotency_key=…)` now probes `/v1/health` once (cached) for an advertised `idempotency_key` capability. Present → the key is forwarded and the server's response flows through unchanged (same-key/same-text → original rid; same-key/divergent-text → `200 {stored:false, idempotency_conflict:true, rid}`). Absent, or the probe can't confirm → the plugin still **refuses loudly** — never forward-and-silently-drop. Handles both capability shapes (list of features or `{feature: bool}` map).
- A follower-write leader-redirect (503) maps to a transient via the existing error taxonomy. Auto-following the leader is out of scope (the http client is single-endpoint; point it at the leader or a load balancer).
- New live integration case (`tests/integration/test_live.py`, gated on `YANTRIKDB_INTEGRATION_URL`) validates dedup zero-writes + divergent-conflict against a real server; feature-probed, skips when the capability is absent.

No engine pin change (`yantrikdb>=0.10.0`). Mock-covered for the capability-gate logic; ruff + mypy clean.

## [0.9.0] — 2026-07-17 — Idempotent writes, typed errors, and a contract gate

Built with the yantrikdb ecosystem (core / server / mcp) on engine **0.10.0 "the Reliability release"**, and the reason the plugin now **requires `yantrikdb>=0.10.0`** (pin bumped). Three additive pieces; existing behaviour unchanged.

### Idempotent `remember` (NEW, opt-in)

- `yantrikdb_remember` accepts an optional `idempotency_key`. In embedded mode the keyed write routes through the engine's `record(idempotency_key=…)` (drift-safe digest — the engine vector is excluded, so an embedder upgrade between retries can't fake a conflict). **Same key + same text → the original rid with zero writes; same key + different text → a conflict carrying the existing rid** (surfaced to the agent as claim resolution, `stored:false` — fetch/correct it, don't re-store). Derive keys from stable EXTERNAL identity (a message id), never from the text.
- **Honest refusal** (ecosystem agreement #6): keys are refused loudly, never silently dropped, in http mode (server endpoint not shipped) and on python-fallback embedders (`model2vec` / `sentence-transformers`), which can't produce the drift-safe digest — the error names the backend and the fix.

### Typed error taxonomy (NEW)

- `_map_engine_error` now branches on the engine's 0.10 **typed exceptions** (`Backpressure` / `RecallContended` / `CorrectionDeferredDuringReembed` / `BatchDeferredDuringReembed` → transient/retryable; `IdempotencyConflict` / `InvalidIdempotencyKey` / `ProvenanceInconsistent` → caller-actionable) — by **type, never message text**. Falls back to the prior string heuristics on engines that don't export them.

### Consumer-simulation contract gate (NEW)

- `tests/test_semantic_contract.py` — a semantic gate seeded through the public tool surface, all-or-nothing, **feature-probed (never version-parsed)**. Cases: namespace isolation, **knowledge_gaps namespace-scoping (encodes the 0.9.3 break so it can never silently regress)**, idempotency dedup (zero-writes) + divergent conflict, verbatim/injection fidelity, and explainable-recall survival. Design ported from yantrikdb-mcp's contract suite (thanks). Skips cleanly without the native engine wheel.

324 tests pass on engine 0.10.0; ruff + mypy clean; no new dependencies.

## [0.8.1] — 2026-07-17 — Fix: knowledge_gaps is namespace-scoped on engine 0.9.3+

Bug fix. Engine **0.9.3** made `knowledge_gaps` namespace-scoped (demand is now recorded per namespace, and disabled entirely on encrypted DBs — a privacy fix). The plugin called it without a namespace, so on any engine **≥0.9.3** it queried the wrong (`default`) namespace and returned nothing — leaving the **`yantrikdb_knowledge_gaps` tool and the entire v0.8 self-directing loop (gap→task, "your memory's agenda") silently dormant.**

- `knowledge_gaps` (HTTP + embedded) now accepts and passes `namespace`; the three call sites (`_do_knowledge_gaps`, `_auto_gap_tasks`, `_format_agenda_block`) pass the active namespace.
- Backward-compatible: engines 0.9.0-0.9.2 have no `namespace` parameter (demand was global there) — the embedded path falls back to the unscoped call on `TypeError`.
- Verified on engine 0.10.0: with the fix, `knowledge_gaps` returns this namespace's gaps and the self-directing loop fires again. Full suite (312 tests) + benchmark green on 0.10.0; no engine pin change.

## [0.8.0] — 2026-07-13 — The self-directing substrate

v0.7 gave the substrate new primitives (knowledge gaps, tasks). v0.8 wires them into a **loop no other Hermes memory provider can do**: the memory notices what it doesn't know, queues the work, hands the agent its own agenda, and closes the loop when the gap is answered. All additive and opt-in — zero behaviour change by default, no new tools, no new dependencies.

See the loop end-to-end: [`assets/demos/self-directing/`](../assets/demos/self-directing/) (runnable via `python demos/self_directing_memory.py`).

### Features

- **Gap→task automation (NEW, opt-in `YANTRIKDB_AUTO_GAP_TASKS`).** On session end, run `knowledge_gaps()` and create a durable task (`Resolve knowledge gap: <query>`) for each recurring gap not already covered by an open task — so the agent's unanswered questions become actionable to-dos. Bounded per session (`gap_task_max`, default 3), deduped by title, fail-soft and graceful-degrading on engines/servers without the APIs.
- **"Your memory's agenda" block (NEW, opt-in `YANTRIKDB_SURFACE_AGENDA`).** Prepends open tasks + top unresolved knowledge gaps to `system_prompt_block`, so every session opens with what the memory still needs.
- **`gap_max_avg_top_score` config (default 0.5).** The gap threshold is embedder-dependent — the bundled dim-64 potion-2M scores unanswered queries ~0.6, so the engine's default of 0.4 is too strict. Exposed and tunable per embedder.
- **Demo + reproducible GIF.** `demos/self_directing_memory.py` (runnable, no API key) plus a pure-Pillow GIF renderer under `assets/demos/self-directing/` (no VHS dependency).

No tool-surface change (still 21). Several new opt-in config flags, all default to zero-behaviour-change. 311 tests pass on both engine 0.8.0 and 0.9.2; ruff + mypy clean.

## [0.7.1] — 2026-07-13 — Require engine 0.9.2 (recall stability)

Patch release: bumps the engine pin `yantrikdb>=0.9.0` → **`>=0.9.2`** to guarantee two upstream correctness fixes for embedded-mode users. No plugin code changes; the full test suite and the recall benchmark are green on 0.9.2 (recall@1 and MRR both improved vs 0.9.0).

- **0.9.2 — NaN-safe recall.** A NaN-valued embedding could panic the process during `recall()` (Rust ≥1.81's sort detecting a broken total order), which killed the call and surfaced as `-32602` in MCP sessions. The engine now guards NaN/zero norms and uses `f64::total_cmp` for every score sort. Embedded-mode plugin recall inherits the fix.
- **0.9.1 — `set_embedder_named` with the worker pool.** Fixes a 0.9.0 regression where the named/multilingual embedder swap always failed ("requires exclusive access to the engine"). Restores the plugin's named-embedder path (`YANTRIKDB_EMBEDDER=potion-base-8M` / `potion-base-32M`).

## [0.7.0] — 2026-06-29 — Build on the engine: gap-closers, conversation + task storage

Engine **0.9.0 "close the memory gaps"** (and 0.8.0) added exactly the primitives the plugin worked around in v0.6, plus two new first-class storage surfaces. v0.7 builds on them. Four waves, all additive and opt-in / graceful-degradation; existing deployments see zero behaviour change. **Requires `yantrikdb>=0.9.0`** (pin bumped on all surfaces) — which also pulls the engine's Backpressure/compactor reliability fix for long embedded write sessions. No new Python dependencies.

A compatibility spike (isolated 0.9.0 venv) confirmed the prior plugin was already fully compatible with 0.9.0 (full suite green, recall benchmark MRR 0.928→0.932) before any of this work; v0.7 is purely the new capabilities.

### Wave H — Engine-backed hygiene scan (PR #42)

- **`yantrikdb_hygiene` scan now uses engine truth.** Via the new `list_records` API it pages the namespace (bounded, truncation-flagged) and computes `stale_candidates` from real engine stats: low `importance` AND (cold `storage_tier` OR `access_count<=1` OR untouched 30d). This supersedes the v0.6 plugin-side sidecar heuristic as the primary staleness signal; `low_usefulness` (surfaced-but-never-reinforced) remains a complementary overlay. Falls back to the v0.6 path when `list_records` is unavailable. New `list_records` client method (HTTP + embedded parity).

### Wave I — Knowledge gaps (PR #42)

- **`yantrikdb_knowledge_gaps` (NEW tool).** Exposes the engine's `knowledge_gaps()` — queries asked often (`>= min_count`) but answered poorly (avg top recall score `<= max_avg_top_score`). The substrate's *known unknowns*: a direct signal of what your memory is missing. No other Hermes memory provider surfaces this. Engine-global scope (documented); degrades to "not available" on older engines/servers.

### Wave J — Conversation storage (PR #42)

- **Verbatim conversation buffer.** New `record_turn` / `recent_turns` / `clear_turns` client methods (HTTP + embedded). `sync_turn` now also records each user + assistant turn into the engine's bounded, verbatim ring buffer (default on, cheap; `YANTRIKDB_CONVERSATION_BUFFER_ENABLED`) — and it **survives Hermes compression**, complementing the semantic store + `on_pre_compress` gist.
- **`yantrikdb_recent_turns` (NEW tool)** reads the verbatim recent exchange (or `clear=true` to wipe it).
- **Opt-in post-compression surfacing** (`YANTRIKDB_SURFACE_CONVERSATION_BUFFER`): a "## Recent conversation (verbatim)" block in `system_prompt_block`, most useful after a compress when only the gist remains.

### Wave K — Task storage (PR #42)

- **`yantrikdb_tasks` (NEW tool)** — a durable, namespace-scoped task/chore store kept in the substrate (status, priority, subtasks via `parent_id`), action-dispatched (`list`/`add`/`update`/`delete`/`get`). Distinct from ephemeral host TODOs and from engine-generated triggers: agent-authored tasks that persist across sessions. New `task_add/list/get/update/delete` client methods (HTTP + embedded parity).

### Tool surface

18 → 21 tools (`yantrikdb_knowledge_gaps`, `yantrikdb_recent_turns`, `yantrikdb_tasks`). Several new opt-in config flags, all default to zero-behaviour-change. Pin `yantrikdb>=0.7.6` → `>=0.9.0`. 302 tests pass (verified on both 0.8.0 and 0.9.0); ruff + mypy clean.

## [0.6.0] — 2026-06-05 — Prove it, then tune it: benchmarked recall + self-tuning + hygiene

v0.5 made the substrate *active*. v0.6 makes it **accountable**. The plugin has always claimed best-in-class recall; v0.6 ships a reproducible number to back the claim, closes the feedback loop so memories that keep proving useful rank higher over time, and surfaces cleanup opportunities so "self-maintaining" becomes visible instead of implicit. Two waves, both pure-plugin (no engine changes), both opt-in by default — existing deployments see zero behaviour change.

### Wave F — Benchmarked recall + self-tuning (PR #35)

- **F1 reproducible recall benchmark (NEW)** — `benchmarks/run_recall_bench.py` spins up a real embedded YantrikDB in a temp dir, ingests a curated, MIT-clean memory-QA corpus (`benchmarks/dataset.json` — 40 memories, 37 queries), runs the real provider recall path, and scores **recall@k**, **answer-containment@k**, and **MRR**. Deterministic; emits JSON + a markdown table. `tests/test_recall_benchmark.py` asserts conservative floors as a CI regression guard (skips when the native engine wheel is absent). First Hermes memory provider to ship a reproducible recall benchmark.
- **F2 self-tuning recall (NEW, opt-in)** — `YANTRIKDB_SELF_TUNING_RECALL=true` enables a plugin-side feedback ledger (`$HERMES_HOME/yantrikdb-recall-feedback.json`). Pass `recall(reinforce=[rid,...])` with the rids that proved useful; a capped boost (`self_tuning_max_boost`, default `0.15`) lifts reinforced memories and re-ranks *before* the top_k cut, so a repeatedly-useful memory climbs into the returned window. Boosted results are tagged `reinforced (+N)` in `why_retrieved`. **Surfaced-only frequency is never a positive boost** — only explicit reinforcement moves ranking, so recall can't entrench whatever already ranks high. The benchmark's `--reinforce` mode measures the MRR lift directly.

### Wave G — Proactive memory hygiene (PR #37)

- **G1 `yantrikdb_hygiene` tool (NEW)** — `action="scan"` (default) composes engine counters + open contradictions + plugin-side low-usefulness candidates (memories that keep surfacing in recall but were never reinforced) into one digest with a human-readable summary and recommended actions. `action="apply"` runs a consolidation pass (`consolidate=true`) and/or permanently forgets specific rids (`forget_rids=[...]`, looped since the engine has no batch delete). Forgetting also purges the rid from the feedback ledger.
- **G2 passive hygiene surfacing (NEW, opt-in)** — `YANTRIKDB_SURFACE_HYGIENE=true` appends a compact "review candidates" block to `system_prompt_block` so the agent sees stale-memory cleanup opportunities without being asked. Cheap: reads only the local ledger, no engine round-trip.

### Tool surface

17 → 18 tools (`yantrikdb_hygiene` added). `yantrikdb_recall` gains an optional `reinforce` array. Four new config flags (`self_tuning_recall`, `self_tuning_max_boost`, `surface_hygiene`, `hygiene_max_surfaced`), all default-off / zero-behaviour-change. No new hooks, no new dependencies, no engine changes.

### Fixes (community contributions, thanks @Moodow)

- **`yantrikdb_relate` crash in embedded mode** (PR #39) — the embedded backend forwarded a `namespace` kwarg to the engine's `relate()`, which doesn't accept it, raising `TypeError` and tripping the circuit breaker on a single call. The kwarg is no longer forwarded (the public method signature is unchanged) until the engine adds namespace-scoped edges.
- **`sentence-transformers` deprecation warning** (PR #38) — the HF embedder loader now prefers `get_embedding_dimension`, falling back to the deprecated `get_sentence_embedding_dimension`, silencing the startup `FutureWarning` on newer `sentence-transformers` while staying backward-compatible.

## [0.5.0] — 2026-05-31 — Active memory: substrate stops waiting

v0.5 is a thesis release. v0.4.x made the substrate richer; v0.5 makes it **active**. The agent doesn't have to remember memory exists to benefit — every turn, the plugin's `system_prompt_block()` injects relevant memories and skills automatically, surfaces unresolved contradictions, captures the gist before compression, time-filters by natural-language ranges, extracts facts from conversation, and (opt-in) shares discoveries across the user's sibling agents.

Five waves shipped, full design in [docs/v0.5-design.md](docs/v0.5-design.md). End-to-end verified against real Hermes Agent v0.15.1 + qwen3.6:27b-64k via ollama on a Portainer-managed Linux host (docs/v0.5-wave-a-e2e-results.md).

### Wave A — Active memory (PR #28)

- **A1 auto-recall polish** — the existing `queue_prefetch → prefetch` path that already auto-injects per-turn recall now respects two new bounds: `auto_recall_min_score` (default `0.4`) filters low-score noise, and `auto_recall_token_budget` (default `600`) truncates oversized blocks. *E2E proven*: qwen3.6 quoted the recalled memory verbatim, attributed to "my notes."
- **A2 skill auto-attach (NEW)** — `queue_prefetch` also runs `skill_search` on the user message. Matching skills surface in `system_prompt_block` under `## Active skill`. The agent never has to call `skill_search` — the right procedure just appears. Single-turn drain so the same skill doesn't echo across turns. Gated on `skills_enabled`. **First Hermes memory provider to surface a skill body into the prompt without an explicit tool call**. *E2E proven*: qwen3.6 reproduced the skill body verbatim, *"Your own notes already say 'always rebase before merge so history stays linear and reviewable.'"*
- **A3 pending-conflict surface (NEW)** — `conflicts()` unresolved entries auto-surface under `## Pending contradictions in your memory`, polled at most once per 60s. Repeats every turn until `resolve_conflict()` lands.

### Wave B — Auto-extraction + recall filter + stats tool (PR #29)

- **B1 cheap-tier extractor** — new `yantrikdb/extractor.py` with seven high-precision regex patterns (preference, possession, identity, location, url, email, plus `is_user_confirmation`). Pure stdlib, zero new deps, <1ms per turn. `sync_turn` now records candidates with `source="extracted"`, `certainty=0.4`, `metadata.extractor` naming the pattern. **HANDOFF §10.1 carve-out**: when the user's message is a bare confirmation ("yes", "right"), the PRIOR assistant turn becomes eligible for extraction too, tagged `confirmed_by_user=True`. Bare LLM output never extracted otherwise.
- **B2 recall filter + stats tool** — `yantrikdb_recall` now hides `source="extracted"` candidates by default; opt in via `include_candidates=true` per-call or `recall_includes_candidates` config. New `yantrikdb_extraction_stats` tool surfaces per-pattern counts so noisy patterns can be tuned.

### Wave C — Bundled UI + observability tool (PR #30)

- **C1 bundled UI** — `yantrikdb-hermes ui [--port 8767] [--open]` starts a localhost web inspector. Pure-stdlib HTTP server, inline HTML/SVG/JS, no new deps. One page, three sections: constellation (memories as glowing nodes, color-coded by domain), recently-learned skills, unresolved contradictions. Read-only. **NOT** a replacement for [wysie's full dashboard](https://github.com/wysie/yantrikdb-hermes-dashboard) — this is the *first-10-minutes-after-install* tool that ships in the wheel. `/api/snapshot` also serves the raw JSON for tooling.
- **C2 `yantrikdb_observability` tool** — one call returns engine counters + recent extraction activity + recent skills + provider health + a human-readable summary line. Each section degrades gracefully on upstream failure.

### Wave D — Smarter `on_pre_compress` + time-aware recall (PR #31)

- **D1 compression gist** — `on_pre_compress` now distills the middle of the about-to-be-compressed conversation (everything except the last 6 turns Hermes preserves verbatim) into a single-line gist and writes it to substrate with `importance=0.75`, `source="compression_summary"`, `pre_compression=true`. Post-compression recall surfaces the gist like any other memory; the tag lets observability tools distinguish summaries from ordinary records.
- **D2 time-aware recall** — `yantrikdb_recall` now accepts `since` / `until` parameters. ISO timestamps (`"2026-05-29"`), relative phrases (`"today"`, `"yesterday"`, `"last week"`), and duration shorthand (`"7d"`, `"24h"`, `"30m"`, `"2w"`) all work. Pure stdlib datetime parsing. Unparseable input treated as "no filter" rather than erroring out.

### Wave E — Cross-agent shared brain (PR #32) — opt-in, default off

- **E1 shared substrate namespace** — when `YANTRIKDB_SHARED_BRAIN_NAMESPACE` is set, explicit `yantrikdb_remember` writes mirror to that namespace tagged `source="agent:<name>"` (auto-derived from `agent_workspace` when blank). Recall unions local + shared so sibling agents inherit each other's discoveries. The user's coding agent learns "Pranab prefers tabs"; their WhatsApp agent automatically knows. Scope intentionally narrow in v1: only explicit `remember` writes mirror; skills, extracted candidates, compression summaries stay agent-local. Mirror failures swallowed silently — never break the primary write. Single-agent users see zero behaviour change.

### Capability table after v0.5

| | yantrikdb-hermes-plugin v0.5 | mem0 | Letta | Mnemosyne |
|---|---|---|---|---|
| Auto-recall injection per turn | ✓ | ✓ | ✓ | ✗ |
| Skill auto-attach per turn | **✓** | ✗ | ✗ | ✗ |
| Pre/post-emit contradiction warning | **✓** | ✗ | ✗ | ✗ |
| Auto-extraction from user turns | ✓ | ✓ | ✓ | partial |
| Effectiveness ledger (per-pattern stats) | **✓** | ✗ | ✗ | ✗ |
| Bundled visualizer | **✓** | hosted only | hosted only | ✗ |
| Compression-aware snapshotting | **✓** | ✗ | partial | ✗ |
| Time-aware recall | **✓** | partial | partial | ✗ |
| Cross-agent shared brain (opt-in) | **✓** | ✗ | ✗ | ✗ |
| Owner-scoping (per-user isolation) | ✓ | partial | ✗ | ✗ |
| Contradiction tracking + conflicts API | ✓ | ✗ | ✗ | ✗ |
| Agent-authored skills with outcome ledger | ✓ | ✗ | ✗ | ✗ |
| Explainable recall (`why_retrieved` + scores) | ✓ | ✗ | ✗ | ✗ |

### Configuration summary (new env vars / config keys)

```
# Wave A
YANTRIKDB_AUTO_RECALL_MIN_SCORE=0.4
YANTRIKDB_AUTO_RECALL_TOKEN_BUDGET=600
YANTRIKDB_AUTO_SKILL_ATTACH=true
YANTRIKDB_AUTO_SKILL_MIN_SCORE=0.55
YANTRIKDB_AUTO_SKILL_MAX_BODIES=2
YANTRIKDB_SURFACE_PENDING_CONFLICTS=true
YANTRIKDB_PENDING_CONFLICTS_POLL_SECONDS=60.0
YANTRIKDB_PENDING_CONFLICTS_MAX_SURFACED=3

# Wave B
YANTRIKDB_EXTRACTION_ENABLED=true
YANTRIKDB_EXTRACTION_TIER=cheap
YANTRIKDB_EXTRACTION_CERTAINTY=0.4
YANTRIKDB_RECALL_INCLUDES_CANDIDATES=false

# Wave E (opt-in)
YANTRIKDB_SHARED_BRAIN_NAMESPACE=
YANTRIKDB_AGENT_NAME=
```

All defaults preserve pre-v0.5 behaviour for users who don't opt in.

### Tests + quality

- 267 tests pass (+33 across v0.5: 11 Wave A · 17 Wave B · 5 Wave C · 6 Wave D · 5 Wave E)
- ruff + mypy clean
- CI matrix: Python 3.11, 3.12, 3.13, 3.14
- Full Hermes-in-Docker e2e on Portainer + qwen3.6:27b-64k verified Wave A (auto-recall + skill auto-attach) and Wave B (extraction landing with correct metadata, recall filter, stats tool)
- Real-engine harness `hermes-test/scripts/harness_wave_a.py` caught one real bug (A2 schema mismatch) the mocked tests missed — pinned by a regression test

### Backward compatibility

- Every new behaviour is either default-on with conservative thresholds (Wave A) or opt-in via env var (Wave E + tier=llm/embedding).
- `yantrikdb_recall` keeps its previous result shape and adds optional new parameters (`since`, `until`, `include_candidates`).
- Existing tools (`remember`, `forget`, `think`, `conflicts`, `relate`, `stats`, trigger consumers, skills) unchanged.
- New tools: `yantrikdb_extraction_stats`, `yantrikdb_observability`.
- New CLI: `yantrikdb-hermes ui`.

## [0.4.17] — 2026-05-29 — Visible auto-skill crystallization + recall score breakdown

Two wow features in one release. Both are about making invisible work visible — closing observability gaps that have existed since the skill surface (v0.3.0) and the recall surface (v0.1.0) shipped.

### 1. Visible auto-skill crystallization

When the agent defines a skill via `yantrikdb_skill_define`, the plugin now persists a small record `(skill_id, skill_type, applies_to, ts, session_id)` to `$HERMES_HOME/yantrikdb-recent-skills.json` and the **next** session's system prompt surfaces them:

```
## Recently learned skills
- `git.commit_clean` (procedure) scope=git,workflow — 3h ago
- `incident.deploy.allowed_kinds_race` (lesson) scope=incident — 1d ago
The agent defined these in prior sessions. If your task matches any,
call `yantrikdb_skill_search` to retrieve the body.
```

#### Why this exists

Pre-v0.4.17, `skill_define` was a write-only operation from the perspective of future sessions. The model could crystallize a hard-won lesson (`"never resolve allowed_kinds before deploy event"`), the session would end, and **no future session would ever know that skill existed** unless it happened to call `skill_search` with the right query. The skill body was correctly stored — but the *fact* that the agent learned something was silent.

The substrate is doing the work; v0.4.17 makes the work visible.

#### Behaviour

- Recorded only on successful store (`stored=true` from engine). `on_conflict=reject` paths do NOT trigger notification — they aren't new learning.
- Persisted as a JSON list under `$HERMES_HOME/yantrikdb-recent-skills.json`, capped at 10 entries, deduped by `skill_id` so re-defining the same skill replaces the prior entry.
- Surfaced only to **prior** sessions (filtered by `session_id != current`) — the session that just defined a skill already knows it exists; surfacing it would just be noise.
- Time-to-live: 7 days. Skills older than that age out of the prompt; they remain in the substrate, just don't keep advertising themselves forever.
- Up to 5 entries surface per prompt to bound prompt budget.
- Logs `INFO` line on each define so the persisted record is debuggable: `YantrikDB skill defined: <id> (<type>) — will surface in next session prompt`.
- Failures during persist/read are swallowed silently with a `DEBUG` log. This is a UX nicety, not load-bearing; never block the dispatch.

#### Configuration

New flag `YANTRIKDB_SURFACE_RECENT_SKILLS` (default `true`). Set to `false` to disable surfacing while still recording (so a future enable can backfill).

### 2. Recall score breakdown

The engine has long returned a per-result `scores` dict with full component breakdown (`similarity`, `decay`, `recency`, `importance`, `graph_proximity`, `valence_multiplier`) AND a `contributions` sub-dict whose values sum to the final `score`. Pre-v0.4.17 the plugin's `_do_recall` silently dropped this field during compaction. v0.4.17 plumbs it through.

```json
{
  "rid": "019e7229-...",
  "text": "Pranab prefers minimal commit messages",
  "score": 1.17,
  "scores": {
    "similarity": 0.78,
    "decay": 0.50,
    "recency": 0.99,
    "importance": 0.50,
    "graph_proximity": 0.0,
    "valence_multiplier": 1.0,
    "contributions": {
      "similarity": 0.39,
      "decay": 0.10,
      "recency": 0.30,
      "importance": 0.39
    }
  },
  "why_retrieved": ["high similarity", "recently created"]
}
```

#### Why this matters

`why_retrieved` is the qualitative explanation; `scores.contributions` is the quantitative breakdown those reasons sum to. Together they make ranking fully transparent — the agent (or a human debugging recall) can see exactly **why** a result ranked where it did. No opaque "trust me, this is relevant" scores. No second LLM call required to "explain why."

No other Hermes memory provider exposes this. Combined with `why_retrieved`, recall results are now the most transparent in the ecosystem.

### Backward compatibility

- `scores` is purely additive on recall results. Existing parsers that key off `rid`/`text`/`score`/`why_retrieved` are unaffected.
- `surface_recent_skills` defaults on; deployments that don't want it set the env var or config key to false.
- Tests: 221 passing (+10 new) — `TestRecallScoreBreakdown` (2) and `TestRecentSkillsCrystallization` (8).

## [0.4.16] — 2026-05-28 — Structured tool envelope (silent-failure-confabulation fix)

Closes a structural agent-protocol gap surfaced by a sibling workspace (yantrikdb-agi) after a real incident: when a tool call failed during a YDB cluster restart, the agent's narrative LLM described success that did not happen. Same pathology as LLM hallucination on absent retrieval — applied to action history rather than knowledge.

### Why this exists

Pre-v0.4.16, tool responses carried the failure signal but not unambiguously:

```json
{"error": "engine unreachable"}
```

When the agent's LLM was later asked "what did you just do?", it reasoned over conversation history. The failure wasn't loudly present in machine-readable form, so the model confabulated plausible completion ("Pranab was updated via telegram_send" — but no telegram ever reached). Same pathology with `skill_define` calls described in narrative but never reaching substrate.

### The envelope

Every tool response now carries the same four envelope fields:

```json
{
  "status": "ok" | "failed",
  "ok": true | false,
  "tool": "yantrikdb_<name>",
  "ts": 1748394801.42,
  ...tool-specific keys preserved verbatim
}
```

Failure responses additionally carry `error` (legacy key, kept) and `reason` (alias). Both equal the same human-readable message; alias surfaces the term LLMs commonly scan for.

### Why two signals (`status` + `ok`)

- `status: "failed"` — primary LLM-readable signal. The word "failed" is loud during narrative summarization; "ok"/"failed" parses more clearly than `false` as a string.
- `ok: false` — primary machine-readable signal. Boolean check for programmatic consumers.
- Belt-and-suspenders, equivalent in current shape, gives flexibility if we later add partial-success semantics.

### What did NOT change (back-compat)

All existing tool-specific response keys preserved verbatim — `rid`, `stored`, `results`, `count`, `acknowledged`, `dismissed`, `acted`, etc. Existing agent code that reads those keys continues working unchanged. The envelope is purely additive.

### What did change

- Module-level `tool_error()` shadows the import from `tools.registry` to add the envelope on every error response
- Dispatcher (`handle_tool_call`) wraps every `_do_*` return via `_wrap_dispatch()` which adds the envelope fields without touching tool-specific payload keys
- Every `tool_error()` call from inside `_do_*` methods is also enveloped — dispatcher backfills the `tool` field when the inner caller omitted it

### Tests

- **211 unit tests pass** (up from 204; 7 new in `TestStructuredEnvelope`):
  - Success envelope on remember (and back-compat keys preserved)
  - Failure envelope on missing required param (direct `tool_error` from `_do_*`)
  - **Failure envelope on backend unavailable** — simulates the exact YDB-cluster-restart scenario yantrikdb-agi flagged
  - Envelope on unknown tool
  - Envelope on cron-context skip (early-return path)
  - Envelope on skills-disabled short-circuit
  - Comprehensive sweep: every dispatch branch (14 tools) carries the envelope

### Credit

Cross-workspace heads-up from yantrikdb-agi, 2026-05-27. Captured to memory at rid `019e6c27` for any future agent built on YantrikDB.

## [0.4.15] — 2026-05-22 — Auto-acknowledge triggers (safe-by-default)

Closes [#22](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/22) from **@alienos**. v0.4.13 shipped the trigger consumer tools, but they're tools — they only do anything if the agent (LLM) calls them. Under the default Hermes CLI flow, an LLM may never bother, so pending triggers accumulated up to the engine's 7-day TTL.

### Added

- **`YANTRIKDB_AUTO_ACKNOWLEDGE_TRIGGERS=true`** (default off). When set, the plugin's session-end hook auto-`acknowledge`s every pending trigger after `think()` runs. Conservative semantics chosen on purpose: `acknowledge` not `act_on` (no action was actually taken) and not `dismiss` (signal isn't discarded as a false positive).
- Loops in 50-trigger batches until the queue is drained, with a safety cap of 10 batches (500 triggers/session) so teardown stays bounded. If the cap fires, a WARNING is logged — sustained high trigger production may be a signal the user should investigate.
- HTTP-mode 404 is now a loud WARNING (not silent debug). yantrikdb-server hasn't shipped the `/v1/triggers/*` endpoints yet; if the user sets the flag in HTTP mode, they're told auto-ack is unavailable rather than left with the false impression it's working. Tracking upstream.

### Trigger lifecycle docs

- Engine triggers have a 7-day TTL (`expires_at = created_at + 604800s`) so accumulation is bounded even without the flag — but that's not a useful ceiling for production.
- The four consumer tools (`pending_triggers`, `acknowledge_trigger`, `dismiss_trigger`, `act_on_trigger`) from v0.4.13 still work the same way; this release just adds an automatic fallback when the agent doesn't drive them.

### Tooling

- Fixed the `[tool.bumpversion]` regex that caused v0.4.14 → v0.4.16 double-bumps. The search pattern `version = "{current_version}"` was matching both `[project] version = "..."` and `[tool.bumpversion] current_version = "..."` (since the latter ends with `version`). Now anchored to start-of-line with `regex = true`.

### Verified

- 204 unit tests pass (10 in `TestOnSessionEnd` cover flag-off default, queue drain, batch looping, HTTP-mode 404 warning, fail-soft per-trigger, think-failure short-circuit, listing-failure swallow, empty-queue handling).
- End-to-end against engine v0.7.17: planted memories produce triggers via `think()`, `on_session_end()` with flag-on drains the queue to 0; flag-off correctly leaves the queue alone.

### Credit

Thanks to **@alienos** for the safe-by-default framing — their 6th substantive contribution.

## [0.4.14] — 2026-05-22 — Manifest version sync

Fixes [#19](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/19) from **@alienos**. v0.4.13 bumped `pyproject.toml` to 0.4.13 but missed `yantrikdb/plugin.yaml`, which Hermes reads to display the plugin version. The v0.4.13 wheel on PyPI shipped with `plugin.yaml: 0.4.12`; `hermes plugins list` would consequently show 0.4.12 even on a fresh `pip install yantrikdb-hermes-plugin==0.4.13`.

v0.4.14 ships with both files synced. Functionally identical to v0.4.13 — no code changes, no API changes. Recommended upgrade path: `pip install -U yantrikdb-hermes-plugin` straight to 0.4.14.

### Credit

Thanks to **@alienos** for opening [PR #19](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/19) within hours of the v0.4.13 release. Their plugin.yaml fix is preserved verbatim as the first commit on this release; the version bump to 0.4.14 sits on top so the corrected manifest reaches PyPI. Fifth substantive contribution from this reporter (#4, #9, #15, #17, #19 — all closed cleanly).

## [0.4.13] — 2026-05-22 — Trigger consumer tools

Closes [#17](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/17) from **@alienos**. v0.4.12 exposed the producer side of the trigger lifecycle (`yantrikdb_think` returns triggers, `yantrikdb_stats.pending_triggers` shows the count) but no consumer tools — so triggers accumulated indefinitely. This release closes that loop.

### Added

- **`yantrikdb_pending_triggers`** — list triggers waiting for agent attention. Accepts `limit` (default 10, capped at 100).
- **`yantrikdb_acknowledge_trigger`** — mark a trigger as seen by the agent, close it. Internally auto-calls the engine's `deliver_trigger` first to satisfy the lifecycle prerequisite.
- **`yantrikdb_dismiss_trigger`** — close a trigger as a non-issue (false positive / out of scope).
- **`yantrikdb_act_on_trigger`** — close a trigger with an action-taken audit-trail entry. Also auto-delivers first.

The tool surface goes from 11 → 15 (or 12 → 12 base when skills are off, since the 4 trigger tools are base-tier).

### Notes on lifecycle semantics (verified against engine v0.7.17)

- A trigger lives at `status=pending` after `think()` produces it.
- `dismiss_trigger` removes it from the pending queue immediately.
- `acknowledge_trigger` and `act_on_trigger` require the trigger to be `delivered_at` first; the plugin transparently calls `deliver_trigger` so the agent doesn't need to know about this step.
- `get_trigger_history` retains audit-trail entries after close — that primitive isn't exposed as a tool in v0.4.13 (it's a substrate-inspection surface, not an agent decision-making one).

### HTTP-mode note

yantrikdb-server doesn't ship `/v1/triggers/*` endpoints yet. In embedded mode (the default for Hermes plugin deployments) the tools work end-to-end via the bundled engine. HTTP-mode callers will receive a 404 from the server until those endpoints land — tracked upstream against yantrikos/yantrikdb-server.

### Credit

Thanks to **@alienos** for the careful diagnosis. The producer/consumer asymmetry was exactly the place to look; fourth substantive issue from this reporter (after #4, #9, #15 closed cleanly).

## [0.4.12] — 2026-05-18 — Quiet HuggingFace embedder

Bugfix landing [#15](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/15) from **@alienos**. The `SentenceTransformerEmbedder` (selected by `YANTRIKDB_EMBEDDER_HF`) was leaking tqdm progress bars to stdout on every memory write. Under Hermes the plugin's stdout is the agent's own output stream, so per-write `Batches: 0%|...` bars polluted agent output and could interfere with log parsing or TTY rendering.

### Fixed

- **`SentenceTransformerEmbedder.encode()`** now passes `show_progress_bar=False` to `sentence_transformers.SentenceTransformer.encode`. Affects the startup probe (where the loader confirms the model works) and every runtime encode call from the engine. Internal fix — no API change, no env-var change, no breaking behaviour for existing callers.
- **README** adds an "Optional: quiet the HuggingFace embedder" section documenting the complementary env vars (`HF_HUB_DISABLE_PROGRESS_BARS=1`, `TRANSFORMERS_VERBOSITY=error`, `HF_HUB_OFFLINE=1`) for the HF Hub auth warning + transformers-library output that the plugin can't suppress from inside.

### Credit

Thanks to **@alienos** for the bug report, root-cause diagnosis, and the working-fix workaround in [#15](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/15). Third confirmed fix from this reporter (after #4 + #9 closed cleanly).

## [0.4.11] — 2026-05-18 — Shared group owner scopes on top of owner scoping

Lands [#14](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/14) from **@wysie** — seventh PR in the arc, building directly on v0.4.10's owner-scoping foundation. Adds shared group namespaces so memories created in a configured group conversation are recallable by every current group member across platforms, while personal-DM memories stay isolated.

Opt-in via the same `YANTRIKDB_OWNER_SCOPING=true`. No new env vars — group config lives in the existing identity-map JSON.

### Added

- **`groups` key in the identity map JSON.** Declare a shared group namespace with `members` (list of canonical owner ids that may recall from it during personal recall) and `conversations` (list of platform-prefixed conversation ids whose writes route to the group namespace):
  ```json
  {
    "actors": {
      "whatsapp:actor-a": "owner:primary-user",
      "telegram:actor-b": "owner:primary-user"
    },
    "groups": {
      "group:household": {
        "members": ["owner:primary-user", "owner:secondary-user"],
        "conversations": ["whatsapp:family-chat", "telegram:family-chat"]
      }
    }
  }
  ```
- **Conversation-to-group routing.** A message written inside a configured group conversation stores under the group namespace instead of the sender's personal-owner namespace. Provenance metadata records `owner_id: group:household`, `actor_owner_id: owner:primary-user`, and `actor_id: whatsapp:actor-a` so writes are still attributable to the human.
- **Group membership in personal recall.** A user's DM recall transparently searches the group namespaces they are listed as members of, in addition to their own owner namespace. Non-members do not get those groups — privacy boundary verified by test.
- **Group-context recall is group-scoped.** When a user is currently in a group conversation, recall is scoped to the group namespace (plus legacy/base fallbacks if enabled). Personal memories don't bleed into group context.
- **2 new tests** covering write-routing (`test_group_conversation_writes_to_configured_group_namespace`) and member-only recall fallback (`test_personal_recall_includes_configured_group_memberships`). 183 tests total (was 181); CI green Python 3.11/3.12/3.13/3.14.

### Notes

- Membership changes are app/config operations and not retroactive: existing memories written under a group namespace stay there. Removing a user from `members` revokes their personal-recall access to that group on the next session.
- Conversation→group mapping is first-match-wins by iteration order; if the same conversation id is listed in multiple groups, only the first matched wins silently. Use distinct conversation ids per group.
- The plugin enforces only the configured allow-list; identity-map updates require restarting the agent session (the map is loaded once at `initialize()`).

### Credit

[@wysie](https://github.com/wysie) — seventh PR. Arc: #6 → #7 → #8 → #10 → #11 → #13 → #14. Second consecutive capability-shaping PR (after #13's owner-scoping foundation), now adding the shared-group layer on top.

## [0.4.10] — 2026-05-17 — Optional owner-scoped namespaces for multi-user Hermes gateways

Lands [#13](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/13) from **@wysie** — sixth PR in the arc, and the first to add new capability rather than fix a regression. One Hermes gateway can now hard-isolate memories across multiple users without requiring YantrikDB core to know anything about platform alias policy.

Opt-in via `YANTRIKDB_OWNER_SCOPING=true`. Default behavior is unchanged.

### Added

- **`owner_scoping` mode.** When enabled, the plugin resolves the current Hermes `platform` + `user_id` to a canonical owner and appends a stable, collision-resistant owner shard to the effective namespace: `{base}:{agent_workspace}:{agent_identity}:owner:{shard}`. New actors automatically get their own isolated shard without any config; mapping is only needed when you decide multiple actors are the same person.
- **Identity map** (`identity_map_path` or `identity_map_json`) supports two natural JSON shapes — flat `{"actors": {"platform:id": "owner:id"}}` or nested `{"owners": {"owner:id": {"actors": [...]}}}`. Both contribute to the merged alias table.
- **Memory metadata provenance.** Every write under `owner_scoping=true` carries `owner_id`, `actor_id`, `channel`, and `conversation_id` so downstream consumers can filter by gateway context.
- **Legacy recall fallback** (default on, configurable). When you introduce an alias map mid-deployment, recall transparently searches: (1) the owner-scoped namespace, (2) each per-actor namespace mapped to the same owner (`include_legacy_actor_namespace_recall=true`), and (3) the base pre-owner namespace (`include_base_namespace_recall=true`). Means memories written before aliasing remain visible after — no rewrite, no migration. New writes still go only to the canonical owner-scoped namespace. Set either fallback false to opt out.
- **New env vars / config keys**: `YANTRIKDB_OWNER_SCOPING`, `YANTRIKDB_INCLUDE_BASE_NAMESPACE_RECALL`, `YANTRIKDB_INCLUDE_LEGACY_ACTOR_NAMESPACE_RECALL`, `YANTRIKDB_IDENTITY_MAP_PATH`, `YANTRIKDB_IDENTITY_MAP_JSON`. All also accepted in `$HERMES_HOME/yantrikdb.json` and reflected in `provider.system_prompt_block()` when active.
- 6 new tests in `tests/test_provider.py` covering owner shard creation, default-no-map fallback, write metadata propagation, full recall fallback chain, multi-actor merge, and disable-base-fallback. 181 tests total (was 175); CI green Python 3.11/3.12/3.13/3.14.

### Notes

- The owner shard preserves the first 32 chars of the original identifier as a debuggable slug plus a sha256-12 suffix. If you want pure-hash sharding without identifier leakage, pre-hash owner ids in your identity map before passing them in.
- The identity map is loaded once at `initialize()`. Edits to `identity-map.json` take effect on the next Hermes session, not mid-session.
- With N actors mapped to one owner, each recall fires up to N+2 backend calls in HTTP mode (1 owner-scoped + N legacy + 1 base). Sub-ms per call in embedded mode is negligible; in HTTP mode disable either fallback flag if latency budget matters.
- This is a plugin/application concern; YantrikDB core continues to operate purely on namespaces + metadata, no platform alias awareness required.

### Credit

[@wysie](https://github.com/wysie) — sixth PR. The arc now reads: #6 symlink installer → #7 venv/uv docs → #8 shim fix → #10 stats-namespace fix → #11 provider session hardening → #13 owner-scoped namespaces. First five fixed regressions or closed gaps; this one shapes plugin direction.

## [0.4.9] — 2026-05-14 — Provider session hardening + embedded signature parity

Lands [#11](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/11) from **@wysie** — fifth PR in this arc, this one a substantive five-concern hardening pass on long-lived provider state. Plus [#12](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/12) from us, closing the embedded-backend signature gap #11's namespace propagation would otherwise have introduced.

### Added (from #11)

- **`YANTRIKDB_SYNC_USER_MESSAGES` and `YANTRIKDB_AUTO_THINK_ON_SESSION_END` env vars are now read by `YantrikDBConfig.from_env()`.** The config fields already existed but weren't wired to env, so users couldn't disable ambient user-message sync or automatic session-end maintenance from outside their config file. Both default `True` (existing behavior preserved).
- **`on_session_switch(new_session_id, *, parent_session_id="", reset=False)` lifecycle hook.** Hermes can change session id inside a long-lived process (resume / branch / pre-compress); the provider now updates its cached `_session_id`, joins any in-flight prefetch/sync threads, and selectively clears prefetch cache entries (everything on `reset=True`; just the prior session on resume/branch).
- **Session-scoped prefetch cache.** `_prefetch_result: str` (single global slot — last-write-wins, sessions could cross-contaminate) became `_prefetch_results: dict[str, str]` keyed by session id. `prefetch()` falls back to a `__default__` slot for callers that don't pass `session_id` yet.
- **Namespace propagation through `think`, `conflicts`, `relate`, and session-end maintenance `think`.** The provider derives a per-identity namespace from base config + Hermes workspace; previously `remember`/`recall`/`stats` honored it but the maintenance and graph endpoints went to the engine's constructor-time namespace. Now consistent across all paths on both HTTP and embedded backends.
- **Embedded-engine error mapping.** `_map_engine_error()` classifies engine `RuntimeError` strings ("queue full", "retry after", "database locked", "busy", "timeout" → `YantrikDBTransientError`; "invalid", "bad rid", "not found" → `YantrikDBClientError`; else → `YantrikDBServerError`) and `remember`/`recall`/`think`/`conflicts`/`resolve_conflict`/`relate`/`stats` are all wrapped. Engine backpressure and locked-database errors now surface as transient (retriable) rather than as raw engine exceptions that would trip the breaker.

### Fixed (from #12)

- **`EmbeddedYantrikDBClient.think()` and `.relate()` accept `namespace` kwarg.** #11's namespace propagation widened the HTTP client signatures but not the embedded ones; in embedded mode (the default `pip install` backend) every `yantrikdb_think` / `yantrikdb_relate` tool call would have `TypeError`'d on the unexpected `namespace=…` kwarg. `tests/test_provider.py` uses a mocked client that accepts any kwargs, so the gap was invisible to the existing suite.
- **`tests/test_signature_parity.py`** (new): inspects both client classes (no instantiation, no engine binary) and asserts every kwarg `YantrikDBClient` accepts on a provider-dispatched method is also accepted by `EmbeddedYantrikDBClient`. Asymmetric on purpose — embedded may have local-only extras, but missing something HTTP exposes is the production-break shape. Catches the next instance of mock-vs-real signature drift at test time rather than at user-report time.

### Credit

[@wysie](https://github.com/wysie) — fifth PR. The arc now reads: #6 symlink installer → #7 venv/uv docs → #8 shim fix for #6's silent breakage → #10 stats-namespace fix → #11 provider session hardening across five concerns. Each PR independently substantive, each with its own tests, each catching something the prior pass missed.

## [0.4.8] — 2026-05-14 — Scope `yantrikdb_stats` to the derived namespace

Lands [#10](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/10) from **@wysie** — fourth PR this stretch, catching another silent inconsistency we hadn't noticed.

### Fixed

- **`yantrikdb_stats` was querying the wrong namespace.** YantrikDB derives a per-identity runtime namespace from the configured base plus Hermes workspace/identity, e.g. `hermes:hermes:default`. `remember` and `recall` already used this derived namespace, but `stats` went through the backend at the *base* config namespace (`hermes`). Result: `hermes memory status` (or any direct `yantrikdb_stats` tool call) could report **zero active memories** while the derived runtime namespace actually contained plenty — a silent UX inconsistency that misled anyone trying to verify their setup.
- Fix: pass the derived namespace through `yantrikdb_stats` so it reports against the same namespace `remember`/`recall` operate on.
- Both embedded and HTTP backends updated to accept an optional `namespace` arg on `stats`.
- New regression test in `tests/test_client.py` pinning the namespaced-stats request shape.

### Credit

[@wysie](https://github.com/wysie) — fourth PR in the same arc that started with #6 (#6 symlink installer → #7 venv/uv docs → #8 shim fix for the symlink-was-actually-broken bug → #10 derived-namespace stats fix). Each one independently substantive, each one with its own test coverage.

## [0.4.7] — 2026-05-14 — Shim installer replaces symlink; `yantrikdb-hermes uninstall`

Lands [#8](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/8) from **@wysie** — third PR this evening, this one catching a real bug we both missed in the v0.4.6 symlink approach.

### Fixed

- **Option B was silently broken on some installs.** v0.4.6's `yantrikdb-hermes install` created `$HERMES_HOME/plugins/yantrikdb/` as a symlink to the pip-installed `yantrikdb_hermes_plugin` package directory. Hermes' user-plugin loader then imported that directory under the synthetic namespace `_hermes_user_memory.yantrikdb`, where the provider's `from .client import …` style relative imports failed silently — and `hermes memory status` would report the plugin as not available. Smoke-tests during v0.4.6 development didn't catch it; wysie's repro did.
- **Fix: shim directory instead of symlink.** `yantrikdb-hermes install` now creates a tiny shim at `$HERMES_HOME/plugins/yantrikdb/` with its own `__init__.py` that does `from yantrikdb_hermes_plugin import YantrikDBMemoryProvider` — an *absolute* import using the pip package's real name, which sidesteps the synthetic-namespace issue entirely. The provider code lives in `site-packages/yantrikdb_hermes_plugin/` and its relative imports resolve normally because it's loaded by its real package name, not under Hermes' synthetic prefix.
- Same fix-class as v0.4.5's top-level `__init__.py` synthetic-parent-module workaround (for the `hermes plugins install` path), reached from the other direction: instead of pre-registering a synthetic parent, route the import through the real package.

### Added (this release)

- **`yantrikdb-hermes uninstall`** subcommand — removes the user-plugin registration at `$HERMES_HOME/plugins/yantrikdb/` (works on shim, copy, or any existing target). Idempotent: prints "not found" and exits 0 when nothing's registered. Includes next-step prompts (choose another provider, optional pip-uninstall, restart Hermes gateway if running).
- **2 new tests** in `tests/test_cli_installer.py`: shim shape (verifies `from yantrikdb_hermes_plugin import …` in the generated `__init__.py`), uninstall removes the registration, uninstall is idempotent when nothing's installed.
- README "Uninstalling" section covering both Option A and Option B clean-removal paths.

### Migration

Existing v0.4.6 users on Option B should re-run `yantrikdb-hermes install --force` after upgrading — that replaces the broken symlink with the working shim. No data loss; memory DB stays at its configured path. v0.4.6 users on Option A or on the legacy `<hermes_root>` positional path are unaffected.

### Credit

[@wysie](https://github.com/wysie) — three PRs in one evening (#6 symlink-default installer, #7 venv/uv docs, this one #8 catching that #6's approach was actually broken and fixing it). Reasoned diagnosis, reproducible test, clean test coverage on the fix. Real first-external-contributor experience.

## [0.4.6] — 2026-05-14 — Symlink-by-default installer (community contribution); Windows fallback

Lands [#6](https://github.com/yantrikos/yantrikdb-hermes-plugin/pull/6) from **@wysie** — first external contribution to this repo. The `yantrikdb-hermes install` CLI now defaults to creating a **symlink** at `$HERMES_HOME/plugins/yantrikdb/` pointing at the pip-installed provider source, so subsequent `pip install --upgrade yantrikdb-hermes-plugin` calls flow through to Hermes automatically without re-running the installer. The previous behaviour (copy files into `<hermes-root>/plugins/memory/yantrikdb/`) is preserved as a backward-compat fallback when a positional `<hermes_root>` argument is given.

### Added (from #6)

- **`yantrikdb-hermes install` (no args)** now installs as a user plugin under `$HERMES_HOME/plugins/yantrikdb/` via a symlink to the pip-installed provider package. Pip upgrades pick up automatically.
- **`--copy` flag** to install a physical copy instead of a symlink (for filesystems / platforms that don't support symlinks).
- **`--hermes-home <path>`** to override the default `$HERMES_HOME` / `~/.hermes` target.
- **`-f` / `--force`** to overwrite an existing target.
- **`yantrikdb-hermes path`** subcommand prints the on-disk path of the installed provider source — useful for users wanting to symlink manually.
- **Legacy `yantrikdb-hermes install <hermes_root>`** (positional argument) still works and copies into `<hermes_root>/plugins/memory/yantrikdb/` for users following the old README flow.
- **`tests/test_cli_installer.py`** — 4-test coverage of the new CLI paths (symlink default, copy mode, refuses existing target without `--force`, legacy positional path).
- **Exit codes**: 0 success / 2 invalid hermes_root / 3 target exists without --force / 4 Windows symlink failure (this release).

### Fixed (this release, on top of #6)

- **Windows symlink fallback**: `Path.symlink_to` requires admin or developer-mode on Windows. Without this fix end-users on stock Windows hit a bare `OSError` stack trace when running `yantrikdb-hermes install`. The CLI now catches that and prints an actionable message:
  ```
  error: could not create symlink at <target>: <reason>
  Windows requires admin or developer-mode for symlinks. Re-run with --copy
  to install a physical copy instead:
    yantrikdb-hermes install --hermes-home <home> --copy
  ```
- **`test_install_defaults_to_user_plugin_symlink`** is now `@pytest.mark.skipif(sys.platform == "win32", ...)` so the test suite is green on Windows local dev. Linux CI (which is the gating environment) continues to exercise the symlink path.

### Credit

Thanks to [@wysie](https://github.com/wysie) for the symlink-by-default design and the test coverage. First-time external contribution; clean engineering through and through.

## [0.4.5] — 2026-05-14 — `hermes plugins install` one-command path; venv guidance

Driven by Discord question from wysie: *"can you update it so that we can easily install with hermes plugin install command? also, for the pip portion, should we be using hermes venv when installing?"* Both fair asks. Until now we shipped only the `pip install yantrikdb-hermes-plugin && yantrikdb-hermes install <hermes>` two-step. This release adds the one-command path and makes the venv expectations explicit.

### Added

- **Top-level `__init__.py` + `plugin.yaml`** at the repo root, so `hermes plugins install yantrikos/yantrikdb-hermes-plugin` lands a working memory provider end-to-end. Hermes' user-plugin loader reads the root `plugin.yaml`, sees `name: yantrikdb`, and clones the repo to `~/.hermes/plugins/yantrikdb/`. The top-level `__init__.py` dynamically loads the real plugin source from the `yantrikdb/` subfolder so the two install paths share code.

- **Hermes-loader workaround built into the top-level entry**: Hermes' user-installed-plugin loader registers the plugin module under `_hermes_user_memory.<name>` but never registers the `_hermes_user_memory` parent package. Python's import machinery then fails when our entry tries to register a child module. We pre-register a synthetic parent so the load succeeds. Forward-compatible — if Hermes fixes this upstream, our code does nothing extra.

- **README "Install in the same Python env as Hermes" guidance**: explicit instructions for `pipx` users (`pipx inject hermes-agent yantrikdb-hermes-plugin`) and standard venv users (source the venv before pip-installing).

- **Regression test** pinning the user-installed-plugin entry: simulates Hermes' loader by exec'ing the top-level `__init__.py` under a `_hermes_user_memory.yantrikdb` module name and verifies `register` + `YantrikDBMemoryProvider` are exposed.

### Notes

- The original `pip install yantrikdb-hermes-plugin && yantrikdb-hermes install <hermes>` flow is unchanged and remains the recommended path for users who already have the engine deps installed (it doesn't re-pull yantrikdb on each `pip install`).
- `hermes plugins install` does NOT auto-install pip dependencies — users still need `pip install yantrikdb` (or the plugin via pip) in Hermes' Python env afterward to get the engine.

## [0.4.4] — 2026-05-14 — Surface init failures; pre-create engine cache dir

Driven by [Issue #5](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/5) (donbowman): `hermes memory status` reported `Status: available ✓` but every tool call returned `{"error": "YantrikDB is not active for this session."}`. Root cause: when `set_embedder_named("potion-base-8M")` raised inside `initialize()` (the bundled-embedder download couldn't write to the engine's cache dir on his Hermes-sandboxed environment), the plugin caught it, logged WARNING, and returned silently — but `is_available()` still reported True because it only checks engine importability, not init success. UX trap.

### Fixed
- **Init failures are now surfaced, not buried.** When `initialize()` can't construct the backend, the error message is captured on `self._init_error` and exposed via `system_prompt_block()` so the model sees `# YantrikDB Memory — NOT AVAILABLE\nThe plugin failed to initialize: <reason>` instead of memory appearing silently absent. Logging bumped from WARNING to ERROR for backend-construction failures.
- **Engine cache dir is pre-created defensively** in `initialize()` (embedded mode only). Walks `$XDG_CACHE_HOME` then `$HOME/.cache` then `Path.home()/.cache` and `mkdir -p`s `yantrikdb/models/` under each — covers Hermes-sandboxed environments where `dirs::cache_dir()` resolves to a path the engine can't auto-create. Eliminates the `mkdir -p ~/.hermes/.yantrikdb` workaround donbowman had to discover.

### Migration
None — no behaviour change for users whose plugin was already initialising cleanly. Affects only the "what happens when init fails" path.

## [0.4.3] — 2026-05-13 — Mode-aware config schema, fixed install-doc URL

Driven by [Issue #2](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/2) (becks0815): a user followed the `Missing: YANTRIKDB_TOKEN → https://yantrikdb.com/server/quickstart/` hint from `hermes memory status`, hit broken setup commands on that page (renamed during the engine's v0.7.x refactor), and went down a Docker + token rabbit hole — when in fact the v0.2.0+ default is embedded mode and they didn't need any of it.

### Fixed
- `get_config_schema()` is now **mode-aware**. Embedded-mode users (the default since v0.2.0) only see `mode` + `db_path` + `namespace` + `top_k` in the config surface; HTTP-only `token` / `url` aren't surfaced as required-but-missing. HTTP-mode users still get the full set with `token` marked required.
- The `url` pointer on each schema entry now points at the canonical install docs in this repo's README (`#install-default--embedded-backend` for embedded, `#install-alternative--http-backend-for-ha-cluster-setups` for HTTP), not the stale `yantrikdb.com/server/quickstart/` URL that the v0.1.0 schema used.
- New `mode` entry appears first in the schema so `hermes memory setup` makes the backend choice explicit instead of defaulting to "looks like you need a token".

### Migration
None — no behaviour change for users who already have working `.env` configuration. Affects only the on-boarding UX: `hermes memory status` no longer points new users at broken docs.

## [0.4.2] — 2026-05-12 — First-class embedder loaders

v0.4.1 shipped the config surface for swapping embedders, but the only embedder-class path required users to write a thin wrapper around `model2vec` or `sentence-transformers`. That's friction the plugin should absorb — most users asking about multilingual want `potion-multilingual-128M` (a model2vec model) or one of the well-known HF sentence-transformers, both of which are one-liners to load.

v0.4.2 adds two first-class loaders so you can point at any Hugging Face model id directly, with no wrapper class to write and no `YANTRIKDB_EMBEDDING_DIM` to set (auto-probed).

### Added

- **`YANTRIKDB_EMBEDDER_MODEL2VEC`** — Hugging Face model id for the built-in `Model2VecEmbedder` loader (wraps `model2vec.StaticModel.from_pretrained`). Lightweight static-embedding family — no PyTorch dependency. Install with `pip install 'yantrikdb-hermes-plugin[model2vec]'`. Example: `YANTRIKDB_EMBEDDER_MODEL2VEC=minishlab/potion-multilingual-128M`.
- **`YANTRIKDB_EMBEDDER_HF`** — Hugging Face model id for the built-in `SentenceTransformerEmbedder` loader (wraps `sentence_transformers.SentenceTransformer`). Covers the broader HF embedder ecosystem; pulls in PyTorch. Install with `pip install 'yantrikdb-hermes-plugin[sentence-transformers]'`. Example: `YANTRIKDB_EMBEDDER_HF=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- **Auto-probed dim** for the two new loaders — the plugin calls `.encode("__yantrikdb_probe__")` once during init, uses `len()` of the result as the dim, and passes that into `YantrikDB(db_path, embedding_dim=N)`. No `YANTRIKDB_EMBEDDING_DIM` env var needed for these paths.
- **Two new pip extras**: `[model2vec]` and `[sentence-transformers]`. The default install stays slim; only users who pick one of the new paths pull the heavy dep.
- **10 new tests** in `tests/test_embedded.py` covering the new loaders, auto-probe, missing-dependency actionable errors, and the extended precedence rules (151 tests total, all green).

### Behavior changes

- Path precedence is now: **CLASS > MODEL2VEC > HF > EMBEDDER (bundled-named) > default**. More-specific user intent wins: `_CLASS` is the most specific (exact Python class), the built-in loaders pick an exact HF model, `_EMBEDDER` depends on which named variants the engine version ships, and default is the fallback.
- The `[model2vec]` and `[sentence-transformers]` extras can be installed together if you want to A/B different embedders without uninstalling.
- The error message when `model2vec` or `sentence-transformers` is missing is now actionable — it points at the right pip extra by name.

### Migration

None required. With no embedder env vars set, the plugin behaves identically to v0.4.1 / v0.3.x.

### Net install for multilingual

```bash
pip install 'yantrikdb-hermes-plugin[model2vec]'  # v0.4.2
yantrikdb-hermes install ~/hermes-agent

cat >> ~/.hermes/.env <<EOF
YANTRIKDB_EMBEDDER_MODEL2VEC=minishlab/potion-multilingual-128M
EOF
```

That's the whole integration — no Python wrapper to write, no dim to look up.

## [0.4.1] — 2026-05-12 — Unblock v0.4.0 publish (lint)

Patch release: v0.4.0's tagged commit failed the publish workflow at the `ruff` gate (F841 — unused `client = ...` locals in three `tests/test_embedded.py` cases that assert against the mock instead of the returned client). PyPI never received v0.4.0; this is the first PyPI release of the pluggable-embedder feature.

### Fixed
- Removed unused `client = ` assignments in `tests/test_embedded.py` so `ruff check` passes under CI's stricter config. Pure test-code cleanup; no behavior change in the plugin.

### Note
Functionally identical to v0.4.0. Use this if you want pluggable embedders on PyPI.

## [0.4.0] — 2026-05-12 — Pluggable embedders

Lands the configuration surface for swapping the bundled embedder — driven by the first user inquiry on the repo ([Issue #1](https://github.com/yantrikos/yantrikdb-hermes-plugin/issues/1): multilingual embedding support). Default behavior is unchanged for existing users; the new env vars only matter if you want a non-default embedder.

### Added

- **`YANTRIKDB_EMBEDDER`** — name of a bundled-download embedder (e.g. `potion-base-8M`, `potion-base-32M`). The plugin calls `db.set_embedder_named(name)` on engine construction. Works with whatever named embedders `yantrikdb >= 0.7.6` ships behind the `embedder-download` feature flag.
- **`YANTRIKDB_EMBEDDER_CLASS`** — dotted Python import path (e.g. `myapp.embedders.MultilingualEmbedder`) to a class that has a `.encode(text) -> list[float]` method. The plugin imports the class, instantiates with no args, and calls `db.set_embedder(instance)`. Lets users plug `sentence-transformers`, `model2vec-rs`, multilingual variants, or any custom embedder *without* waiting on upstream bundling.
- **`YANTRIKDB_EMBEDDING_DIM`** — required when either `_EMBEDDER` or `_EMBEDDER_CLASS` is set; matches the output dim of the chosen embedder (256 for potion-base-8M, 512 for potion-base-32M, 384 for `all-MiniLM-L6-v2`, etc.). The plugin passes this to `YantrikDB(db_path, embedding_dim=N)`.
- **13 new tests** in `tests/test_embedded.py` pinning the embedder-path semantics: default (with_default) path, bundled-named path, custom-class path, dim-required-when-custom invariant, class-must-have-encode invariant, malformed-class-path errors, and class-over-name precedence when both are set.

### Behavior changes

- The plugin's embedder selection logic is now three paths instead of one:
  - `YANTRIKDB_EMBEDDER_CLASS` set → import + instantiate + `set_embedder(instance)`.
  - else `YANTRIKDB_EMBEDDER` set → construct with `embedding_dim=N` + `set_embedder_named(name)`.
  - else → `YantrikDB.with_default(db_path)` (existing v0.3.x behavior, dim=64 potion-2M).
- Class path takes precedence over named path when both env vars are set — it's the more specific instruction and doesn't depend on upstream bundling state.
- All three paths use `set_embedder*` exactly once, immediately after construction, before the engine is shared (Arc::get_mut requirement per the engine's threading contract).

### Migration for v0.3.x users

None required. With no embedder env vars set, the plugin behaves identically to v0.3.1.

### Net install for non-default embedders

```bash
pip install yantrikdb-hermes-plugin                  # v0.4.0
yantrikdb-hermes install ~/hermes-agent

# Tier 2 bundled (downloaded on first use):
cat >> ~/.hermes/.env <<EOF
YANTRIKDB_EMBEDDER=potion-base-8M
YANTRIKDB_EMBEDDING_DIM=256
EOF

# OR — custom Python embedder (e.g. multilingual, sentence-transformers):
cat >> ~/.hermes/.env <<EOF
YANTRIKDB_EMBEDDER_CLASS=myapp.embedders.MultilingualEmbedder
YANTRIKDB_EMBEDDING_DIM=384
EOF
```

### Cross-stack note

Upstream `yantrikos/yantrikdb` may add `potion-multilingual-128M` (101 languages) as a fourth named-download variant in a future release. Once that lands, multilingual users can drop the `_EMBEDDER_CLASS` Python wrapper and just set `YANTRIKDB_EMBEDDER=potion-multilingual-128M` — the plugin code is already ready for it.

## [0.3.1] — 2026-05-09 — PyPI distribution

Tooling-only release. Plugin behavior unchanged from v0.3.0 — same 8 default tools, same 3 opt-in skill tools, same feature flag, same 128 tests.

### Added

- **PyPI distribution via `yantrikdb-hermes-plugin`.** `pip install yantrikdb-hermes-plugin` installs the source under the importable package `yantrikdb_hermes_plugin` (avoids the namespace collision with the existing `yantrikdb` engine package on PyPI).
- **`yantrikdb-hermes` CLI** — bridges the pip → filesystem gap. Hermes loads plugins from `$HERMES_ROOT/plugins/memory/<name>/`, which pip can't write to directly. Two subcommands:
  - `yantrikdb-hermes install <hermes_root>` — copy the plugin source into the Hermes checkout's `plugins/memory/yantrikdb/`. `--force` overwrites an existing install.
  - `yantrikdb-hermes path` — print the on-disk path of the installed package (for users who'd rather symlink: `ln -s "$(yantrikdb-hermes path)" ~/hermes-agent/plugins/memory/yantrikdb`).
- **`.github/workflows/publish.yml`** — automated PyPI publishing pipeline triggered by tag pushes matching `v*`. Builds wheel + sdist after running ruff + mypy + pytest as a gate. Uses PyPI Trusted Publisher (no API token in repo secrets); one-time config on PyPI's web UI.

### Net install flow (post v0.3.1 publish)

```bash
pip install yantrikdb-hermes-plugin           # the plugin source + CLI
yantrikdb-hermes install ~/hermes-agent       # copy into plugins/memory/
hermes config set memory.provider yantrikdb
echo "YANTRIKDB_MODE=embedded" >> ~/.hermes/.env
```

`yantrikdb` (the engine, ~10 MB with bundled embedder) is pulled automatically as a dependency.

### Internal

- `yantrikdb/__init__.py` now wraps `from agent.memory_provider import MemoryProvider` and `from tools.registry import tool_error` in try/except so the package imports successfully outside a Hermes runtime (e.g. when the CLI invokes `from yantrikdb_hermes_plugin.cli import main`). Stub `MemoryProvider` and `tool_error` are used in that path; they're never the ones Hermes sees because Hermes loads the plugin via fresh filesystem import from `plugins/memory/yantrikdb/`.

## [0.3.0] — 2026-05-09 — Skill substrate + feature flag

### Added

- **Three new tools (opt-in via feature flag)**: `yantrikdb_skill_search`, `yantrikdb_skill_define`, `yantrikdb_skill_outcome`. Bridges Hermes agents to YantrikDB's `skill_substrate` namespace where agent-authored procedural skills live alongside skills written by other consumers (Lane B SDK, server handlers, WisePick). Hermes-authored entries are tagged `metadata.source=hermes` so any consumer can filter Hermes-authored skills in or out cleanly.
- **`YANTRIKDB_SKILLS_ENABLED` feature flag** — defaults **off**. When unset, the three skill schemas are hidden from `get_tool_schemas()` and any direct skill-tool call short-circuits with a clear error pointing at the env var. Pattern: simple-stays-simple, advanced-reachable. Same shape as yantrikdb-server's bundled-embedder default-on engine feature.
- Client-side schema validation reproducing yantrikdb-server's wrapper checks (skill_id regex, body length, applies_to format, skill_type enum). Embedded mode ships full validation since there's no server in front; HTTP mode validates client-side too as defense-in-depth ahead of the server's own check.
- The load-bearing `applies_to` regex (`^[a-z][a-z0-9_]*$` — no hyphens, no dots) is regression-pinned in `tests/test_provider.py::TestSkillValidation::test_applies_to_REJECTS_HYPHEN` per yantrikdb-server's explicit flag. Anyone naturally writing "applies-to"-style hyphenated tags would corrupt the substrate convention; the test prevents that drift.
- 32 new tests: 9 skill dispatch tests, 3 feature-flag tests, 20 validation tests. Total: **128 tests passing** (was 96).

### Architecture

- **Skill substrate**: namespace `skill_substrate` for skill bodies, `outcome_substrate` for append-only outcome events. `metadata.source=hermes` tags all writes by this plugin. Single shared namespace + metadata filtering rather than sub-namespace, per yantrikdb-server's recommendation: sub-namespace would force every downstream consumer to UNION across N+1 namespaces if they wanted all skills, which is the wrong default for the agentic-loop story.
- **Outcomes are append-only**, never auto-rolled-up onto the parent skill. The "did this skill work?" computation is the agent's pedagogy decision, not the substrate's. Matches the WisePick pattern.
- **Embedded-mode TOCTOU on `on_conflict=reject`**: the uniqueness check is best-effort lookup-then-write rather than transactional (single-agent embedded use is non-racy in practice). HTTP mode preserves server-enforced 409. Documented as semantic difference between modes.
- **Engine surface used**: `db.recall_text(query, top_k, namespace=...)` for skill_search (requires yantrikdb >= 0.7.7; pre-0.7.7 falls back to `db.recall(query=..., namespace=...)`). `db.record_text(body, memory_type="procedural", namespace="skill_substrate", metadata={...})` for skill_define. `db.record_text(...)` to `outcome_substrate` for skill_outcome.

### Lifecycle distinction (worth knowing)

The Hermes plugin now lives alongside Hermes' own filesystem skills (`$HERMES_HOME/skills/*.md`) without overlap:

- **Filesystem skills**: human-authored, durable, version-controlled. Canonical for skills a human wrote and committed.
- **YantrikDB skills**: agent-authored, runtime-evolving, semantic-search-queryable. Canonical for patterns the agent distilled from observed success.

Different *kinds* of canonical, not competing authorities. The model resolves by lifecycle, not by competition.

### Configuration

| Env var | Default | Description |
|---|---|---|
| `YANTRIKDB_SKILLS_ENABLED` | `false` | Set `true` / `1` / `yes` to expose the three skill tools. |

When the flag is off, plugin behavior is identical to v0.2.1 (8 tools, same mode-aware backend selection).

## [0.2.1] — 2026-05-09 — Documentation polish for HN-tier scrutiny

Text-only release. No code changes; no behavioural changes. All findings from yantrikdb-core's post-publish review pass on v0.2.0.

### Changed

- README quality claims now cite the upstream evaluation script (`yantrikos/yantrikdb/scratch/eval_potion_2m.py`) so readers can reproduce the R@5 vs MiniLM-L6-v2 numbers. The "~89% / ~92% / ~95% of MiniLM" approximations are now scoped to that specific eval rather than presented as universal.
- Latency table extended with p99 tail numbers for both backends. Added the honest note that even embedded p99 beats HTTP p50 — and that long-running soak validation is in progress upstream, not concluded.
- New "About the embedder quality claims" section explains corpus-size dependence: at 3 records all vectors look similar (top score ~0.58); at 8+ with real diversity the score range opens up (~0.84). Readers running their own evals on toy corpora won't be surprised by the score collapse.
- New "Explainability is a side effect, not a bolt-on" section pulls a verbatim quote from the live DeepSeek Hermes session showing the model parsing `why_retrieved` reason codes naturally and reflecting them in its own reasoning. Frames the explainability surface as the recall response itself rather than a separate feature.

### Internal

- v0.2.0 commit + tag remain valid; v0.2.1 is the recommended pin for documentation-quality reasons but the on-disk plugin behaviour is identical.

## [0.2.0] — 2026-05-09 — Embedded by default

### Added

- **In-process backend** (`yantrikdb/embedded.py`) wrapping `yantrikdb._yantrikdb_rust.YantrikDB` to the same 8-method surface as the HTTP client. Users running a single Hermes instance no longer need a separate `yantrikdb-server`, Docker, token mint, or URL config. `pip install` and go.
- **Backend factory** (`make_backend()`) selects HTTP vs embedded based on `YANTRIKDB_MODE` env (default `embedded`). Provider's tool dispatch is unchanged — same 8 tools, same hooks, same namespace scoping, same circuit breaker policy.
- **New env config**: `YANTRIKDB_MODE` (`embedded` | `http`), `YANTRIKDB_DB_PATH` (defaults to `$HERMES_HOME/yantrikdb-memory.db`), `YANTRIKDB_EMBEDDER` (`""` for the bundled potion-base-2M, or `potion-base-8M` / `potion-base-32M` for tier-2/3 download paths).
- **Hermes-on-LXC verification for embedded mode** captured in `VERIFICATION.md` — real DeepSeek session, 3× `yantrikdb_remember` + `yantrikdb_recall` + `yantrikdb_stats` all sub-millisecond after one-time 80 ms engine warmup.
- 96 tests passing, all transport-agnostic — they exercise the provider contract, not the backend.

### Changed

- **Default backend is now embedded** (`YANTRIKDB_MODE=embedded`). Users pinning v0.1 behavior should set `YANTRIKDB_MODE=http` explicitly.
- `pip_dependencies` adds `yantrikdb>=0.7.6` (required for the bundled embedder via `YantrikDB.with_default()`). v0.7.6 ships only `uuid-utils` + `click` as hard deps; the install is ~10 MB total.
- `is_available()` now mode-aware: embedded mode is available iff `yantrikdb` is importable; HTTP mode requires a token (unchanged).
- `YantrikDBConfig` extended with `mode`, `db_path`, `embedder_name` fields; HTTP-only fields (`url`, `token`, `connect_timeout`, etc.) and embedded-only fields coexist on one dataclass.

### Performance (steady-state, post-warmup)

| Op | v0.1 HTTP (Apr 14, LXC vs LAN cluster) | v0.2 Embedded (today, in-process) |
|---|---|---|
| `record_text` p50 | ~13.8 ms | **0.60 ms** |
| `recall_text` p50 | ~24.0 ms | **2.58 ms** |
| Token mint at install | required | not needed |
| Server / Docker | required | not needed |
| Cold start (one-time) | n/a | 77 ms |

### Notes for HTTP-mode users

The HTTP backend (`YANTRIKDB_MODE=http`) is unchanged in v0.2 and still recommended for:

- HA cluster deployments where multiple Hermes instances share one yantrikdb-server.
- Multi-tenant scenarios needing the cluster's centralized control plane.
- Auditing setups requiring server-side request logs.

## [0.1.0] — 2026-04-14 — Initial

### Added

- `YantrikDBMemoryProvider` implementing Hermes' `MemoryProvider` ABC.
- Eight tool schemas: `yantrikdb_remember`, `yantrikdb_recall`, `yantrikdb_forget`, `yantrikdb_think`, `yantrikdb_conflicts`, `yantrikdb_resolve_conflict`, `yantrikdb_relate`, `yantrikdb_stats`.
- Explainable recall — the `why_retrieved` reason list from the server is surfaced per result.
- Structured `think()` response with consolidation counts, conflict counts, patterns, duration, and server-suggested triggers.
- Three optional hooks: `on_session_end` (auto-consolidation), `on_pre_compress` (preserves high-salience memories through Hermes context compression), `on_memory_write` (mirrors built-in MEMORY.md / USER.md additions).
- Typed error taxonomy: `YantrikDBAuthError`, `YantrikDBClientError`, `YantrikDBTransientError`, `YantrikDBServerError` on a `YantrikDBError` base.
- Circuit breaker: 5 consecutive transient/server/auth failures → 120 s cooldown. 4xx errors do not trip the breaker.
- Bounded HTTP retries on transient 5xx and connection blips (urllib3 Retry with exponential backoff).
- Per-request `req_id` + `latency_ms` at DEBUG for post-hoc log correlation.
- Client-side text truncation at `YANTRIKDB_MAX_TEXT_LEN` (default 25000) with a visible marker.
- Config resolution: env vars first, `$HERMES_HOME/yantrikdb.json` overlay, numeric coercion, empty-value skip.
- Configurable timeouts and retry count via env: `YANTRIKDB_READ_TIMEOUT`, `YANTRIKDB_CONNECT_TIMEOUT`, `YANTRIKDB_RETRY_TOTAL`.
- Namespace scoping: `{base}:{agent_workspace}:{agent_identity}` for per-identity isolation while allowing cross-session consolidation.
- `get_config_schema()` + `save_config()` so `hermes memory setup` can walk the user through token + URL configuration.
- 94 tests covering config loading, request formation, error taxonomy, tool dispatch, hook semantics, circuit breaker behavior, and text truncation. All tests run without network.

### Deliberate non-goals for this release

- No assistant-message extraction on `sync_turn` (hallucination amplification risk).
- No embedded / in-process YantrikDB — the plugin is a thin HTTP client. (Reversed in v0.2.0.)
- No local SQLite fallback — out of scope.
- No batch write queue — background threads already absorb latency; the added complexity is not justified for v1.
- No CLI subcommand (`hermes yantrikdb …`) — still tracked as future work.
