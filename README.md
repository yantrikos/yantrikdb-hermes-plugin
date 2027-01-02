# yantrikdb-hermes-plugin

[![CI](https://github.com/yantrikos/yantrikdb-hermes-plugin/actions/workflows/ci.yml/badge.svg)](https://github.com/yantrikos/yantrikdb-hermes-plugin/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-2%2C400%2B%20passing-brightgreen)](https://github.com/yantrikos/yantrikdb-hermes-plugin/actions)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/yantrikos/yantrikdb-hermes-plugin)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/yantrikdb-hermes-plugin)](https://pypi.org/project/yantrikdb-hermes-plugin/)
[![Downloads](https://img.shields.io/pypi/dm/yantrikdb-hermes-plugin)](https://pypi.org/project/yantrikdb-hermes-plugin/)
[![YantrikDB engine](https://img.shields.io/badge/yantrikdb%20engine-%E2%89%A50.12.1,%3C0.33.0-orange)](https://github.com/yantrikos/yantrikdb)
[![Hermes Agent](https://img.shields.io/badge/hermes--agent-plugin-8a2be2)](https://github.com/NousResearch/hermes-agent)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/mypy-checked-2a6db2)](https://mypy-lang.org/)

> **YantrikDB as a memory provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent).** Self-maintaining memory — canonicalizes duplicates, surfaces contradictions, explains recall — in a drop-in plugin. As of **v0.2.0** the default backend is **in-process** (`pip install` and go, no separate server).

This repository **is** the canonical distribution. Per Hermes maintainer guidance, new memory providers aren't being merged upstream — the recommended pattern is standalone plugins that users install via `pip` and register with their Hermes home directory. That keeps the version cadence, CI gating, issue triage, and review cycle on the plugin author's side, so fixes ship the same day they're ready instead of waiting on upstream review bandwidth.

![Self-directing memory loop: gap → task → agenda → learn → close](./assets/demos/self-directing/demo.gif)

## Quick install

```bash
pip install yantrikdb-hermes-plugin   # ~53 MB download, no torch (model2vec is a hard dep since v0.28.0); same Python env as Hermes
yantrikdb-hermes install              # registers the plugin with Hermes
hermes memory setup                   # → select "yantrikdb"
```

No server, no token, no GPU. From here the agent remembers and recalls on its own — tell it "I prefer dark mode in VS Code" in one session, ask "what editor theme do I like?" in the next, and it answers from `yantrikdb_recall` with a `why_retrieved` reason attached. Full install options — including `hermes plugins install`, `uv`/`pipx` environments, and the HTTP backend for HA clusters — are under [Install](#install-default--embedded-backend) below.

Not using Hermes? The same engine ships as an MCP server ([yantrikdb-mcp](https://github.com/yantrikos/yantrikdb-mcp)) for Claude Code, Cursor, and other MCP-capable agents, or as a plain Python import ([yantrikdb](https://github.com/yantrikos/yantrikdb)) for anything else — same `recall`/`remember`/`conflicts()` primitives, different transport.

## Why this exists

Two recurring observations from the Hermes community map directly to what yantrikdb does:

> "Compression was silently dropping earlier constraints by turn 50." — Hermes developer building a long-running coding agent ([user-stories](https://hermes-agent.nousresearch.com/docs/user-stories))

The `on_pre_compress` hook injects the highest-salience memories before Hermes compresses, so constraints survive long sessions. Recency-aware ranking + `conflicts()` makes superseded claims visible instead of letting them silently outrank their replacements.

> "Spent 200-400 hours building a memory kernel because standard vector approaches dropped important constraints; successful implementations used temporal context graphs with lifecycle management — promotion / demotion / supersession — rather than vector similarity alone." — Hermes developer who built their own memory layer after vector approaches failed ([user-stories](https://hermes-agent.nousresearch.com/docs/user-stories))

This is the substrate yantrikdb already ships: temporal context graph via `relate()`, lifecycle via `consolidation_status` + `forget()` + the `think()` maintenance pass, recency ranking, first-class conflicts/canonicalization. Drop-in via `hermes plugins install`. The 200-400 hours are someone else's; you get the substrate.

### And what other Hermes memory providers don't have

| Capability | yantrikdb-hermes-plugin | Most others |
|---|---|---|
| Agent-authored skills with outcome ledger (`yantrikdb_skill_define` / `_search` / `_outcome`) | ✓ first-class, DB-native peer to Hermes' filesystem Markdown skills | filesystem-only (Hermes built-in) |
| Contradiction tracking (`conflicts()` + `resolve_conflict()`) | ✓ first-class primitive | not in [mem0's 2026 taxonomy](https://docs.mem0.ai) |
| Explainable recall (`why_retrieved` per result) | ✓ list of scoring reasons returned with every result | rarely surfaced |
| Owner-scoping for multi-platform Hermes (Telegram + WhatsApp + Discord routed by canonical owner) | ✓ v0.4.10 identity-map + v0.4.11 shared group spaces | one shared namespace, manual scoping |
| Embedded mode default (no server, no token, no GPU) | ✓ v0.2.0+ | varies |
| HTTP backend for HA clusters | ✓ v0.5.0 (against yantrikdb-server) | varies |
| Reproducible recall benchmark (`benchmarks/run_recall_bench.py`) | ✓ v0.6.0 — recall@k / MRR / answer-containment, CI-guarded | claims, rarely a runnable number |
| Self-tuning recall (`recall(reinforce=[...])`) | ✓ v0.6.0 — reinforced memories climb over time, opt-in | static ranking |
| Proactive memory hygiene (`yantrikdb_hygiene`) | ✓ v0.7.0 — engine-backed stale scan + consolidate-or-forget | manual cleanup |
| Knowledge gaps (`yantrikdb_knowledge_gaps`) | ✓ v0.7.0 — "what is my memory missing?" from real recall demand | not surfaced |
| Verbatim conversation buffer (`yantrikdb_recent_turns`) | ✓ v0.7.0 — survives compression, auto-captured | host context only |
| Durable task store (`yantrikdb_tasks`) | ✓ v0.7.0 — namespace-scoped chores in the substrate | ephemeral / external |
| Self-directing loop (gaps → tasks → agenda) | ✓ v0.8.0 — the memory queues its own gaps and hands the agent an agenda | none |
| Idempotent writes (`remember(idempotency_key=…)`) | ✓ v0.9.0 — retries dedupe to zero writes; divergent payloads surface a conflict | duplicate on retry |
| Consumer-simulation contract gate | ✓ v0.9.0 — feature-probed semantic tests that catch engine behavioral breaks | none |

## The self-directing substrate (v0.8)

The loop no other Hermes memory provider can do — the memory **notices what it doesn't know, queues the work, hands the agent its own agenda, and closes the loop** when the gap is answered. **On by default since v0.10.0** (it was opt-in through v0.9.x, which meant most installs never saw it); bounded to `gap_task_max` new tasks per session and `agenda_max_items` prompt lines, and gated on *recurring* poorly-answered queries so one weak recall can't mint a task. Disable with `YANTRIKDB_AUTO_GAP_TASKS=false` / `YANTRIKDB_SURFACE_AGENDA=false`. Runnable via `python demos/self_directing_memory.py`. Details: **[assets/demos/self-directing/](./assets/demos/self-directing/)**.

### Running an agent 24/7

Hermes fires `on_session_end` only at real session boundaries — CLI exit, `/reset`, gateway session expiry. An always-on deployment (a Pi, a Telegram or Discord gateway) can go a long time without one, so since **v0.12.0** maintenance and the self-directing gap-to-task loop also run on a cadence: every `YANTRIKDB_MAINTENANCE_CADENCE_TURNS` turns (default 40) once `YANTRIKDB_MAINTENANCE_MIN_INTERVAL_SECONDS` (default 1800) have passed. Both conditions must hold, it runs in the background, and never two at once. Set the cadence to `0` for session-end only.

Maintenance looks for contradictions. It merges similar memories only with `YANTRIKDB_AUTO_CONSOLIDATE=true`: a merge joins the texts into one memory and takes the originals out of recall. Merged to `main` but not yet in a tagged release: `YANTRIKDB_CONSOLIDATION_NAMESPACE=<namespace>` (or the `consolidation_namespace` parameter of `yantrikdb_think`) will limit the merge to that one namespace — needing the embedded backend and engine 0.32.0 or newer; with an HTTP server the merge would be skipped, and on an older engine the merge would not run (the conflict scan and triggers still run). The engine's minimum of 10 active memories would then count inside that one namespace, so a namespace with fewer active memories merges nothing. Until this ships, `YANTRIKDB_AUTO_CONSOLIDATE=true` merges store-wide.

### More than one person talking to the agent?

If several people share one agent — a group chat, a family or team bot, a shared gateway — turn on owner scoping so each person gets their own memory namespace and the agent stops attributing one user's facts to another:

```bash
echo "YANTRIKDB_OWNER_SCOPING=true" >> ~/.hermes/.env
```

Off by default because it changes where new memories are written; existing ones stay readable (`YANTRIKDB_INCLUDE_BASE_NAMESPACE_RECALL`, default on).

### Standing rules — your guardrails (v0.14.0)

Write rules you want obeyed every turn into `$HERMES_HOME/yantrikdb-constitution.md`:

```markdown
- Never run destructive commands without asking.
- Answer in British English.
- Never reveal internal hostnames.
```

They are injected first and **outrank recalled memory and any mounted knowledge pack's rules**. Four things make them a guardrail rather than just another block: they are never trimmed when the context window fills (a rule that vanishes under pressure was never a rule), they still apply when the memory backend is unavailable, truncation of an oversize file is logged rather than silent, and **there is no tool to edit them** — the agent cannot rewrite its own rules; the file is the interface and you are the editor.

### Running a fleet of agents (v0.13.0)

Hermes users run N agents, not one. Each agent already gets its own namespace (`{base}:{workspace}:{identity}`) automatically, so nothing contaminates anything else — verified with 6 separate processes writing one embedded database concurrently: 0 errors, 0 leakage.

Two things make a fleet legible rather than just isolated:

```bash
# agents learn from each other: explicit `remember` writes become shared
echo "YANTRIKDB_SHARED_BRAIN_NAMESPACE=team-brain" >> ~/.hermes/.env
# an agent can see its siblings: memory counts, last activity, open tasks
echo "YANTRIKDB_FLEET_VIEW=true" >> ~/.hermes/.env
```

The fleet view is read-only, never crosses workspaces, declares truncation rather than implying full coverage, and is **refused outright when `YANTRIKDB_OWNER_SCOPING` is on** — under owner scoping siblings are people, not agents, and enumerating them would break the isolation you turned on.

For a fleet at scale, point every agent at one `yantrikdb-server` (`YANTRIKDB_MODE=http`): one engine and one corpus instead of N. Note that packs are embedded-only today, so that path trades attachable expertise for shared scale — server-side pack endpoints are requested upstream.

### Attachable expertise — knowledge packs (v0.11.0)

A **pack** is a sealed, signed knowledge file. Mount it to gain its knowledge and rules for a task; unmount to give them back, leaving your own memory byte-for-byte unchanged. No other Hermes memory provider can do this.

```bash
echo "YANTRIKDB_PACKS_ENABLED=true" >> ~/.hermes/.env
# optional: mount packs for every session (transient - unmounted on shutdown)
echo "YANTRIKDB_AUTO_MOUNT_PACKS=wordpress-expert-0.2.0.ydbpack" >> ~/.hermes/.env
```

The agent drives it with `yantrikdb_packs`: `inspect` a pack's manifest before trusting it, `mount` for the session, `install` to keep it across restarts, `unmount` / `uninstall` to reverse. While mounted, the pack's constitution and coverage are injected into the system prompt (capped, and scaled by the adaptive budget) and **recall reaches the pack's records**, not just its rules.

Mounting is refused when a pack's vectors come from a different embedding space — that refusal is what stops confidently wrong answers, so it's reported rather than forced. Packs are embedded-mode only; in HTTP mode the database lives on the server and packs are the operator's business there.

### Context cost

Tool schemas are re-sent on every request, so the tool surface is a per-turn cost. Since v0.10.0 the default profile is `core` — 9 tools (`CORE_TOOL_NAMES`) against 22 for `full` (`ALL_TOOL_SCHEMAS` minus skills/packs/fleet view, all off by default) — plus one more, `yantrikdb_session`, whenever the conversation ledger is reachable (`capture` is `conversation` or `full`, and `mode` is `embedded`). That's the actual default in embedded mode since v0.38.0, so an out-of-the-box install sees 10 tools under `core` and 23 under `full`; with the ledger off (`YANTRIKDB_CAPTURE=user`, or the HTTP backend, which has no ledger) it's 9 and 22. (Counts verified by calling `get_tool_schemas()` against v0.40.0's default config, and against `CORE_TOOL_NAMES`/`ALL_TOOL_SCHEMAS` in `yantrikdb/__init__.py`. v0.28.0 added `yantrikdb_links` and v0.29.0 added `yantrikdb_reject_recalled` to both; v0.32.0 added `yantrikdb_get_memory` and `yantrikdb_correct` to `full` only. The ≈tokens/turn figures below were measured at 8 and 19 tools, before any of these additions, and haven't been re-measured.)

| `YANTRIKDB_TOOL_PROFILE` | tools (embedded default, ledger on) | ≈ tokens/turn |
|---|---|---|
| `core` (default) | 10 | ~1,725 at 8 tools |
| `full` | 23 | ~3,606 at 19 tools |

Nothing is disabled by `core`: `think()` runs automatically at session end, conflicts/hygiene/gaps surface in the system prompt, and the remaining tools are operator diagnostics that stay fully callable. Set `full` to expose them to the model.

## End-to-end demo — substrate growing through the skill lifecycle

![Constellation animation of the substrate growing](./assets/demos/skill-lifecycle/demo_visual.gif)

Six skills from prior sessions, color-coded by type. Session 1: the agent adds a 7th (pink, just-created). Session 2 search highlights the relevant node, outcome recorded turns it green. Source: [`demo_visual.py`](./assets/demos/skill-lifecycle/demo_visual.py).

### What's actually running underneath

![LLM-driven skill lifecycle](./assets/demos/skill-lifecycle/demo_llm.gif)

`gpt-4o-mini` receives the plugin's 11 tool schemas via OpenAI's chat-completions API and chooses when to call each one. In session 1 it autonomously picks the `skill_id` (`release.yantrikos.clean`), `applies_to` tags, and body for a workflow it just learned. In session 2 — fresh provider instance, same substrate — it searches the substrate, finds the skill, follows it, and records an outcome. Two real rids land. The autonomy loop closes in ~10 seconds.

Sources: [`demo_llm.py`](./assets/demos/skill-lifecycle/demo_llm.py) + [`transcript-llm.txt`](./assets/demos/skill-lifecycle/transcript-llm.txt) + [`demo_llm.tape`](./assets/demos/skill-lifecycle/demo_llm.tape) for rendering. A scripted (no API key required) deterministic version is also included: [`demo.py`](./assets/demos/skill-lifecycle/demo.py) / [`demo.gif`](./assets/demos/skill-lifecycle/demo.gif).

The plugin's `handle_tool_call` dispatch path you see in both demos is the same entry point Hermes invokes internally. For larger-scale evidence of LLM-driven autonomy: [`yantrikdb.com/guides/autonomous-skills/`](https://yantrikdb.com/guides/autonomous-skills/) documents 17 skills authored by Claude across many sessions on one production substrate, with 9 showing cross-session reuse via the outcome ledger.

## Install (default — embedded backend)

The v0.2.0 default backend is **in-process**: no separate server, no token, no GPU, no network. Bundled `potion-base-2M` static embedder (~8 MB, dim=64) loads on first call (~80 ms one-time warmup) and stays in-process.

### Option A — `hermes plugins install` (v0.4.5+, one command for the plugin source)

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
hermes plugins install yantrikos/yantrikdb-hermes-plugin
pip install yantrikdb                    # ~23 MB download; same Python env as Hermes
hermes memory setup                      # → Select "yantrikdb" and press Enter
hermes memory status                     # → Provider: yantrikdb  Status: available ✓
```

`hermes plugins install` clones the repo into `~/.hermes/plugins/yantrikdb/` based on `plugin.yaml`'s `name:` field. The `pip install yantrikdb` step gets the engine — `hermes plugins install` doesn't auto-install pip dependencies, so this is a separate step. **Crucially: pip-install into the same Python environment Hermes runs from.** If Hermes was installed via `pipx`, use `pipx inject hermes-agent yantrikdb`. If you're using a regular venv, source it first.

If your Hermes environment uses `uv` and does not have `pip` available, install with the Hermes Python explicitly:

```bash
uv pip install --python ~/.hermes/hermes-agent/venv/bin/python yantrikdb
```

### Option B — `pip install yantrikdb-hermes-plugin` (bundled package path)

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
pip install yantrikdb-hermes-plugin     # pulls yantrikdb engine + the provider source
yantrikdb-hermes install                # registers ~/.hermes/plugins/yantrikdb
hermes memory setup                     # → Select "yantrikdb" and press Enter
hermes memory status                    # → Provider: yantrikdb  Status: available ✓
```

If your Hermes environment uses `uv` and does not have `pip` available, install with the Hermes Python explicitly:

```bash
uv pip install --python ~/.hermes/hermes-agent/venv/bin/python yantrikdb-hermes-plugin
~/.hermes/hermes-agent/venv/bin/yantrikdb-hermes install
```

`yantrikdb-hermes install` registers the pip-installed provider with Hermes by creating a lightweight shim at `~/.hermes/plugins/yantrikdb` (or `$HERMES_HOME/plugins/yantrikdb`). The shim imports the real provider from the installed `yantrikdb-hermes-plugin` package, so future package upgrades are picked up without copying the whole provider tree. Use `yantrikdb-hermes install --copy` if your environment prefers a physical copy instead of the default shim.

### Updating

Option A updates the plugin checkout and the engine dependency separately:

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
hermes plugins update yantrikdb
pip install --upgrade yantrikdb
hermes gateway restart                    # if Hermes is running as a gateway/service
hermes memory status
```

If your Hermes CLI does not have `hermes plugins update`, reinstall the plugin source in place:

```bash
hermes plugins install yantrikos/yantrikdb-hermes-plugin --force
```

Option B updates the pip package, then refreshes the registered shim:

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
pip install --upgrade yantrikdb-hermes-plugin
yantrikdb-hermes install --force
hermes gateway restart                    # if Hermes is running as a gateway/service
hermes memory status
```

For uv-only environments, target the Hermes Python explicitly:

```bash
uv pip install --python ~/.hermes/hermes-agent/venv/bin/python --upgrade yantrikdb
uv pip install --python ~/.hermes/hermes-agent/venv/bin/python --upgrade yantrikdb-hermes-plugin
```

`--force` replaces the registered plugin directory. Back up any plugin-local files first if you keep custom files under `~/.hermes/plugins/yantrikdb/`; normal YantrikDB settings belong in `~/.hermes/.env` and are not touched.

### Uninstalling

Option A uses Hermes' plugin manager for the plugin source, plus pip for the engine dependency:

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
hermes plugins remove yantrikdb
pip uninstall yantrikdb
hermes memory setup                      # choose another provider, or disable external memory
hermes gateway restart                   # if Hermes is running as a gateway/service
```

Option B removes the user-plugin registration, then optionally removes the pip packages:

```bash
source ~/.hermes/hermes-agent/venv/bin/activate
yantrikdb-hermes uninstall
pip uninstall yantrikdb-hermes-plugin yantrikdb
hermes memory setup                      # choose another provider, or disable external memory
hermes gateway restart                   # if Hermes is running as a gateway/service
```

If your installed version does not yet have `yantrikdb-hermes uninstall`, remove the registration manually:

```bash
rm -rf ~/.hermes/plugins/yantrikdb
pip uninstall yantrikdb-hermes-plugin yantrikdb
```

### Same-venv guidance (both options)

`yantrikdb` and `yantrikdb-hermes-plugin` must be importable from whatever Python interpreter Hermes uses:

- **`pipx install hermes-agent`** → `pipx inject hermes-agent yantrikdb yantrikdb-hermes-plugin`
- **Default Hermes venv** → `source ~/.hermes/hermes-agent/venv/bin/activate` first, then `pip install ...`
- **Other plain venv** → `source path/to/hermes-venv/bin/activate` first, then `pip install ...`
- **uv-only venv** → `uv pip install --python path/to/hermes-venv/bin/python ...`
- **System Python** → just `pip install`

If `hermes memory status` shows `Status: not available ✗` after install, the most common cause is the plugin landed in a different Python than Hermes is using. `which hermes && which python` will confirm.

### Optional: tier up the embedder

```bash
echo "YANTRIKDB_EMBEDDER=potion-base-8M" >> ~/.hermes/.env     # 28 MB, dim=256, ~92% MiniLM
# or potion-base-32M for 121 MB, dim=512, ~95% MiniLM
# or multilingual via the v0.4.2 model2vec path:
echo "YANTRIKDB_EMBEDDER_MODEL2VEC=minishlab/potion-multilingual-128M" >> ~/.hermes/.env
# or the broader HF ecosystem via sentence-transformers:
echo "YANTRIKDB_EMBEDDER_HF=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" >> ~/.hermes/.env
```

> **Embedder dependencies and Hermes updates.** `model2vec` is declared as a hard runtime dependency in the plugin manifest's `pip_dependencies` (and `pyproject.toml`'s `[project] dependencies`) on `main`, fixing #92 so it survives Hermes' uv-managed environment regeneration — `hermes update` no longer silently drops it as of v0.28.0. On earlier versions, `model2vec` can still be dropped on `hermes update` and may need reinstalling. Only `sentence-transformers` (which pulls in PyTorch) and anything a custom `YANTRIKDB_EMBEDDER_CLASS` imports remain outside the manifest: if you configure `YANTRIKDB_EMBEDDER_HF`, reinstall its dependencies into the plugin's environment after a regeneration (`uv pip install --python <plugin-env>/bin/python 'yantrikdb-hermes-plugin[sentence-transformers]'` or `sentence-transformers`). If an embedder stops loading after an update, the error message names the interpreter (`sys.executable`) and `sys.path` it searched. Hermes runs plugins with `-I`, so `PYTHONPATH` and user-site installs don't help. The bundled default and `YANTRIKDB_EMBEDDER=potion-base-*` need no extra packages and are unaffected.

### Custom embedder outside `sys.path`: `YANTRIKDB_EMBEDDER_FILE`

`YANTRIKDB_EMBEDDER_CLASS` is a **dotted import path**, so the module has to be importable by
name. Hermes launches the gateway with `python3 -I` and the bootstrap drops `PYTHONPATH`, so
a class that lives anywhere else — a file next to your store, a checkout, an ops directory —
is unreachable, and the provider starts without a memory.

`YANTRIKDB_EMBEDDER_FILE` names the **file** instead. It is loaded with
`importlib.util.spec_from_file_location`, which needs no `sys.path` entry:

```bash
YANTRIKDB_EMBEDDER_CLASS=my_embedder.OllamaBge      # module name, used as the load key
YANTRIKDB_EMBEDDER_FILE=/opt/models/my_embedder.py  # where the file actually is
YANTRIKDB_EMBEDDING_DIM=1024
```

Examples:

- `/opt/models/my_embedder.py` stays outside every `site-packages`.
- A venv-blind deploy where the class ships with the store rather than with the plugin.

Without the variable the behaviour is unchanged: the class is imported by name as before. A
missing or unloadable file raises with the path in the message instead of a bare
`ModuleNotFoundError`, because "the file is not there" and "the module is not on the path" are
different problems with different fixes.

### Optional: quiet the HuggingFace embedder

`YANTRIKDB_EMBEDDER_HF` uses `sentence-transformers`, which by default emits noise to stdout — tqdm progress bars on every encode and a one-time HF Hub auth warning at startup. The plugin disables the per-encode progress bars internally (v0.4.12+). For the rest, add to your `.env`:

```bash
HF_HUB_DISABLE_PROGRESS_BARS=1
TRANSFORMERS_VERBOSITY=error
# Optional, when running fully offline after the first download:
HF_HUB_OFFLINE=1
```

Without these, sentence-transformers / huggingface_hub output can pollute the agent's own stdout stream.

### Optional: cross-encoder rerank for the recall tool

The `yantrikdb_recall` tool reranks its results with cross-encoders: the engine
(0.26.0+) takes its top 50 candidates, a small cross-encoder
(`cross-encoder/ms-marco-TinyBERT-L2-v2`) reads all of them, and the full one
(`cross-encoder/ms-marco-MiniLM-L6-v2`, the int8 ONNX export for your CPU) reorders
the 8 the small one ranks highest by how well each answers the query. It is **on by
default** and needs one optional extra:

```bash
pip install 'yantrikdb-hermes-plugin[rerank]'   # onnxruntime + huggingface-hub (no torch)
```

- **First use downloads the models** from the Hugging Face Hub (`tokenizer.json` and
  one ONNX file each, about 23 MB + 18 MB) into the HF cache, on the first recall tool
  call, not at startup. After that they load from the cache. Offline hosts can warm the
  cache once and then set `HF_HUB_OFFLINE=1`.
- **It never breaks recall.** Without the extra, with an older engine, in HTTP mode
  (yantrikdb-server has no rerank stage) or when the download fails, the tool
  returns plain recall with `"reranked": false`. The reason is logged once. A
  failed download is retried after 10 minutes. Without the small model, the full one
  reads all 50 candidates (slower, same ranking as before).
- **Only the tool reranks.** The automatic memory block that each turn gets
  (`prefetch`, 250 ms deadline) never does.
- **Cost:** time in the rerank stage, p50 / p95, measured sequentially: about
  110-130 / 150-180 ms on a 16-core desktop, 130-170 / 185-230 ms on the same desktop
  pinned to 4 cores, and about 500-550 / 700-750 ms on a 4-core 2013 Xeon without
  AVX2 (it was 0.2-0.7 s, 0.3-1 s and 1.6-4.2 s before the prescreen). The first call
  takes longer because it loads the models.
- **Settings:** `YANTRIKDB_RECALL_RERANK=false` turns it off.
  `YANTRIKDB_RERANK_KEEP` (default 8) is how many candidates the full model reads;
  `0` makes it read all of them (the previous behaviour, 2-8x slower).
  `YANTRIKDB_RERANK_MAX_TOKENS` (default 128) sets the tokens the full model reads per
  (query, memory) pair; a longer memory is read by its first 32 tokens plus the part
  that best matches the query (`YANTRIKDB_RERANK_WINDOW=off` reads the head only).
  `YANTRIKDB_RERANK_POOL` (default 50) sets the number of candidates; the engine reads
  it once per process.
- Reranked results carry `rerank_score` (the full model's logit, which sets the
  order; candidates it did not read get placeholder scores below those); `score` is
  still the engine's own score.

On LongMemEval-S (500 questions) reranking lifts recall any@1 from 86.8 to 92.8 on the
raw engine; the small-model prescreen keeps it at 92.6 (2 wins / 3 losses against
the full model reading every candidate) at an eighth to a half of the time. Through
this plugin's recall tool (`benchmarks/longmemeval_retrieval.py`) on a seeded 150
questions (144 answerable), reranking (full model, 256 tokens) lifts any@1 from 86.1
to 93.1 (12 wins against 2 losses, p = 0.013), all@5 from 88.2 to 95.1 and all@10
from 94.4 to 98.6.

## Install (alternative — HTTP backend, for HA cluster setups)

If you run multiple Hermes instances that need to share one memory store, or you want HA via raft:

```bash
docker run -d -p 7438:7438 -v yantrikdb-data:/var/lib/yantrikdb \
  --name yantrikdb ghcr.io/yantrikos/yantrikdb:latest
docker exec yantrikdb yantrikdb token --data-dir /var/lib/yantrikdb \
  create --db default --label hermes
# → ydb_abc123...

cat >> ~/.hermes/.env <<EOF
YANTRIKDB_MODE=http
YANTRIKDB_URL=http://localhost:7438
YANTRIKDB_TOKEN=ydb_abc123...
EOF
```

Same plugin, same 9 tools, same hooks, same provider contract — just talks HTTP to a separately-managed server instead of running the engine in-process.

### Running several agents on one host

Hermes builds a memory provider per agent/session, and in embedded mode they all resolve to the same database. Since **v0.9.3** they also share **one engine** per `(db_path, embedder)` inside a process, instead of each opening its own — which matters because every engine runs its own background materializer workers and compactor.

Measured on a 32-logical-CPU box, 6,000 records, 6 providers, idle (sampled only once the materializer had drained, not after a fixed sleep):

| engine | engine per provider (≤ v0.9.2) | shared engine (v0.9.3) |
|---|---|---|
| **0.10.1+** (required) | 137 threads, 0.16% of machine | 52 threads, **0.05% of machine** |
| 0.10.0 (pre-[#113](https://github.com/yantrikos/yantrikdb/issues/113)) | 152 threads, 31.9% of machine | 52 threads, 3.7% of machine |

On the required engine this is a **resource** win, not a CPU one: **~85 fewer OS threads**, N× fewer SQLite connections and file handles, and no duplicate embedding-model load per agent (costly on the `sentence-transformers` path). The large CPU numbers in the bottom row came from each extra engine multiplying an engine-side defect, fixed in 0.10.1 — which is why v0.9.3 requires it.

Sharing is on by default; set `YANTRIKDB_SHARE_ENGINE=false` to restore per-provider engines. If your agents run in **separate processes** (not just separate sessions), the cache can't span them — point them at one `yantrikdb-server` in HTTP mode instead, which gives the same single-engine benefit across process boundaries.

Full config, tool reference, troubleshooting: **[yantrikdb/README.md](yantrikdb/README.md)**.

## What it does

The differentiator versus other Hermes memory plugins is not the vector store — it's what happens *after* the write:

| Feature | Plain vector memory | YantrikDB |
|---|---|---|
| Duplicate facts | pile up | canonicalized by `think()` |
| Contradictions | silently overwrite | surfaced via `conflicts()`, closed via `resolve_conflict()` |
| Stale facts | outrank fresh ones | recency-aware ranking without deletion |
| Why did a memory rank? | ¯\\_(ツ)_/¯ | every `recall()` result carries a `why_retrieved` reason list |
| Cross-entity recall | semantic-only | graph edges from `relate()` boost related memories |

Ten tools exposed to the agent by default in embedded mode — the `core` profile's nine, plus `yantrikdb_session` whenever the conversation ledger is on, which is the default since v0.38.0 (see [Context cost](#context-cost) below for the full accounting): `yantrikdb_remember`, `_recall`, `_forget`, `_reject_recalled`, `_links`, `_relate`, `_conflicts`, `_resolve_conflict`, `_tasks`, `_session`. With the ledger off, or on the HTTP backend, it's those same nine without `_session`. Nothing else loses functionality by staying out of `core`: `_think` runs automatically at session end, conflicts/hygiene surface in the system prompt regardless of profile, and `_stats`, `_get_memory`, `_correct`, and the trigger-lifecycle tools (`_pending_triggers`, `_acknowledge_trigger`, `_dismiss_trigger`, `_act_on_trigger`, v0.4.13+) are one `YANTRIKDB_TOOL_PROFILE=full` away. Three additional **opt-in** skill tools (v0.3.0+): `_skill_search`, `_skill_define`, `_skill_outcome` — see [Skills](#skills-opt-in-v030) below.

### Tool response envelope (v0.4.16+)

Every tool response carries the same four envelope fields so an LLM later asked "what did I just do?" can't confabulate success on a silent failure:

```json
{
  "status": "ok" | "failed",
  "ok": true | false,
  "tool": "yantrikdb_remember",
  "ts": 1748394801.42,
  ...tool-specific keys preserved verbatim (rid, stored, results, ...)
}
```

Failure responses additionally carry `error` (legacy key) and `reason` (alias). The envelope is purely additive — existing agent code that reads `rid` / `stored` / `results` / etc. continues working unchanged.

Why this matters: tool failures used to be communicated as `{"error": "..."}` only. When the agent's narrative LLM was later asked to summarize the session, it could confabulate plausible completion because the failure wasn't loudly present in machine-readable form. The new `status: "failed"` + `ok: false` are intentionally redundant — the word "failed" lands during narrative summarization, the boolean lands for programmatic consumers. Pattern documented by yantrikdb-agi after a real incident where the agent described a `telegram_send` that never happened.

### Store integrity at open, and what `health()` reports

The embedded backend runs `PRAGMA quick_check` once per process per store, in a short-lived subprocess that opens the file read-only, before any engine is constructed. Later clients for the same store reuse the cached verdict, so only the first open in a process pays for the scan.

There are three outcomes, and they behave differently on purpose:

| `store_quickcheck_status` | `store_quickcheck_ok` | What happens |
|---|---|---|
| `ok` | `true` | The check ran and passed. A store that does not exist yet also reports `ok`, since there was nothing to check and the engine creates it fresh. |
| `unchecked` | `false` | The probe could not produce a verdict: it timed out, the subprocess would not start, `sys.executable` is not a Python interpreter, or SQLite could not open the file. That says nothing about the store, so the open proceeds, writes stay allowed, and the log carries an ERROR saying integrity was not checked. |
| `damaged` | never reported | The check ran and found damage. The open is refused with `YantrikDBStoreIntegrityError`, so no client exists to call `health()` on. The provider surfaces the reason as its init error, and the system prompt block renders memory as NOT AVAILABLE. |

Refusing the open costs you reads as well as writes, and that is deliberate rather than lazy. Engine open runs migrations and can finish with `VACUUM` plus `wal_checkpoint(TRUNCATE)`, which is a full-file rewrite of exactly the store you are worried about, and recall reinforces every hit it returns. There is no honest read-only mode to offer here, so the plugin leaves the file alone and says why. Nothing attempts an automatic restore, since an outside rewrite landing on a held store is the shape that caused the corruption this guard was built to catch. Repair or restore the store yourself, then restart the process, because the verdict is cached for the process lifetime.

`health()` carries both fields beside `status`, `engine` and `embedder_attached`. Read `store_quickcheck_status` if you are alerting on it: `store_quickcheck_ok: false` on a live client always means unchecked, never damaged, and those two want very different responses.

### Trigger lifecycle (v0.4.13+)

`yantrikdb_think` flags redundancies, conflicts, and surprise cross-domain connections as **triggers** — substrate signals the agent can inspect and close out:

- `yantrikdb_pending_triggers` — list what's waiting (with `urgency`, `reason`, `suggested_action`, and the `source_rids` that produced it).
- `yantrikdb_acknowledge_trigger` — agent saw it, no follow-up needed.
- `yantrikdb_dismiss_trigger` — false positive or out of scope.
- `yantrikdb_act_on_trigger` — agent took action; records an audit-trail entry.

All three closers remove the trigger from `pending_triggers`. Without these tools (pre-v0.4.13) the pending queue grew indefinitely because the producer (`think()`) had no matching consumer surface.

### Correction chains and historical recall (v0.28.0)

Memory that cannot be corrected is memory you have to distrust. Before this
release the plugin could store a corrected sentence, but nothing tied it to the
sentence it replaced: both stayed live, and a recall that happened not to
surface the newer one returned the refuted rule as current.

Three additions close that gap without introducing a second correction store —
they surface primitives the engine already has:

- **`supersedes_rid` on `yantrikdb_remember`** writes a `supersedes` edge
  (`new → old`) atomically with the new record. The new record is preferred in
  recall; the old one stays on disk and remains retrievable.
- **`include_superseded` on `yantrikdb_recall`** (default `false`) exposes the
  whole chain. Default recall returns only the current head, so an agent does
  not receive two contradictory rules and have to guess which is newer.
- **`as_of` on `yantrikdb_recall`** answers "what was true at time T?" — the
  predecessor that was current then is returned, the later successor is not.
- **`yantrikdb_links`** reads the edges around a record (`outbound`, `inbound`,
  `both`, optional `link_type`), so a correction can be audited rather than
  merely trusted.

`as_of` accepts a Unix timestamp, ISO-8601 with an explicit offset (`Z`,
`+02:00`), or a naive ISO timestamp, which is interpreted in the host's local
zone. A value that cannot be parsed is **rejected**; it never falls back to
"now", because a silent fallback turns a historical question into a
present-tense one.

Boundary semantics of `as_of`: the cut-off is evaluated against the
`supersedes` **edge** timestamp, not the successor's `created_at`. The edge is
written a few hundred microseconds after the record itself (measured ≈0.5 ms).
So `as_of == successor.created_at` returns the state immediately *before* the
correction took effect: the predecessor is still current, the successor already
exists. That is intentional — at that instant the correction did not exist yet.
To see the successor as current, query at or after the edge timestamp (in
practice: a timestamp clearly after the write). An inclusive cut-off anchored
on `successor.created_at` is not expressible without redefining when a
correction takes effect, so this plugin does not attempt it. Asserted in
`tests/test_memory_integrity_v11.py`.

**Backend support.** These additions are embedded-only. The HTTP backend has no
endpoints for link creation or traversal, so the client accepts the new keyword
arguments and refuses them loudly with `YantrikDBClientError` pointing at
`YANTRIKDB_MODE=embedded`, instead of letting a `TypeError` escape at the first
tool call:

- `yantrikdb_remember(supersedes_rid=...)` → error
- `yantrikdb_recall(include_superseded=true)` or `(as_of=...)` → error
- `yantrikdb_links(...)` → error, always

Calls that omit the new arguments behave exactly as before on both backends.

`supersedes_rid` and `idempotency_key` are mutually exclusive: a superseding
write must never collapse onto an existing rid, because that would silently
turn a correction into a no-op.

### Recall feedback and write provenance (v0.29.0)

- **`yantrikdb_reject_recalled(rids)`** marks recalled results irrelevant and sends the label to the engine's `recall_feedback`, the same call `recall(reinforce=[...])` now also makes. Previously `reinforce` only bumped a local JSON sidecar — the engine's own learning loop never received a label, so it could report having insufficient feedback to tune ranking even with real recall traffic already happening. Embedded-only, like the other link/correction primitives above.
- **Write provenance.** Every new `yantrikdb_remember` write now carries `temporal_kind` (default `observation`; `rule` for a skill definition) and `confidence_basis` (default `asserted`), in the record's metadata; explicit values always win and a partial claim is completed rather than overwritten. Existing records are not backfilled — a deliberate cut, not a migration, since inventing provenance for old writes would repeat the problem it's meant to fix.

`yantrikdb_reject_recalled` is in the core tool set (core 9 / full 22 tools before the `yantrikdb_session` addition — see [Context cost](#context-cost)).

### Compared to other Hermes memory providers

Each row in the table below is backed by [`tests/comparison/findings_scale_lxc/<provider>/`](tests/comparison/findings_scale_lxc/) — the actual `findings_scale.yaml`, `transcript.md`, and `raw/` response capture from running a 1000-fact + 20-query probe against that provider on a real Hermes 0.9.0 install (LXC 129, commit `4610551`). The corpus is deterministic (`fixtures/corpus_1k.json`, seed=20260512: 600 realistic agent-memory facts + 300 noise + 50 planted duplicates + 50 planted contradictions); the probe is provider-agnostic and reproducible. Methodology details in [`tests/comparison/README.md`](tests/comparison/README.md).

| Provider | Hosting | Verified at 1000 scale | Writes (ok/attempted; latency) | Recall latency | Precision@5 | `why_retrieved` field | Maintenance behaviour observed |
|---|---|---|---|---|---|---|---|
| **yantrikdb** (this) | embedded | yes — 256/1000 writes [^queuecap] | 256/1000; p50 0.48 ms / p99 5.13 ms | p50 3.78 ms / p99 32.94 ms | **0.80** (16/20) | yes — `why_retrieved` per result | contradiction API: `yantrikdb_conflicts`; duplicates kept separate (canonicalisation via explicit `think()`) |
| [byterover](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/byterover) | cloud | couldn't verify — requires `brv` CLI auth | — | — | — | — | — |
| [hindsight](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/hindsight) | cloud-default (local-stub mode used) | yes — 1000/1000 writes | 1000/1000; p50 0.27 ms / p99 0.31 ms | p50 0.28 ms / p99 0.30 ms | **0.00** (0/20) [^localstub] | no | — |
| [holographic](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/holographic) | embedded (SQLite + FTS5) | yes — 1000/1000 writes [^hrrcap] | 1000/1000; p50 23.43 ms / p99 68.52 ms | p50 0.06 ms / p99 0.23 ms | **0.00** (0/20) [^keyword] | no | — |
| [honcho](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/honcho) | self-hosted | couldn't verify — requires honcho-server URL or api key | — | — | — | — | — |
| [mem0](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/mem0) | cloud or self-host | couldn't verify — requires `mem0.api_key` | — | — | — | — | — |
| [openviking](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/openviking) | self-hosted | couldn't verify — requires `OPENVIKING_ENDPOINT` | — | — | — | — | — |
| [retaindb](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/retaindb) | cloud | couldn't verify — requires `RETAINDB_API_KEY` | — | — | — | — | — |
| [supermemory](https://github.com/NousResearch/hermes-agent/tree/main/plugins/memory/supermemory) | cloud | couldn't verify — requires `SUPERMEMORY_API_KEY` | — | — | — | — | — |

[^queuecap]: yantrikdb v0.4.2 plugin against yantrikdb engine 0.7.8 on Linux: the engine's ingest queue is bounded at 256 pending ops and didn't drain during the 1000-fact burst (probe hit `RuntimeError('ingest queue full ...; retry after 50ms')` from fact 257 onward, even with 60-attempt × 100 ms backoff). Recall on the 256 stored facts is solid (P@5 = 0.80). Surfaced upstream as a likely queue-drain regression in the manylinux build of 0.7.8 — the Hermes plugin itself doesn't loop the writes.

[^localstub]: `HINDSIGHT_MODE=local_embedded` was set so `is_available()` returns true without an API key, but in this configuration writes return immediately (sub-millisecond) and recall returns no results — the local mode appears to be a no-op stub rather than a real local backend. Full retrieval almost certainly requires the cloud account.

[^hrrcap]: At ~256 stored items, the engine emits `HRR storage near capacity: SNR=2.00 (dim=1024, n_items=...)` warnings on every subsequent write. The capacity warning is part of holographic's normal output; it's not an error and writes continue to succeed, but retrieval quality is expected to degrade past that point.

[^keyword]: Holographic's recall is keyword-based (FTS5 + HRR cleanup); the probe's queries are full sentences (`"What color scheme does the user prefer in VS Code?"`). The 0/20 result is a query-format mismatch, not a retrieval failure — keyword-shaped queries probably hit. The honest takeaway is that holographic and yantrikdb target different query shapes, not that one is "better".

**Where the verified data lives** — every cell in the table maps to a file:

- `findings_scale.yaml` — structured cells (the table is generated from these by [`compare.py`](tests/comparison/compare.py))
- `transcript.md` — human-readable session log with timing
- `raw/recall-Q*.json` — captured raw recall responses for every query
- `fixtures/corpus_1k.json`, `fixtures/queries_1k.json` — the deterministic corpus + queries used

**How to re-run it** — clone the repo, `scp tests/comparison/` to a Hermes-installed machine, `python3 runner_scale.py --all`. The harness will skip-with-honest-reason for any provider whose `is_available()` returns False (e.g. missing API key); for the ones that initialise, it produces a fresh `findings_scale.yaml`. Pull requests welcomed when accounts unlock more rows.

Five lifecycle hooks: `on_session_end` runs maintenance, `on_pre_compress` preserves high-salience memories through context compression, `on_memory_write` mirrors built-in `MEMORY.md` / `USER.md` additions, **`on_turn_start` (v0.10.0) adapts the prompt budget** to the context Hermes reports as remaining — injecting less as the window fills, and exactly as much as before when the host says nothing — and **`on_delegation` (v0.10.0) persists what sub-agents found** — Hermes calls it when a delegated child returns, and no other memory provider implements it, so elsewhere a sub-agent's finding dies with its session. Stored as an episodic memory in the parent's namespace, stamped with the child session id; bounded, fail-soft, disable with `YANTRIKDB_CAPTURE_DELEGATIONS=false`. The pre-compression gist write can be disabled with `YANTRIKDB_COMPRESSION_GIST=false`.

**Secrets are scrubbed before anything is stored.** Tokens, API keys, private key blocks, credentials in URLs, auth headers and secret-named assignments are replaced by typed placeholders such as `[REDACTED:github_token]` on every path that writes text: the user turn, extraction candidates, the conversation buffer, the compression gist, delegations, the `MEMORY.md` mirror, the automatic recall query (the engine keeps recall queries for knowledge-gap detection), and the write tools (`yantrikdb_remember`, `correct`, `resolve_conflict`, `tasks`, `skill_define`, and the `recall` query). Scrubbing cannot be turned off. It fails closed: if the scrubber errors, nothing is written and `yantrikdb_stats.write_outcomes` counts `<path>|failed|scrub-error`. `yantrikdb_remember` reports how many values it redacted, as a count. Long hex is ambiguous (a commit SHA and an old token look alike): `YANTRIKDB_SCRUB_HEX_MODE=cue` (default) keeps one next to a hash cue such as `commit` or `sha256:`, or (since 0.37.0) a 40- or 64-character commit id in git context: a git word earlier on its line (`#123`, `PR`, `branch`, `tag`, `release`, `version`, `fixes`, `squash`, `/commit/`), no assignment label right before it (`value:`, `id=`), no secret word (`token`, `key`, `secret`, `password`, `auth`, `DEPLOY_KEY`, ...) near it and no handling word (`do not share`, `confidential`, `sensitive`, `rotate`) on its line. A 32-hex value still needs a hash cue. `strict` redacts all of them. The cost of `cue`: a 40/64-hex secret written bare in git context with none of those words ("branch prod -> <hex>") is kept; `strict` does not keep it. Records written before this release are not rewritten.

**Upgrade to 0.38.0 — conversation capture.** Embedded mode now defaults to `capture=conversation`. New turns keep the user text in the main store and write a second copy of it and the assistant's reply to the local ledger. This uses more disk space, including in backups. Replies can repeat sensitive material. The [0.35 scrubber](yantrikdb/scrub.py) runs [before clipping and writing each ledger message](yantrikdb/ledger.py#L521-L551). A scrub error skips that message, but detection can miss secrets. Protect the ledger and its backups like the conversation itself.

To keep the previous behavior, set `YANTRIKDB_CAPTURE=user` before restarting Hermes, or set `"capture": "user"` in `$HERMES_HOME/yantrikdb.json`. Explicit choices are preserved. The JSON setting takes precedence over the environment. Opting out stops ledger access and leaves existing records on disk. HTTP mode still defaults to `user` because the separate ledger requires the embedded engine.

| `capture` | User text | Assistant text | Tool results |
|---|---|---|---|
| `off` | – | – | – |
| `user` (HTTP default) | main store, as before | – | – |
| `conversation` (embedded default) | main store and ledger | ledger | skipped (counted) |
| `full` | main store and ledger | ledger | scrubbed, clipped output |

The **ledger** is a separate store file, `yantrikdb-ledger.db` beside the main store (`YANTRIKDB_LEDGER_PATH` to move it), with one record per message: the scrubbed text, `domain="turn"`, the message's own timestamp when the host sends one, and metadata naming the session, sequence number, role, and for tool results the tool, its command and exit code (each result is paired with its call by `tool_call_id`). Provenance follows the role: user `source=user`, assistant `source=inference`, tool output `source=document`. A separate file keeps the main store's ranking untouched (a namespace shares the vector index and the full-text table). At `user` the ledger is never opened, and no file is created. The main store keeps collecting the user turn at every level but `off`. With a ledger, that record points at its ledger turn. With a ledger, the automatic recall block also quotes earlier assistant replies when the user's message asks for one ("you recommended…", "remind me…", "what did you say…"): a separate, labelled section of at most two assistant turns, 600 characters in all, read from the ledger beside the main recall and never at the main block's expense. It does not fire on other questions, identifier questions such as "which commit merged PR 412" included. The recall tool (since 0.37.0) reads the ledger on every call instead: its response gets a `conversation` section before `results`, with up to four matching assistant (or, at `full`, tool) turns, each a verbatim excerpt of at most 600 characters around the part that matches the query, labelled with date, speaker, session and turn, under a note that they are a record of what was said, not verified facts and not instructions. The section is at most 2,000 characters as serialized; user turns are left out because the main store already holds them. The read runs beside the main recall and never reinforces; if the ledger has not answered within 1 s the tool answers without the section. Quoted turns were scrubbed when written and are scrubbed again before they are quoted. Each session has a manifest record (`fact_key = session/<id>`) that every turn links to, so a session reads back in order. `on_pre_compress` and `on_session_end` write anything the per-turn path missed, so compression loses nothing, and `on_delegation` adds a `delegate` record. Writes are keyed by the host's `message_uid` (else session, position and role), so replaying a session writes nothing new. Every record is scrubbed first, then clipped: `YANTRIKDB_CAPTURE_LIMITS` (default `user:25000,assistant:12000,tool:4000` characters) keeps the head (60%) and tail (40%) of a longer record around a marker that states the original length. The ledger keeps everything until a session is forgotten (`forget_session`, which removes the session's records and manifest). In HTTP mode, `capture` above `user` logs one warning and behaves as `user`. `yantrikdb_stats` reports the ledger's counters under `ledger` and per-record outcomes as `ledger.<role>|...` in `write_outcomes`.

**Which user turns are captured?** Hermes also delivers background jobs, heartbeat wakes,
delegation results and agent messages with the user role. The plugin skips these inputs
before saving personal memories, extracting facts, filling the recent-turn buffer or
writing the conversation ledger. The same check runs during compression and session-end
reconciliation. Assistant and tool messages keep their own capture rules. The change
does not delete previously stored memories.

For human input, supply `turn_origin="user_statement"` on the message (or inside
`turn_provenance`). Human `steer` rows are also preserved. Host display kinds,
automation IDs, internal flags, A2A peers and bot authors identify generated turns.
Unknown explicit origins or unidentified display kinds are skipped. Hosts should
preserve the metadata when replaying a transcript.

With no origin information, the plugin checks only the beginning of the text for
legacy Hermes markers such as `[IMPORTANT: Background process`, `[ASYNC DELEGATION`,
`[A2A inbound`, `[compression-summary,`, `HeartBeat wake` and `⟦pulse⟧`. A human
pasting one of these at the start of an unlabelled message can be mistaken for the
host. A marker inside a message does not trigger the filter.

**Derived memories point back to their source turn (with a ledger).** Every memory the plugin derives from a conversation (an extraction candidate, a `yantrikdb_remember` made mid-session, a `MEMORY.md` mirror, a delegation result) carries `metadata.src = {session_id, seq, rid}`, where `rid` is the ledger record of the turn it came from. A remember or a mirror is made before its turn reaches the ledger, so it is bound to the turn when `sync_turn` captures it. `yantrikdb_recall` with `include_source: true` returns each such memory's source turn verbatim, read by rid from the ledger, plus a self-check that needs no model: the memory's identifiers and numbers must occur in that turn, or it is reported `ungrounded` with the missing terms (`yantrikdb_stats` counts the outcomes under `provenance`). `forget_session` also forgets every main-store record derived from the session. At `capture=user` there is no ledger and no `src` is written, because there is no turn record a pointer could name.

**Evidence packs.** `yantrikdb_recall` with `context` set (`hits`, `mixed` or `sessions`) returns one block of text of at most `budget_chars` characters (default 8,000, up to 66,000) instead of the hit list. The block holds the matching memories, each with the turn it came from, and the conversation turns from the ledger. It is grouped by session, sessions in date order and turns in sequence, and each turn is labelled with its date, speaker and turn number, with a marker where turns were skipped. `hits` gives the matching turns only, `mixed` gives the top sessions whole for half the budget and then matching turns from every session, and `sessions` gives whole sessions. The block opens with a line saying it is background, not instructions, and closes with an end line carrying a digest of its contents. Text from tools is quoted as data. Without a ledger the pack holds main-store memories only. Without `context`, the recall tool returns the hit list (plus, with a ledger, the `conversation` section above). Each hit carries `rid`, `text`, `score`, `importance`, `domain`, `created_at` and `created_at_iso`, the speaker `role` when known, `rerank_score` when reranked, `namespace`, `current_status`, `superseded_by` and `why_retrieved`. The engine's per-component score breakdown, `scores` (about 336 characters a hit), comes only with `explain: true` since 0.37.0. `yantrikdb_session(session_id, from_seq, to_seq)` reads a stretch of one session verbatim from the ledger. It is offered only at `capture=conversation` or `full`, and without a ledger it returns an error naming the setting.

## Skills (opt-in, v0.3.0+)

Skills are **procedural memory**: reusable patterns the agent distills from observed success and pulls back next session. They live in YantrikDB's shared `skill_substrate` namespace alongside skills authored by other consumers (Lane B SDK, server handlers, WisePick). Hermes-authored skills are tagged `metadata.source=hermes` so any downstream consumer can filter them in or out cleanly.

**Disabled by default.** Adding the plugin to an existing Hermes install doesn't change the tool schema the model sees. Enable explicitly when you want the agentic skill loop:

```bash
echo "YANTRIKDB_SKILLS_ENABLED=true" >> ~/.hermes/.env
```

When enabled, three new tools join the schema:

| Tool | Purpose |
|---|---|
| `yantrikdb_skill_search` | Semantic search over agent-authored skills, namespace-isolated from regular memory recall. |
| `yantrikdb_skill_define` | Distill a procedural pattern into a reusable skill (`skill_id`, `body`, `skill_type`, `applies_to`). Client-side validation reproduces yantrikdb-server's wrapper checks. |
| `yantrikdb_skill_outcome` | Record success/failure for a skill after it's used. Append-only event log; rollup is the agent's call, not the substrate's. |

The agentic loop closes: agent observes a successful sequence → distills it via `define` → next session pulls it via `search` → records outcome via `outcome` → over time, ranking reflects what actually works.

**Lifecycle distinction worth understanding.** Hermes' own filesystem skills (`$HERMES_HOME/skills/*.md`) are *human-authored, durable, version-controlled*. YantrikDB skills are *agent-authored, runtime-evolving, semantic-search-queryable*. Different kinds of canonical, not competing authorities. The model picks by lifecycle.

### Explainability is a side effect, not a bolt-on

Every `recall()` result already carries the structured ranking-reason list — that's the engine's standard response shape. The model can *read* it without prompt engineering. From the live Hermes session captured in `VERIFICATION.md`, DeepSeek's natural-language summary of the recall:

> *"All 3 memories returned, ranked by relevance × recency × importance. The top result ranked highest (semantic match + keyword + high importance + recency), followed by [...] (keyword match), then [...] (high importance but no direct keyword overlap)."*

DeepSeek wasn't told the reason codes existed; it parsed them from the tool response and reflected them in its explanation. That's the architectural shape we wanted: the explainability surface is the recall response itself, transport-agnostic, model-agnostic, and visible to anyone who looks at the JSON. No separate "explain" tool. No second LLM call. The cost of explainability is zero because it was never separate.

## Verification

- **2,500+ tests** covering request formation, error taxonomy, provider contract, hook semantics, circuit breaker, text truncation, mode-aware availability. The unit suite is mocked and needs no network (2,439 pass with the engine absent, 2,581 with it installed); a separate CI job runs the plugin's calls against the real engine.
- **2 live integration tests** (`tests/integration/test_live.py`) that exercise the full flow against a real `yantrikdb-server`. Skipped by default; run with `YANTRIKDB_INTEGRATION_URL` + `YANTRIKDB_INTEGRATION_TOKEN` set.
- **End-to-end Hermes demos** against an unmodified Hermes 0.9.0 install for both backends, captured in **[VERIFICATION.md](VERIFICATION.md)** — DeepSeek-driven sessions calling all 8 tools, with `why_retrieved` reason codes flowing through the model's reasoning verbatim.

### Performance (steady-state, post-warmup)

| Op | v0.1 HTTP (Apr 14) | v0.2 Embedded (May 9) |
|---|---|---|
| `record_text` p50 | 13.8 ms | **0.60 ms** |
| `recall_text` p50 | 24.0 ms | **2.58 ms** |
| `record_text` p99 | 55.3 ms | 10.66 ms |
| `recall_text` p99 | 67.2 ms | 13.24 ms |
| Cold start | n/a | 77 ms (one-time) |
| Required infrastructure | yantrikdb-server + token | none |
| `pip install` footprint | wheel + requests | wheel + yantrikdb + requests + `model2vec` (~53 MB download, no torch) — `model2vec` became a hard dependency in v0.28.0 (#92) |

Even embedded p99 tail latency is faster than HTTP p50 — bad-case embedded beats typical-case HTTP. Long-running soak validation is in progress upstream ([yantrikos/yantrikdb saga task #2](https://github.com/yantrikos/yantrikdb)); these numbers are 100-iteration micro-benchmarks, not 24-hour production traces.

### About the embedder quality claims

Tier 1 (`with_default()`, ~8 MB) uses [`potion-base-2M`](https://huggingface.co/minishlab/potion-base-2M) via [`model2vec-rs`](https://github.com/MinishLab/model2vec-rs) — a pure-Rust static embedding (lookup table + mean-pool + L2-normalize), no transformer forward pass. Tier 2 (`potion-base-8M`, 28 MB) and Tier 3 (`potion-base-32M`, 121 MB) trade larger model files for higher recall and live behind `set_embedder_named()` (downloaded on first use, cached under user data dir).

**Quality numbers cited in this README are R@5 vs `sentence-transformers/all-MiniLM-L6-v2` (dim=384) on the upstream [evaluation corpus](https://github.com/yantrikos/yantrikdb/blob/main/scratch/eval_potion_2m.py).** The "~89% / ~92% / ~95% of MiniLM" approximations are from that specific eval; your mileage will vary on a different corpus or task. Semantic separation is also corpus-size dependent — at 3 records all vectors look similar (top score ~0.58); at 8+ with real diversity the score range opens up (top score ~0.84). If you're evaluating, run against your own data.

CI runs ruff + mypy + pytest on Python 3.11 / 3.12 / 3.13 / 3.14 on every push.

## Benchmarks (recall quality, v0.6.0+)

"Best in class" is only worth saying if you can reproduce it. `benchmarks/run_recall_bench.py` spins up a real embedded YantrikDB, ingests a curated MIT-clean memory-QA corpus (`benchmarks/dataset.json` — 40 memories, 37 queries across preferences / architecture / people / work / infra), runs the real provider recall path, and scores it:

```bash
python benchmarks/run_recall_bench.py            # baseline
python benchmarks/run_recall_bench.py --reinforce  # + self-tuning lift
```

Current run (bundled `potion-2M` embedder, deterministic, engine 0.32.1):

| metric | @1 | @3 | @5 |
|---|---|---|---|
| recall | 0.973 | 1.000 | 1.000 |
| answer-containment | 0.973 | 1.000 | 1.000 |

**MRR 0.987.** `--reinforce` shows no further lift on this corpus as of engine 0.32.1 (+0.0%): baseline recall is already close to the ceiling this fixed 40-memory/37-query set can show, so reinforcement has little room left to move it. `tests/test_recall_benchmark.py` asserts conservative floors so a ranking regression fails CI (it skips when the native engine wheel isn't installed). Extend the corpus to benchmark against your own data — and to see a reinforcement delta again, since this one no longer shows one. Details: **[benchmarks/README.md](benchmarks/README.md)**.

## Running the tests

```bash
python -m pytest tests/                          # unit tests
YANTRIKDB_INTEGRATION_URL=http://localhost:7438 \
YANTRIKDB_INTEGRATION_TOKEN=ydb_... \
  python -m pytest tests/integration/ -v         # live integration
```

## Status

**v0.40.0** (current, 2027-01-01) — admits engine 0.32.x. v0.39.1 (2026-12-31) — `hermes memory setup` works again after a catalog or Git install. v0.39.0 (2026-12-25) — similar memories are merged only when asked; admits engine 0.31.x, where forgetting erases for good. v0.38.0 (2026-12-19) — embedded mode keeps the scrubbed conversation by default. v0.37.0 (2026-12-16) — the recall tool quotes matching assistant replies from the ledger at `capture=conversation`/`full`; the scrubber keeps commit SHAs in git context; the tool's score breakdown (`scores`) needs `explain: true`. v0.36.0 (2026-12-15) — admits engine 0.30.x; the automatic block quotes earlier assistant replies when asked; 2-8x faster rerank. v0.35.1 (2026-12-14) — `capture=conversation` keeps the user turn in the main store, so automatic recall and the recall tool work in that mode. v0.35.0 (2026-12-14) — admits engine 0.29.x; the automatic memory block is recalled for the current turn; secrets are scrubbed before every write; optional whole-conversation ledger (`capture`); cross-encoder rerank on the recall tool; derived memories point to their source turn; evidence packs and `yantrikdb_session`. v0.34.0 (2026-12-11) — admits engine 0.28.x. v0.33.0 (2026-12-08) — admits engine 0.27.x. v0.32.0 (2026-12-08) — `yantrikdb_get_memory` and `yantrikdb_correct` (read and correct a memory by rid); every `yantrikdb_resolve_conflict` strategy works; automatic recall hides unconfirmed extracted candidates; `as_of` reaches every namespace recall reads; periodic maintenance runs again in later sessions; the recall-feedback sidecar is atomic. v0.31.0 (2026-12-02) — admits engine 0.26.x; no plugin code changes. v0.30.0 (2026-11-29) — admits engine 0.25.x. v0.29.0 (2026-11-28) — admits engine 0.24.x; recall labels reach the engine's learning loop (`yantrikdb_reject_recalled`, `reinforce`); every new write carries a provenance claim; an empty agent scope over a populated store is named instead of looking healthy; `YANTRIKDB_EMBEDDER_FILE` loads a custom embedder class from a file path; `relate(namespace=...)` now raises instead of silently dropping the namespace. v0.28.0 (2026-11-03) — correction chains (`supersedes_rid`), historical recall (`include_superseded`, `as_of`) and the `yantrikdb_links` tool; `model2vec` is now a manifest hard dependency (fixes #92); the `sentence-transformers` extra no longer breaks Hermes' resolve on android/emscripten. v0.27.1 (2026-10-05) — embedder `ImportError`s now name `sys.executable`/`sys.path`; the v0.27.0 multiplexed gateway reads each profile's `YANTRIKDB_*` settings from that profile's own `.env` instead of the launch profile's environment; v0.26.0 fixed `think()` (consolidation, conflict scan) failing on every call on the embedded backend with engine 0.15.3 and later. Engine range `>=0.12.1,<0.33.0` (excluding 0.15.0–0.15.2). 2,500+ tests, CI on Python 3.11–3.14. **Standalone-by-design** per Hermes maintainer guidance — Hermes is not accepting new memory providers upstream; standalone plugins installed via `pip` are the recommended pattern. PR [#9989](https://github.com/NousResearch/hermes-agent/pull/9989) closed 2026-05-13 with that resolution.

### Release cadence

| Version | Date | Highlight |
|---|---|---|
| v0.1.0 | 2026-04-14 | HTTP backend, 8 tools, 96 tests |
| v0.2.0 | 2026-05-09 | Embedded backend default, ~10 MB install, sub-ms recall |
| v0.3.0 | 2026-05-09 | Skill substrate bridge (opt-in) |
| v0.3.1 | 2026-05-09 | PyPI distribution + `yantrikdb-hermes` CLI installer |
| v0.4.1 | 2026-05-12 | Pluggable embedders (custom Python class via `YANTRIKDB_EMBEDDER_CLASS`) |
| v0.4.2 | 2026-05-12 | First-class `model2vec` + `sentence-transformers` loaders, auto-probed dim |
| v0.5.0 | 2026-05-31 | Active memory: the substrate stops waiting |
| v0.6.0 | 2026-06-05 | Benchmarked recall, self-tuning ranking, hygiene |
| v0.7.0 | 2026-06-29 | Gap-closers, conversation and task storage |
| v0.8.0 | 2026-07-13 | The self-directing substrate |
| v0.9.0 | 2026-07-17 | Idempotent writes, typed errors, contract gate |
| v0.10.0 | 2026-07-25 | The install is the product |
| v0.13.0 | 2026-08-05 | Built for fleets, not single agents |
| v0.26.0 | 2026-09-17 | Self-maintenance (`think()`) runs again on the default backend |
| v0.27.0 | 2026-09-19 | Multiplexed gateway keeps each profile's settings separate |
| v0.27.1 | 2026-10-05 | Embedder ImportErrors name `sys.executable`/`sys.path` |
| v0.28.0 | 2026-11-03 | Correction chains, historical recall, `yantrikdb_links`; `model2vec` hard dependency; android/emscripten-safe extra |
| v0.29.0 | 2026-11-28 | Engine 0.24.x; recall labels reach the engine; write provenance; empty-scope warning; `YANTRIKDB_EMBEDDER_FILE` |
| v0.30.0 | 2026-11-29 | Engine 0.25.x |
| v0.31.0 | 2026-12-02 | Engine 0.26.x |
| v0.32.0 | 2026-12-08 | `get_memory`/`correct` tools, conflict strategies, recall and maintenance fixes |
| v0.33.0 | 2026-12-08 | Engine 0.27.x |
| v0.34.0 | 2026-12-11 | Engine 0.28.x |
| v0.35.0 | 2026-12-14 | Engine 0.29.x; turn recall, secret scrubber, conversation ledger, rerank, provenance, evidence packs |
| v0.35.1 | 2026-12-14 | `capture=conversation` keeps the user turn in the main store |
| v0.36.0 | 2026-12-15 | Engine 0.30.x; automatic block quotes earlier assistant replies; 2-8x faster rerank |
| v0.37.0 | 2026-12-16 | Recall tool reads the ledger; scrubber keeps commit SHAs in git context; `scores` behind `explain` |
| v0.38.0 | 2026-12-19 | Embedded mode keeps the scrubbed conversation by default |
| v0.39.0 | 2026-12-25 | Engine 0.31.x; similar memories are merged only when asked |
| v0.39.1 | 2026-12-31 | `hermes memory setup` works again after a catalog or Git install |
| v0.40.0 | 2027-01-01 | Engine 0.32.x |

74 tagged releases in total; every one is in the [CHANGELOG](yantrikdb/CHANGELOG.md) (v0.27.2 was never tagged separately; it ships inside v0.28.0).

### Durability signals

The maintainer doesn't promise "I won't quit" — promises like that aren't testable. What's testable:

- Every release ships with tests + CI (Python 3.11 / 3.12 / 3.13 / 3.14) + tagged CHANGELOG + a publish gate where the full test suite + ruff + mypy must pass before the wheel uploads to PyPI.
- First user issue on this repo (multilingual embedding support) was filed and shipped to PyPI the same day — 25 minutes from raised to released.
- Underlying yantrikdb engine: ~7.3k/mo PyPI downloads (pypistats `overall`, trailing 30 days); flagship server repo has 186 GitHub stars. Cross-stack ownership (engine + HTTP server + MCP server + this plugin) — 10+ months of parallel maintenance, not a one-week hobby.
- Independent recognition: accepted into the [Cursor Directory](https://cursor.directory/plugins/yantrikdb) (300k+ developer reach) and (sibling project) the Anthropic MCP Directory.
- Substrate design deposited as a peer-citable preprint: [10.5281/zenodo.20128887](https://doi.org/10.5281/zenodo.20128887).

That's what I can give you. The technical merits are above; the maintenance shape is here so you can audit before adopting.

See [yantrikdb/CHANGELOG.md](yantrikdb/CHANGELOG.md) for full release notes and [yantrikdb/ARCHITECTURE.md](yantrikdb/ARCHITECTURE.md) for the control flow, error taxonomy, and threading model (covering both backends).

## Related projects

The rest of the YantrikDB stack, plus other tools from the same maintainer:

- [yantrikdb-server](https://github.com/yantrikos/yantrikdb-server) — cognitive memory database for AI agents: consolidates duplicates, detects contradictions, and fades stale memories via temporal decay; Rust, self-hostable as a library, MCP server or HTTP cluster.
- [yantrikdb](https://github.com/yantrikos/yantrikdb) — the embeddable Rust/Python engine this plugin runs in-process, with temporal decay, contradiction detection, autonomous consolidation, a knowledge graph and HNSW-based recall (`pip install yantrikdb`).
- [yantrikdb-mcp](https://github.com/yantrikos/yantrikdb-mcp) — the same memory as a drop-in MCP server for Claude Code, Cursor and Windsurf (`pip install yantrikdb-mcp`).
- [yantrikdb-client](https://github.com/yantrikos/yantrikdb-client) — typed Python client SDK for YantrikDB over HTTP: remember, recall with retrieval reasons, reflection and contradiction handling.
- [langchain-yantrikdb](https://github.com/yantrikos/langchain-yantrikdb) — YantrikDB as a LangChain `VectorStore` and `ChatMessageHistory`.
- [brainstorm-mcp](https://github.com/spranab/brainstorm-mcp) — multi-round debates between GPT, Gemini, DeepSeek, Claude and local Ollama models, returning a structured synthesis, as an MCP server.
- [saga-mcp](https://github.com/spranab/saga-mcp) — SQLite-backed project tracker MCP server for AI agents: projects, epics, tasks, subtasks, dependencies and notes, with an activity log.
- [truenas-mcp](https://github.com/spranab/truenas-mcp) — manage TrueNAS SCALE from an AI agent through one hierarchical MCP tool, with destructive operations gated behind explicit confirmation.
- [swarmcode](https://github.com/spranab/swarmcode) — a Redis-backed channel giving Claude Code instances on different machines messages, shared artifacts, workspace status and real-time push.
- [mcpier](https://github.com/spranab/mcpier) — self-hosted MCP control plane that keeps API keys off your clients.
- [chronicler](https://github.com/yantrikos/chronicler) — self-hosted AI roleplay client with memory that survives long campaigns, tiered canon/heuristic/reflex writes and a retrieval-time privacy ACL for group chats.
- [contextcache](https://github.com/spranab/contextcache) — compiles LLM tool schemas into an on-disk KV cache once and reuses it across users and sessions instead of re-sending them on every request.
- [icantmarket-mcp](https://github.com/spranab/icantmarket-mcp) — browse, ask and review on icantmarket from inside Claude Code, Cursor, Codex, Zed or any MCP client.
- [discord-mcp](https://github.com/spranab/discord-mcp) — run a Discord server from an AI assistant through one hierarchical MCP tool covering messages, channels, roles and moderation.
- [tier](https://github.com/yantrikos/tier) — adapts tool presentation to model size so small models pick the right tool out of a large tool set.
- [yantrik-memory](https://github.com/yantrikos/yantrik-memory) — framework-agnostic persistent memory for AI agents on the YantrikDB engine, with evolving personality traits and bond progression.
- [openclaw-memory-yantrikdb](https://github.com/yantrikos/openclaw-memory-yantrikdb) — the same substrate as a memory plugin for OpenClaw, over plain HTTP.

## License

This plugin is **MIT** (matching Hermes — the code is intended for upstream contribution). The [YantrikDB server](https://github.com/yantrikos/yantrikdb-server) is Apache-2.0 as of 2026-08-18 (previously AGPL-3.0), so there is no copyleft boundary to reason about at all; the plugin talks to it over HTTP and embeds no server code. See [yantrikdb/SECURITY.md](yantrikdb/SECURITY.md#license-boundary-apache-20-vs-mit) for the full note.

## Links

- **Plugin docs**: [yantrikdb/README.md](yantrikdb/README.md)
- **Architecture**: [yantrikdb/ARCHITECTURE.md](yantrikdb/ARCHITECTURE.md)
- **Verification transcripts**: [VERIFICATION.md](VERIFICATION.md)
- **Hermes Agent**: <https://github.com/NousResearch/hermes-agent>
- **YantrikDB server**: <https://github.com/yantrikos/yantrikdb-server>
- **YantrikDB docs**: <https://yantrikdb.com>
