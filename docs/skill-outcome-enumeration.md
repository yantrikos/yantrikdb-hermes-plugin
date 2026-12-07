# Skill-outcome enumeration: what `list_records` can and cannot do

Status: **finding + options, not a decision.** Nothing here adds an engine API.
The measured limit is real and is reported to the caller; the exact per-skill
read needs either a write-format change or an upstream discussion.

Measured against **engine 0.26.0** (the version the CI contract job installs),
2,050 outcome records in one store, plugin defaults (`_OUTCOME_SCAN_PAGE=200`,
`_OUTCOME_SCAN_MAX_PAGES=10`).

## 1. The contract that holds

`list_records(namespace, kind, drive_id, memory_type, domain, since_rid, limit, order)`
returns `{"records": [...], "next_cursor": <last rid|None>, "limit": N}`.

Verified against the engine, not a mock:

- **Complete enumeration works.** 2,050 records in 11 pages, 0 duplicate rids.
- **`since_rid` is exclusive.** Page 1 and page 2 share no rid.
- **`order` is honoured.** `"asc"` starts at the oldest rid, `"desc"` at the newest.
- **No `skill_id` filter exists.** The parameters are namespace, kind (indexed
  `metadata.kind`), drive_id, memory_type, domain. `metadata.skill_id` is not
  queryable.

## 2. The limit that bites

Outcomes are written with `domain="skill_outcome"` and `metadata.skill_id`.
One ordered read of that domain is capped at 10 pages = 2,000 records, and the
`skill_id` filter happens **after** the read.

Measured, `order="desc"` (newest first), 1,900 newer records for one skill and
150 older ones for another:

```
FULL    2050 rows / 11 pages   both skills present
CAPPED  2000 rows / 10 pages   quiet: 100 of 150 visible  (50 dropped)
```

The displacement is gradual, not binary: a skill whose history sits at the old
end loses it first, and a skill that produces many events pushes the others out.
Before this change that was invisible — a skill outside the window arrived at
the ranking with no outcomes, indistinguishable from a skill nobody ever applied.

**Mitigation in place:** `skill_search` now returns `outcome_scan`
(`mode`, `complete`, `scanned`, `capped`, `error`) and each skill's `outcomes`
carries `complete`. A capped read is a degraded order, and the caller can see it.
It is still a partial aggregate — visibility is not a fix.

## 3. A runtime failure is not a missing API

The earlier fallback caught every exception and switched to the per-skill
sampled recall, which hid engine errors behind a plausible-looking answer.
Now:

- `list_records` missing (old engine) → `mode="per_skill_recall"`, the sampled
  fallback, `complete=False`, the reason in `error`.
- the read raises (`RuntimeError`, lock, corruption) → `mode="unavailable"`,
  `error` set, **no re-rank**, relevance order kept, one WARNING logged. An
  aggregate that could not be read is not an aggregate of zero.

## 4. Options for an exact per-skill read

**A. Put the skill id in the indexed `kind` field.**
Write `metadata.kind = f"skill_outcome:{skill_id}"` and read
`list_records(kind=f"skill_outcome:{id}")`. `kind` is already documented as an
indexed metadata field; this refines it rather than inventing an axis. One exact
paginated read per skill, no global scan, no new engine API.
Cost: write-format change, dual read during migration (exact `kind` first, global
`domain` scan as fallback), and `kind` stops being a pure record type.

**B. Same, via `domain`.**
`domain=f"skill_outcome:{id}"`. Identical mechanics; `domain` is a real column
and already filtered on. Slightly worse semantically — `domain` is a category,
not a category:instance key.

**C. Upstream: a metadata filter on `list_records`.**
e.g. `metadata_filter={"skill_id": ...}` or a `kind` prefix match. Cleanest
semantics, needs engine work and an upstream decision. **Not to be built here.**

**D. Per-skill paging with early stop.** Still O(whole domain) per skill, worse
than today's single scan. Rejected.

**E. Raise the cap.** Moves the boundary, does not remove it. Rejected as a
solution; the cap stays and is reported instead.

**F. Time window via `since_rid`.** Rids are UUIDv7, so a rid bounds time. Useful
for "outcomes since X", useless against displacement. Not a substitute.

## 5. Recommendation

1. Keep the visible `outcome_scan` — it is correct regardless of what follows.
2. Prefer **A** for the exact read, with a dual read for one release and the
   global scan as fallback.
3. If A is rejected as a format change, take **C** to upstream; do not fake it
   with D or E.
