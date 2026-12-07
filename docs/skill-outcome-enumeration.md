# Skill-outcome enumeration: what `list_records` can and cannot do

Status: **finding + options, not a decision.** Nothing here adds an engine API.
The measured limit is real and is reported to the caller; the exact per-skill
read needs either a write-format change or an upstream discussion.

Measured against **engine 0.26.0** (the version the CI contract job installs),
2,050 outcome records in one store, plugin defaults (`_OUTCOME_SCAN_PAGE=200`,
`_OUTCOME_SCAN_MAX_PAGES=10`).

## 0. The invariants this surface has to keep

An outcome aggregate decides which procedure an agent prefers next. That makes
it an epistemic object, not a convenience index:

1. **Identity** — an experience belongs to the right skill.
2. **Isolation** — experiences from different skill namespaces must not mix.
3. **Completeness** — missing data must never read as "no experience".
4. **Reliability** — a failed or partial query must not be used as a verdict.

All four are now held by code: 1 and 2 by the `skill_namespace` field in the
outcome metadata (§2a), 3 and 4 by `outcome_scan` and by refusing to rank on a
partial read (§3, §3a).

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

## 2a. Outcomes are scoped by skill namespace

`skill_outcome()` writes `skill_namespace` into the outcome metadata, and the
aggregate matches on it. Records written before the field existed carry none and
stay attributable **only** on the shared default namespace — a host on a
configured namespace ignores them, because they cannot be proven to be its own.
No migration, no rewrite.

Pinned by `TestOutcomeIdentity` (two hosts, same `skill_id`, different namespaces,
one shared store) and `TestOutcomeWriteCarriesTheNamespace` (round trip: a peer
on the same namespace sees the outcome, a host on another does not).

## 3. A runtime failure is not a missing API

The first version caught `AttributeError`/`TypeError` separately and called that
"missing support". Those also come out of a *present* `list_records` when the
call shape is wrong — so a bug in this plugin could hide behind "old engine" and
quietly serve a sampled answer. Whether the API exists is now answered by
`getattr` alone:

- `list_records` absent → `mode="unavailable"` with the reason. **The sampled
  per-skill recall fallback has been removed**: `list_records` exists with the
  same signature from engine v0.7.24, and the plugin's floor is v0.12.1, so it
  could never run on a supported version — it only made a missing method look
  survivable.
- anything raised → `mode="unavailable"`, `error` set, **no re-rank**, one
  WARNING. That includes `TypeError` and `AttributeError`, so a wrong kwarg is
  loud instead of lucky.

## 3a. `capped` disables the re-rank

Visibility alone is not enough. When the read is capped, one skill's history is
inside the window and another's is not, so a boost computed from it separates
two skills by where their records happen to sit — not by how they performed.
A capped read therefore reports `outcomes` but does not reorder; relevance order
is the conservative default. Pinned by `test_a_capped_read_does_not_reorder`.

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

## 4a. What it costs while it runs

Measured on 0.26.0: a capped scan of a 2,000-record domain takes about 121 ms,
against about 10 ms for a plain recall. Skill search with auto-attach runs every
turn through the prefetch, so the scan is paid per turn while the re-rank is on.

- `skill_outcome_weight: 0.0` skips the scan entirely (`mode="disabled"`) — no
  cost, no aggregate.
- While the re-rank is on, the cost grows with the **outcome domain**, not with
  the number of skills returned. That is the remaining scaling finding: the only
  way to make it independent of the domain is an exact per-skill read (§4).
- Past 2,000 records the scan costs the same and the order stops changing, which
  is why the cap is logged once per process.

## 5. Recommendation

1. Keep the visible `outcome_scan` — it is correct regardless of what follows.
2. **Long-term preference: option C**, a native metadata filter on
   `list_records` (e.g. `metadata_filter` / `kind` prefix). It is the only
   option that is exact *and* leaves `kind` and `domain` meaning what they say,
   and other cognitive mechanisms (conflict scans, provenance queries, fleet
   views) have the same need. Needs an upstream decision; **not implemented
   here.**
3. Before C lands, option A (`kind="skill_outcome:<id>"`) is the cheapest exact
   read, with a dual read for one release and the global scan as fallback.
4. Do not fake it with D (per-skill paging) or E (raise the cap) — D is slower
   than today's single scan and E only moves the boundary.
5. Fix invariant 2 (§2a) in the same pass as C or A: an exact read by
   `(namespace, skill_id)` is only meaningful once the outcome records carry
   their namespace.

