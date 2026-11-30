# Trace records store per-token arrays; every aggregate is derived offline

Trace records store **per-token arrays** — `draft_entropy[]`, `draft_confidence[]`, `accept_vector[]`,
one entry per proposed token — and **no aggregate is ever written to disk**. Means, maxima, minima and
step-level acceptance rates are computed at analysis time.

## Why

SpecKV logged only window aggregates (`mean_draft_entropy`, `max_draft_entropy`,
`min_draft_confidence`). That is precisely why the per-token analysis cannot be run on their released
data, and why this project needs a new corpus at all. Writing aggregates would reproduce their
limitation and destroy our own headline, since **aggregation is the primary surviving explanation** for
the published magnitude gap.

## Consequences

- The aggregation confound becomes genuinely free and post-hoc, as the experimental design assumes.
- An aggregation bug is fixed by re-running analysis, never by re-collecting the corpus — a direct
  mitigation of the project's top risk.
- k varies per step, so the arrays are variable-length; Parquet list columns handle this.
- Extremal signals (`min_draft_confidence`, `max_draft_entropy`) are first-class audited signals but are
  still derived, not stored.
