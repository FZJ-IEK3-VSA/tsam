# Migration Guide { #migration-guide }

Upgrading ETHOS.TSAM is split into one guide per major step. Pick the one
that matches the version you are coming from.

| You are on | Read | What it covers |
|---|---|---|
| **v4** | [Migrating from v4 to v5](migration/v4-to-v5.md) | Extreme periods are left out of the clustering: `append`/`new_cluster` results change, and no cluster is emptied anymore. |
| **v3** | [Migrating from v3 to v4](migration/v3-to-v4.md), then [v4 to v5](migration/v4-to-v5.md) | The pipeline rewrite: removed deprecation shims, and the behavioral changes (weight semantics, column order, resolution defaults) that can move your results. |
| **v2** | [Migrating from v2 to v3](migration/v2-to-v3.md), then [v3 to v4](migration/v3-to-v4.md) and [v4 to v5](migration/v4-to-v5.md) | The move off the class-based `TimeSeriesAggregation` API: a mapping for every old parameter, result access, tuning, and plotting. |

!!! note "Coming from v2? You need all three."

    The class-based `TimeSeriesAggregation` API was deprecated in v3 and
    **removed in v4**. The v2 to v3 guide carries the full parameter mapping you
    need to move off it; the v3 to v4 guide then covers what changed underneath,
    and the v4 to v5 guide how extreme periods enter the clustering.
