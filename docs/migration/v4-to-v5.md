# Migrating from v4 to v5 { #migration-v4-to-v5 }

tsam v5 keeps the v4 API. What changes is how extreme periods enter the
clustering, which moves the results of every aggregation that uses
`ExtremeConfig(method="append")` or `"new_cluster"`. Nothing else changes:
without extremes, or with `method="replace"`, results are identical to v4.

| If you… | See |
|---|---|
| use `extremes="append"` or `"new_cluster"` | [Extreme periods are left out of the clustering](#extreme-periods-are-left-out-of-the-clustering) — results change |
| transfer an `append` clustering with a computed representation | [Transferring a clustering](#transferring-a-clustering-clusteringresultapply) — now exact |

## Extreme periods are left out of the clustering

With `extremes="append"` or `"new_cluster"`, v4 clustered all periods and then
moved each extreme period out of the cluster it had joined. That cluster's
representative still counted the extreme period, and a cluster whose members
were all taken by the extremes was dropped, so a run could return fewer typical
periods than requested without saying so.

v5 detects the extreme periods first and leaves them out of the clustering: the
other periods form `n_clusters` regular clusters (`n_clusters - D` with
`preserve_n_clusters=True`), and each extreme is added back as a cluster of its
own. `new_cluster` may still pull nearby periods into an extreme cluster, but
every regular cluster keeps the member closest to its center, so none is ever
emptied. The total is `n_clusters + D` for `D` distinct extreme periods.

**Results change** for every aggregation with `append` or `new_cluster`
extremes: the clusters are formed without the extremes, so the assignments,
representatives and accuracy metrics differ. An extreme period that v4's
clustering picked as a center anyway was skipped there; v5 always adds it as an
extreme cluster, so such a run returns one more typical period.

**Action required:** none in code. Re-run aggregations whose results you
stored, and expect `n_clusters` to be `n_clusters + D` where v4 sometimes
returned fewer.

## Transferring a clustering (`ClusteringResult.apply()`)

- **`append` transfers exactly with any representation.** No period moves once
  the representatives are computed, so `apply()` no longer warns for `append`
  with `mean`, `distribution`, `distribution_minmax` or `MinMaxMean`.
  `new_cluster` with one of those still warns, as in v4.
- **A clustering stored by v4 with `append` and a computed representation**
  replays the v5 way: its regular clusters are represented from the periods
  they kept, without the extreme periods v4 counted twice.
