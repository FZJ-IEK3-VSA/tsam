"""Configuration classes for tsam aggregation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

# Type aliases for clarity
ClusterMethodName = Literal[
    "averaging",
    "kmeans",
    "kmedoids",
    "kmaxoids",
    "hierarchical",
    "contiguous",
]

RepresentationMethod = Literal[
    "mean",
    "medoid",
    "maxoid",
    "distribution",
    "distribution_minmax",
]

# Representation each clustering method falls back to when
# ``ClusterConfig.representation`` is not set: mean-based methods are
# represented by the cluster mean, medoid-based methods by the medoid, and
# kmaxoids by the maxoid. This is the single source of these defaults — resolve
# them through ``ClusterConfig.get_representation`` rather than repeating them.
DEFAULT_REPRESENTATION: dict[ClusterMethodName, RepresentationMethod] = {
    "averaging": "mean",
    "kmeans": "mean",
    "kmedoids": "medoid",
    "kmaxoids": "maxoid",
    "hierarchical": "medoid",
    "contiguous": "medoid",
}

ExtremeMethod = Literal[
    "append",
    "replace",
    "new_cluster",
]

# Runtime-checkable tuple of the valid extreme-period methods, kept in sync with
# the ``ExtremeMethod`` type alias above (single source of truth).
EXTREME_METHODS: tuple[str, ...] = get_args(ExtremeMethod)

ConcurrencyMethod = Literal[
    "independent",
    "reference",
    "medoid",
    "consensus",
    "assignment",
    "best_member",
    "correlation",
    "balanced",
]

# Runtime-checkable tuple of the valid ordering strategies of the distribution
# representation, kept in sync with the ``ConcurrencyMethod`` type alias above.
# It must list the same names as the strategy registry in
# ``tsam.algorithms.concurrency`` (a test pins the two together).
CONCURRENCY_METHODS: tuple[str, ...] = get_args(ConcurrencyMethod)

Solver = Literal["highs", "cbc", "gurobi", "cplex"]


@dataclass(frozen=True)
class KMedoids:
    """Exact k-medoids clustering configuration.

    Selects real periods as cluster centers by solving a MILP. Pass it to
    ``ClusterConfig(method=KMedoids(...))`` to tune the solver. The bare string
    ``method="kmedoids"`` is equivalent to ``KMedoids()`` with defaults.

    Args:
        solver: MILP solver. Options: "highs" (open source, default), "cbc",
            "gurobi", "cplex".
        options: Solver options forwarded verbatim to the solver. Option names
            are solver-specific — e.g. ``{"time_limit": 300}`` to bound HiGHS
            runtime in seconds, ``{"mip_rel_gap": 0.01}`` for the optimality gap,
            or ``{"threads": 4}``. Empty by default (the solver's own defaults
            apply, i.e. no enforced time limit).
    """

    solver: Solver = "highs"
    # Excluded from __hash__ (dicts are unhashable) but kept in __eq__ so two
    # configs differing only in options still compare unequal.
    options: dict[str, Any] = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict tagged with ``type``."""
        result: dict[str, Any] = {"type": "kmedoids"}
        if self.solver != "highs":
            result["solver"] = self.solver
        if self.options:
            result["options"] = dict(self.options)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KMedoids:
        """Rebuild from a dict of solver options."""
        return cls(
            solver=data.get("solver", "highs"),
            options=data.get("options", {}),
        )


@dataclass(frozen=True)
class KMeans:
    """K-means clustering configuration.

    Groups periods around synthesized centroids. Pass it to
    ``ClusterConfig(method=KMeans(...))`` to control the restart count; the
    bare string ``method="kmeans"`` is equivalent to ``KMeans()``.

    Args:
        n_init: How many times k-means is run from a different random
            initialization, keeping the best result by inertia. ``None`` uses
            tsam's default, which is 100 for ordinary clustering and 30 when
            ``use_duration_curves=True``.

            More restarts cost proportionally more time and buy a better and
            more reproducible optimum: at 40 clusters over a year of 40
            profiles, 100 restarts take about 600 ms against 60 ms for 10 —
            scikit-learn's own default — and 6 ms for 1. Lowering it is the
            single largest speedup available for k-means, at the price of a
            possibly different local optimum, so it is left to the caller
            rather than changed here.
        random_state: Seed for the initialization. ``None`` — the default, and
            what tsam has always passed — draws from an unseeded RNG, so two
            identical calls can return different clusters. Set an integer to
            make a run reproducible; that is worth more the lower ``n_init``
            is, since fewer restarts leave more of the outcome to the draw.
    """

    n_init: int | None = None
    random_state: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict tagged with ``type``."""
        result: dict[str, Any] = {"type": "kmeans"}
        if self.n_init is not None:
            result["n_init"] = self.n_init
        if self.random_state is not None:
            result["random_state"] = self.random_state
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KMeans:
        """Rebuild from a dict."""
        return cls(
            n_init=data.get("n_init"),
            random_state=data.get("random_state"),
        )


ConcurrencyWeightKey = str | tuple[str, str]
ConcurrencyWeightItem = tuple[ConcurrencyWeightKey, float]
ConcurrencyWeightsInput = (
    Mapping[ConcurrencyWeightKey, float] | tuple[ConcurrencyWeightItem, ...]
)


def _normalize_concurrency_weights(
    weights: ConcurrencyWeightsInput | None,
) -> tuple[ConcurrencyWeightItem, ...] | None:
    """Validate and canonicalize ``Distribution.concurrency_weights``."""
    if weights is None:
        return None
    items: list[tuple[Any, Any]]
    if isinstance(weights, tuple):
        items = list(weights)
    elif isinstance(weights, Mapping):
        items = list(weights.items())
    else:
        raise TypeError(
            "concurrency_weights must be a mapping of column names or "
            "(col_a, col_b) pairs to non-negative weights, got "
            f"{type(weights).__name__}."
        )
    if not items:
        return None

    col_entries: dict[str, float] = {}
    pair_entries: dict[tuple[str, str], float] = {}
    for raw_key, raw_val in items:
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise TypeError(
                f"concurrency_weights values must be numbers, got {raw_val!r} "
                f"for {raw_key!r}."
            )
        val = float(raw_val)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"concurrency_weights must be finite and non-negative, got "
                f"{raw_val!r} for {raw_key!r}."
            )
        if isinstance(raw_key, str):
            col_entries[raw_key] = val
        elif (
            isinstance(raw_key, tuple)
            and len(raw_key) == 2
            and isinstance(raw_key[0], str)
            and isinstance(raw_key[1], str)
        ):
            first, second = raw_key
            if first == second:
                raise ValueError(
                    f"concurrency_weights cannot weight a column against itself: "
                    f"{raw_key!r}."
                )
            canon = (first, second) if first < second else (second, first)
            if canon in pair_entries:
                raise ValueError(
                    f"Duplicate symmetric pair {raw_key!r} in concurrency_weights."
                )
            pair_entries[canon] = val
        else:
            raise TypeError(
                "concurrency_weights keys must be column name strings or "
                f"(col_a, col_b) string pairs, got {raw_key!r}."
            )

    ordered: list[tuple[str | tuple[str, str], float]] = [
        (k, col_entries[k]) for k in sorted(col_entries)
    ]
    ordered.extend((k, pair_entries[k]) for k in sorted(pair_entries))
    return tuple(ordered)


def resolve_concurrency_pair_weights(
    weights: ConcurrencyWeightsInput | None,
    columns: Iterable[Any],
) -> Any:
    """Build the symmetric ``(n_attrs, n_attrs)`` pair-weight matrix for *columns*."""
    normalized = _normalize_concurrency_weights(weights)
    if not normalized:
        return None
    import numpy as np

    col_list = list(columns)
    index = {col: idx for idx, col in enumerate(col_list)}
    missing: list[str] = []
    for key, _ in normalized:
        names = (key,) if isinstance(key, str) else key
        for name in names:
            if name not in index and name not in missing:
                missing.append(name)
    if missing:
        raise ValueError(
            f"Distribution names columns {missing} in concurrency_weights "
            f"that are not in the data {col_list}."
        )

    col_w = np.ones(len(col_list), dtype=float)
    for key, val in normalized:
        if isinstance(key, str):
            col_w[index[key]] = val
    matrix = np.outer(col_w, col_w)
    for key, val in normalized:
        if isinstance(key, tuple):
            i, j = index[key[0]], index[key[1]]
            matrix[i, j] = val
            matrix[j, i] = val
    np.fill_diagonal(matrix, 0.0)
    return matrix


@dataclass(frozen=True)
class Distribution:
    """Representation that preserves the value distribution (duration curve).

    Args:
        scope: "local" preserves each group's own distribution separately. The
            group is a cluster of periods for a cluster representation, or a
            segment of timesteps for a segment representation. "global"
            preserves only the distribution of the enclosing whole (the full
            time series for a cluster representation, a single period for a
            segment representation). "cluster" is accepted as a deprecated alias
            for "local" (the old name, which was misleading for segment
            representations where the group is a segment, not a cluster).
        preserve_minmax: If True, also preserves min/max values per timestep
            (equivalent to old "distribution_minmax").
        reference_attribute: Name of a data column whose mean profile supplies
            the single time order used by ``concurrency="reference"``. Only
            valid with ``scope="local"``. Giving it without ``concurrency``
            selects ``"reference"``; no other strategy uses it.
        concurrency: Strategy used to lay each attribute's duration-curve values
            onto the time axis, one of ``"independent"``, ``"reference"``,
            ``"medoid"``, ``"consensus"``, ``"assignment"``, ``"best_member"``,
            ``"correlation"``, ``"balanced"``. Every strategy keeps each
            attribute's own distribution. They differ in which values of
            different attributes end up on the same time step, i.e. in the
            attributes' concurrency (co-incidence in time):

            - ``"independent"`` (default): each attribute is ordered by its own
              mean profile. Closest to each attribute's typical shape; values
              are paired the way the mean profiles are, which overstates how
              strongly attributes with a weak daily pattern follow the others.
            - ``"medoid"``: each attribute is ordered by the ranks of the
              cluster's medoid period, so values are paired the way they were
              in that real period.
            - ``"best_member"``: like ``"medoid"``, but the real period is the
              cluster member whose timing best reproduces the cluster's
              correlations between attributes, rather than its most central
              one. Where that period holds the same value at several time
              steps (a solar column at night), the cluster mean profile decides
              their order.
            - ``"correlation"``: every attribute follows the timing of a real
              cluster member, but not necessarily the same one. Starting from
              the ``"best_member"`` choice, members are exchanged attribute by
              attribute until the typical period reproduces the cluster's
              correlations between attributes as closely as it can. With many
              attributes no single period fits all pairs, so this is the
              strategy to use when the co-occurrence of attributes matters.
            - ``"balanced"``: starts from ``"correlation"`` and refines each
              attribute's permutation by deterministic pairwise time-step swaps
              that jointly reduce cross-attribute correlation error, deviation
              from the cluster mean profile, and excess intra-period ramping.
              Preserves the exact same marginal duration curves while avoiding
              the artificial step-to-step roughness of raw member-rank templates.
            - ``"reference"``, ``"consensus"``, ``"assignment"``: one order is
              shared by all attributes, so every attribute's highest value
              falls on the same time step, its second highest on another, and
              so on. This yields a conservative coincident peak, but it makes
              all attributes rise and fall together and is wrong for attributes
              that move in opposite directions. The three differ only in where
              on the time axis the shared order is placed: by
              ``reference_attribute``'s mean profile, by the first principal
              component of all mean profiles, or by the best fit to all mean
              profiles.

            Only valid with ``scope="local"``. If None, resolves to
            ``"reference"`` when ``reference_attribute`` is given, otherwise
            ``"independent"``.
        mean_columns: Columns that keep a time course instead of a duration
            curve: their typical period is the mean of the cluster's periods,
            time step by time step. This gives the lowest time-step error a
            cluster can have and keeps the integral, but it flattens the
            course and narrows the range of values. Use it for columns where
            the value at each moment matters more than which values occur.
        medoid_columns: Columns that keep the course of one real period of the
            cluster: the member closest to all others, judged on these columns
            only. All columns listed here take the same period, so they stay
            exactly as they occurred together. Slightly more time-step error
            than ``mean_columns``, but the swings within a period are real.
        fitted_columns: Columns that keep the course of a real period of the
            cluster chosen by the co-occurrence fit rather than by centrality.
            With ``concurrency="best_member"``, ``"correlation"`` or
            ``"balanced"``, each listed column takes the real member period
            whose trajectory best reproduces the cluster's cross-column
            correlations while staying close to the cluster mean level — useful
            for price series where ``price * generation`` market values and
            realistic intra-period spreads both matter. With non-fitting
            strategies, falls back to the medoid period of these columns.

            All three lists only apply with ``scope="local"`` and only to a
            cluster representation. Every column not listed keeps the
            distribution representation unchanged. With
            ``concurrency="best_member"``, ``"correlation"`` or ``"balanced"``
            the other columns are ordered to fit these courses as well; the
            other strategies ignore them.
        concurrency_weights: Optional non-negative weights controlling how
            strongly each column or pair of columns enters the co-occurrence
            fit of ``"best_member"``, ``"correlation"`` and ``"balanced"``.
            Accepts a mapping whose keys are column names (setting per-column
            weights ``w_a``, unlisted columns defaulting to ``1.0``, yielding
            pair weights ``w_a * w_b``) and/or ``(col_a, col_b)`` 2-tuples
            (explicitly overriding that pair's weight). Columns whose total
            pair weight is ``0.0`` (for example ``{"T": 0.0}``) keep their
            smooth ``"independent"`` mean-profile ordering while the remaining
            columns fit their joint co-occurrence tightly. Only valid with
            ``scope="local"`` on a cluster representation.
        segment_aware: When ``True`` and temporal segmentation
            (:class:`SegmentConfig`) is active, rebuild each non-extreme
            cluster's segmented distribution columns directly from duration-
            weighted quantile slices of the cluster's member periods rather than
            averaging adjacent hourly steps of the pre-segmented representative,
            and order those segment quantiles under the configured
            ``concurrency`` strategy and ``concurrency_weights``. Preserves each
            typical period's integral while preventing segmentation from
            washing out value distributions and cross-column concurrency. Only
            valid with ``scope="local"`` on a cluster representation; has no
            effect when ``segments`` is ``None``.

    Note:
        When used as a segment representation (``SegmentConfig.representation``),
        each segment is a single value per attribute, which constrains two
        options: ``preserve_minmax`` only takes effect with ``scope="global"``
        (a single value cannot carry both min and max, so ``scope="local"``
        keeps the integral-preserving mean), and ``concurrency`` /
        ``reference_attribute`` are not supported (there is no within-period time
        axis left to order — set them on the cluster representation, where
        ordering runs before segmentation).
    """

    # "cluster" is a deprecated alias for "local"; normalized in __post_init__.
    scope: Literal["local", "global", "cluster"] = "local"
    preserve_minmax: bool = False
    reference_attribute: str | None = None
    concurrency: ConcurrencyMethod | None = None
    mean_columns: Sequence[str] = ()
    medoid_columns: Sequence[str] = ()
    fitted_columns: Sequence[str] = ()
    concurrency_weights: ConcurrencyWeightsInput | None = None
    segment_aware: bool = False

    def __post_init__(self) -> None:
        course_fields = ("mean_columns", "medoid_columns", "fitted_columns")
        for name in course_fields:
            columns = getattr(self, name)
            if isinstance(columns, str):
                raise TypeError(
                    f"{name} must be a list of column names, got the string "
                    f"{columns!r}. Pass [{columns!r}] to select that one column."
                )
            # frozen dataclass: store a tuple so the object stays hashable.
            object.__setattr__(self, name, tuple(dict.fromkeys(columns)))
        for idx, first in enumerate(course_fields):
            first_cols = getattr(self, first)
            for second in course_fields[idx + 1 :]:
                second_cols = getattr(self, second)
                both = [col for col in first_cols if col in second_cols]
                if both:
                    raise ValueError(
                        f"Columns {both} are listed in both {first} and "
                        f"{second}. A column follows one course, so list it in "
                        "only one course option."
                    )
        if (
            self.mean_columns or self.medoid_columns or self.fitted_columns
        ) and self.scope not in (
            "local",
            "cluster",
        ):
            raise ValueError(
                "mean_columns / medoid_columns / fitted_columns are only "
                "supported with scope='local'."
            )
        object.__setattr__(
            self,
            "concurrency_weights",
            _normalize_concurrency_weights(self.concurrency_weights),
        )
        if self.concurrency_weights is not None and self.scope not in (
            "local",
            "cluster",
        ):
            raise ValueError(
                "concurrency_weights is only supported with scope='local'."
            )
        if not isinstance(self.segment_aware, bool):
            raise TypeError(
                f"segment_aware must be a bool, got {type(self.segment_aware).__name__}."
            )
        if self.segment_aware and self.scope not in ("local", "cluster"):
            raise ValueError("segment_aware is only supported with scope='local'.")
        if self.concurrency is not None and self.concurrency not in CONCURRENCY_METHODS:
            raise ValueError(
                f"Unknown concurrency method {self.concurrency!r}. "
                f"Valid options: {list(CONCURRENCY_METHODS)}"
            )
        if self.scope == "cluster":
            warnings.warn(
                'Distribution scope="cluster" is deprecated; use scope="local" '
                "instead (the two are equivalent). The name was renamed because "
                '"cluster" is misleading for segment representations, where the '
                "group being preserved is a segment, not a cluster.",
                FutureWarning,
                stacklevel=2,
            )
            # frozen dataclass: normalize the deprecated alias in place.
            object.__setattr__(self, "scope", "local")
        if self.reference_attribute is not None and self.scope != "local":
            raise ValueError(
                "reference_attribute is only supported with scope='local'."
            )
        if (
            self.concurrency is not None
            and self.concurrency != "independent"
            and self.scope != "local"
        ):
            raise ValueError("concurrency is only supported with scope='local'.")
        if self.concurrency == "reference" and self.reference_attribute is None:
            raise ValueError(
                "concurrency='reference' requires reference_attribute to be set."
            )
        if self.reference_attribute is not None and self.concurrency not in (
            None,
            "reference",
        ):
            warnings.warn(
                f"reference_attribute={self.reference_attribute!r} has no effect "
                f"together with concurrency={self.concurrency!r}: only the "
                '"reference" strategy uses it. Drop reference_attribute or set '
                'concurrency="reference".',
                UserWarning,
                stacklevel=2,
            )
        if self.concurrency_weights is not None and self.concurrency not in (
            "best_member",
            "correlation",
            "balanced",
        ):
            warnings.warn(
                f"concurrency_weights has no effect together with "
                f"concurrency={self.concurrency!r}: only 'best_member', "
                "'correlation' and 'balanced' fit cross-column co-occurrence.",
                UserWarning,
                stacklevel=2,
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {"type": "distribution"}
        if self.scope != "local":
            result["scope"] = self.scope
        if self.preserve_minmax:
            result["preserve_minmax"] = self.preserve_minmax
        if self.reference_attribute is not None:
            result["reference_attribute"] = self.reference_attribute
        if self.concurrency is not None:
            result["concurrency"] = self.concurrency
        if self.mean_columns:
            result["mean_columns"] = list(self.mean_columns)
        if self.medoid_columns:
            result["medoid_columns"] = list(self.medoid_columns)
        if self.fitted_columns:
            result["fitted_columns"] = list(self.fitted_columns)
        if self.concurrency_weights:
            norm_cw = _normalize_concurrency_weights(self.concurrency_weights) or ()
            cols_dict = {k: v for k, v in norm_cw if isinstance(k, str)}
            pairs_list = [[k[0], k[1], v] for k, v in norm_cw if isinstance(k, tuple)]
            if pairs_list:
                result["concurrency_weights"] = {
                    "columns": cols_dict,
                    "pairs": pairs_list,
                }
            else:
                result["concurrency_weights"] = cols_dict
        if self.segment_aware:
            result["segment_aware"] = True
        return result

    @classmethod
    def from_dict(cls, data: dict) -> Distribution:
        """Create from dictionary (e.g., loaded from JSON)."""
        raw_cw = data.get("concurrency_weights")
        parsed_cw: dict[str | tuple[str, str], float] | None = None
        if isinstance(raw_cw, Mapping):
            if "pairs" in raw_cw and isinstance(raw_cw.get("pairs"), list):
                parsed_cw = dict(raw_cw.get("columns") or {})
                for c1, c2, val in raw_cw["pairs"]:
                    parsed_cw[(str(c1), str(c2))] = float(val)
            else:
                parsed_cw = {str(k): float(v) for k, v in raw_cw.items()}
        return cls(
            scope=data.get("scope", "local"),
            preserve_minmax=data.get("preserve_minmax", False),
            reference_attribute=data.get("reference_attribute"),
            concurrency=data.get("concurrency"),
            mean_columns=data.get("mean_columns", ()),
            medoid_columns=data.get("medoid_columns", ()),
            fitted_columns=data.get("fitted_columns", ()),
            concurrency_weights=parsed_cw,
            segment_aware=data.get("segment_aware", False),
        )


@dataclass(frozen=True)
class MinMaxMean:
    """Representation combining min, max, and mean per column.

    Columns not listed in max_columns or min_columns default to mean.

    Args:
        max_columns: Columns represented by their maximum value across cluster
            members.
        min_columns: Columns represented by their minimum value across cluster
            members.
    """

    max_columns: list[str] = field(default_factory=list)
    min_columns: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        both = [col for col in self.max_columns if col in self.min_columns]
        if both:
            raise ValueError(
                f"Columns {both} are listed in both max_columns and min_columns. "
                "A column is represented by one value per timestep, so it cannot "
                "keep its maximum and its minimum at the same time — list it in "
                "one of the two."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {"type": "minmax_mean"}
        if self.max_columns:
            result["max_columns"] = self.max_columns
        if self.min_columns:
            result["min_columns"] = self.min_columns
        return result

    @classmethod
    def from_dict(cls, data: dict) -> MinMaxMean:
        """Create from dictionary (e.g., loaded from JSON)."""
        return cls(
            max_columns=data.get("max_columns", []),
            min_columns=data.get("min_columns", []),
        )


# Union type for representation (strings remain valid for backward compat)
Representation = RepresentationMethod | Distribution | MinMaxMean


def _reject_minmax_mean_string(representation: object) -> None:
    """Reject the bare ``"minmax_mean"`` string.

    The string cannot say which columns keep their min or max, so it used to
    fall back to ``"mean"`` for every column without any signal (#490).
    """
    if representation == "minmax_mean":
        raise ValueError(
            'representation="minmax_mean" cannot specify which columns use min '
            "or max. Pass MinMaxMean(max_columns=[...], min_columns=[...]) instead."
        )


# The clustering method: a string name (backward compat) or a typed object
# carrying that method's options (currently ``KMedoids`` and ``KMeans``;
# more may follow).
ClusterMethod = ClusterMethodName | KMedoids | KMeans


def method_name(method: ClusterMethod) -> ClusterMethodName:
    """Canonical string name of a clustering method, in either form.

    A method-config object and the bare string name the same method:
    ``KMedoids(...)`` is ``"kmedoids"``, ``KMeans(...)`` is ``"kmeans"``. Anything
    dispatching on the name resolves it through here.
    """
    if isinstance(method, KMedoids):
        return "kmedoids"
    if isinstance(method, KMeans):
        return "kmeans"
    return method


def method_to_dict(method: ClusterMethod) -> str | dict[str, Any]:
    """Serialize a clustering method to a JSON-compatible format."""
    if isinstance(method, (KMedoids, KMeans)):
        return method.to_dict()
    return method


def method_from_dict(data: str | dict) -> ClusterMethod:
    """Deserialize a clustering method from a JSON-compatible format."""
    if isinstance(data, str):
        return data  # type: ignore[return-value]
    method_type = data.get("type")
    if method_type == "kmedoids":
        return KMedoids.from_dict(data)
    if method_type == "kmeans":
        return KMeans.from_dict(data)
    raise ValueError(f"Unknown clustering method type: {method_type!r}")


def representation_to_dict(rep: Representation) -> str | dict[str, Any]:
    """Serialize a representation value to a JSON-compatible format."""
    if isinstance(rep, (Distribution, MinMaxMean)):
        return rep.to_dict()
    return rep


def representation_from_dict(data: str | dict) -> Representation:
    """Deserialize a representation value from a JSON-compatible format."""
    if isinstance(data, str):
        return data  # type: ignore[return-value]
    # It's a dict with a "type" key
    rep_type = data.get("type")
    if rep_type == "distribution":
        return Distribution.from_dict(data)
    if rep_type == "minmax_mean":
        return MinMaxMean.from_dict(data)
    raise ValueError(f"Unknown representation type: {rep_type!r}")


class ClusterConfig:
    """Configuration for the clustering algorithm.

    Args:
        method: Clustering algorithm to use. Accepts a string shortcut or a
            config object carrying that method's own options (``KMeans``,
            ``KMedoids``).
            - "averaging": Sequential averaging of periods
            - "kmeans": K-means clustering (fast, uses centroids); pass
              ``KMeans(n_init=..., random_state=...)`` to control the restart
              count and the seed
            - "kmedoids": K-medoids using MILP optimization (uses actual
              periods); pass ``KMedoids(solver=..., options=...)`` to
              configure the solver
            - "kmaxoids": K-maxoids (selects most dissimilar periods)
            - "hierarchical": Agglomerative hierarchical clustering
            - "contiguous": Hierarchical with temporal contiguity constraint
        representation: How to represent cluster centers. Accepts either a
            string shortcut or a typed representation object for additional
            options.

            String shortcuts:
            - "mean": Centroid (average of cluster members)
            - "medoid": Actual period closest to centroid
            - "maxoid": Actual period most dissimilar to others
            - "distribution": Preserve value distribution (duration curve)
            - "distribution_minmax": Distribution + preserve min/max values

            Typed objects (for additional options):
            - ``Distribution(scope="local"|"global", preserve_minmax=False)``:
              Preserve value distribution. ``scope`` controls whether each
              cluster's distribution is preserved separately ("local") or
              only the overall time series distribution ("global"). ``"cluster"``
              is a deprecated alias for ``"local"``.
            - ``MinMaxMean(max_columns=[...], min_columns=[...])``:
              Combine min/max/mean per column. Columns not listed default to mean.

            Default depends on method:
            - "mean" for averaging, kmeans
            - "medoid" for kmedoids, hierarchical, contiguous
            - "maxoid" for kmaxoids
        scale_by_column_means: Divide each column by its mean after MinMax
            normalization, so all columns have equal mean before clustering.
            Useful when columns have very different scales.
        use_duration_curves: Sort values within each period before clustering.
            Matches periods by their value distribution rather than timing.
        include_period_sums: Include period totals as additional features for
            clustering. Helps preserve total energy/load values.
        solver: Deprecated. Use ``method=KMedoids(solver=...)`` instead. When
            set, forwarded to the k-medoids config.
    """

    method: ClusterMethod
    representation: Representation | None
    scale_by_column_means: bool
    use_duration_curves: bool
    include_period_sums: bool

    __slots__ = (
        "include_period_sums",
        "method",
        "representation",
        "scale_by_column_means",
        "use_duration_curves",
    )

    def __init__(
        self,
        method: ClusterMethod = "hierarchical",
        representation: Representation | None = None,
        scale_by_column_means: bool = False,
        use_duration_curves: bool = False,
        include_period_sums: bool = False,
        solver: Solver | None = None,
    ) -> None:
        if solver is not None:
            warnings.warn(
                "ClusterConfig(solver=...) is deprecated; pass "
                "method=KMedoids(solver=...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if isinstance(method, KMedoids):
                method = replace(method, solver=solver)
            elif method == "kmedoids":
                method = KMedoids(solver=solver)
            # solver has no effect for non-kmedoids methods (it never did); ignored.

        _reject_minmax_mean_string(representation)

        object.__setattr__(self, "method", method)
        object.__setattr__(self, "representation", representation)
        object.__setattr__(self, "scale_by_column_means", scale_by_column_means)
        object.__setattr__(self, "use_duration_curves", use_duration_curves)
        object.__setattr__(self, "include_period_sums", include_period_sums)

        if representation is not None and use_duration_curves:
            warnings.warn(
                f"representation={representation!r} has no effect together with "
                "use_duration_curves=True. Periods clustered by their duration "
                "curve are always represented by the real period closest to the "
                "cluster's duration-curve centroid, since a synthesized "
                "representative would carry a temporal shape that no period in "
                "the cluster ever had. Drop one of the two settings.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def method_name(self) -> ClusterMethodName:
        """Canonical string name of the clustering method."""
        return method_name(self.method)

    @property
    def solver(self) -> Solver:
        """Solver used by the k-medoids method (``"highs"`` for other methods)."""
        return self.method.solver if isinstance(self.method, KMedoids) else "highs"

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("ClusterConfig is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("ClusterConfig is immutable")

    def __getstate__(self) -> dict:
        return {s: getattr(self, s) for s in self.__slots__}

    def __setstate__(self, state: dict) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClusterConfig):
            return NotImplemented
        return all(getattr(self, s) == getattr(other, s) for s in self.__slots__)

    def __hash__(self) -> int:
        return hash(tuple(getattr(self, s) for s in self.__slots__))

    def __repr__(self) -> str:
        parts = ", ".join(f"{s}={getattr(self, s)!r}" for s in self.__slots__)
        return f"ClusterConfig({parts})"

    def get_representation(self) -> Representation:
        """Get the representation, using the method's default if not specified."""
        if self.representation is not None:
            return self.representation
        return DEFAULT_REPRESENTATION.get(self.method_name, "mean")

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {"method": method_to_dict(self.method)}
        if self.representation is not None:
            result["representation"] = representation_to_dict(self.representation)
        if self.scale_by_column_means:
            result["scale_by_column_means"] = self.scale_by_column_means
        if self.use_duration_curves:
            result["use_duration_curves"] = self.use_duration_curves
        if self.include_period_sums:
            result["include_period_sums"] = self.include_period_sums
        return result

    @classmethod
    def from_dict(cls, data: dict) -> ClusterConfig:
        """Create from dictionary (e.g., loaded from JSON)."""
        rep_data = data.get("representation")
        representation = (
            representation_from_dict(rep_data) if rep_data is not None else None
        )
        method = method_from_dict(data.get("method", "hierarchical"))
        # Legacy flat form: {"method": "kmedoids", "solver": ...}
        if method == "kmedoids" and "solver" in data:
            method = KMedoids(solver=data["solver"])
        return cls(
            method=method,
            representation=representation,
            scale_by_column_means=data.get("scale_by_column_means", False),
            use_duration_curves=data.get("use_duration_curves", False),
            include_period_sums=data.get("include_period_sums", False),
        )


@dataclass(frozen=True)
class SegmentConfig:
    """Configuration for temporal segmentation within periods.

    Segmentation reduces the temporal resolution within each typical period,
    grouping consecutive timesteps into segments. The algorithm is fixed:
    constrained agglomerative clustering that may only merge *adjacent*
    timesteps. Unlike :class:`ClusterConfig`, there is therefore no ``method``
    choice — the only adjustable settings are the number of segments and how
    each segment is represented.

    Args:
        n_segments: Number of segments per period. Must be less than or equal to
            the number of timesteps per period. Example: period_duration=24 with
            hourly data has 24 timesteps, so n_segments could be 1-24.
        representation: How to represent each segment:
            - "mean": Average value of timesteps in segment
            - "medoid": Actual timestep closest to segment mean
            - "distribution": Preserve distribution within segment
            - ``Distribution(...)``: Distribution with additional options (see Note)
            - ``MinMaxMean(...)``: Per-column min/max/mean

    Note:
        A segment collapses each attribute to a **single value**, so the
        ``Distribution`` options behave differently than for a cluster
        representation:

        - ``scope="local"`` (the default) is equivalent to ``"mean"`` — each
          segment's single value is the mean of its timesteps. Only
          ``scope="global"`` produces a distinct result (it matches the whole
          period's value distribution rather than each segment's mean).
        - ``preserve_minmax`` only takes effect with ``scope="global"``; a
          single value cannot carry both the min and the max, so with
          ``scope="local"`` it is silently ignored and the integral-preserving
          mean is kept (a ``UserWarning`` is emitted).
    """

    n_segments: int
    representation: Representation = "mean"

    def __post_init__(self) -> None:
        if self.n_segments < 1:
            raise ValueError(f"n_segments must be positive, got {self.n_segments}")
        # Note: Upper bound validation (n_segments <= timesteps_per_period)
        # is performed in api.aggregate() when period_duration is known.
        _reject_minmax_mean_string(self.representation)
        if isinstance(self.representation, Distribution) and (
            self.representation.mean_columns
            or self.representation.medoid_columns
            or self.representation.fitted_columns
            or self.representation.concurrency_weights
            or self.representation.segment_aware
        ):
            raise ValueError(
                "mean_columns / medoid_columns / fitted_columns / "
                "concurrency_weights / segment_aware are not supported for "
                "segment representations: a segment holds a single value per "
                "column, so there is no course or ordering to fit. Set them on "
                "the cluster representation instead."
            )
        if (
            isinstance(self.representation, Distribution)
            and self.representation.preserve_minmax
            and self.representation.scope == "local"
        ):
            warnings.warn(
                'preserve_minmax has no effect on a scope="local" segment '
                "representation: each segment collapses to a single value per "
                "attribute, which cannot carry both the min and the max, so the "
                'integral-preserving mean is kept. Use scope="global" to preserve '
                "segment min/max.",
                UserWarning,
                stacklevel=2,
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {"n_segments": self.n_segments}
        if self.representation != "mean":
            result["representation"] = representation_to_dict(self.representation)
        return result

    @classmethod
    def from_dict(cls, data: dict) -> SegmentConfig:
        """Create from dictionary (e.g., loaded from JSON)."""
        rep_data = data.get("representation", "mean")
        return cls(
            n_segments=data["n_segments"],
            representation=representation_from_dict(rep_data),
        )


@dataclass(frozen=True)
class ExtremeConfig:
    """Configuration for preserving extreme periods.

    Extreme periods contain critical peak values that must be preserved
    in the aggregated representation (e.g., peak demand for capacity sizing).

    Args:
        method: How to handle extreme periods:
            - "append": Add extreme periods as additional cluster centers
            - "replace": Replace the nearest cluster center with the extreme
            - "new_cluster": Add as new cluster and reassign affected periods
        max_value: Column names where the maximum value should be preserved. The
            entire period containing that single extreme value becomes an extreme
            period. Example: ["electricity_demand"] to preserve peak demand hour.
        min_value: Column names where the minimum value should be preserved.
            Example: ["temperature"] to preserve coldest hour.
        max_period: Column names where the period with maximum mean should be
            preserved. Example: ["solar_generation"] to preserve highest solar day.
        min_period: Column names where the period with minimum mean should be
            preserved. Example: ["wind_generation"] to preserve lowest wind day.
    """

    method: ExtremeMethod = "append"
    max_value: list[str] = field(default_factory=list)
    min_value: list[str] = field(default_factory=list)
    max_period: list[str] = field(default_factory=list)
    min_period: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.method not in EXTREME_METHODS:
            raise ValueError(
                f"Unknown extreme period method {self.method!r}. "
                f"Valid options: {list(EXTREME_METHODS)}"
            )

    def has_extremes(self) -> bool:
        """Check if any extreme periods are configured."""
        return bool(
            self.max_value or self.min_value or self.max_period or self.min_period
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {}
        if self.method != "append":
            result["method"] = self.method
        if self.max_value:
            result["max_value"] = self.max_value
        if self.min_value:
            result["min_value"] = self.min_value
        if self.max_period:
            result["max_period"] = self.max_period
        if self.min_period:
            result["min_period"] = self.min_period
        return result

    @classmethod
    def from_dict(cls, data: dict) -> ExtremeConfig:
        """Create from dictionary (e.g., loaded from JSON)."""
        return cls(
            method=data.get("method", "append"),
            max_value=data.get("max_value", []),
            min_value=data.get("min_value", []),
            max_period=data.get("max_period", []),
            min_period=data.get("min_period", []),
        )
