"""Time-axis ordering strategies for the distribution representation.

The distribution (duration-curve) representation reproduces each attribute's set
of values but must decide *how to lay those values out in time*. Every strategy
here produces the same per-attribute duration curve — and therefore the same
marginal distribution — and differs only in how much cross-attribute
**concurrency** (co-incidence in time, i.e. the empirical copula) it preserves.

The strategies fall into two groups. ``independent``, ``medoid`` and
``best_member`` give every attribute its own order, taken from the cluster's
mean profile or from one of its real periods (the medoid, or the member whose
timing best reproduces the cluster's correlations). ``reference``,
``consensus`` and ``assignment`` share one order
across all attributes, which pairs the attributes rank by rank: every
attribute's highest value lands on the same time step. That is a conservative
assumption for a coincident peak, not a reproduction of how the attributes
co-occur, and the three differ only in where on the time axis the shared order
is placed.

Each strategy returns an ``order`` array of shape ``(n_attrs, n_timesteps)``:
the timestep position that each attribute's ascending duration-curve value is
placed at. ``final_repr[attr, order[attr]] = repr_values[attr]``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tsam.algorithms.selection import deterministic_argmin


def _first_principal_component(matrix: np.ndarray) -> np.ndarray:
    """First right singular vector of ``matrix``, with a canonical sign.

    A singular vector's sign is arbitrary and platform-dependent, and a flip
    would reverse any ordering derived from it. Forcing the largest-magnitude
    component to be positive makes the result deterministic.
    """
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    pc: np.ndarray = vt[0]
    if pc[np.argmax(np.abs(pc))] < 0:
        pc = -pc
    return np.asarray(pc)


def _independent(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Order each attribute by its own mean profile.

    Stays closest to every attribute's mean profile. Values are paired the way
    the mean profiles are, so the scatter between attributes within the cluster
    is lost and attributes with a weak daily pattern follow the others more
    strongly than they really do. This is the default and matches the historical
    behaviour.
    """
    return means.argsort(axis=1, kind="stable")


def _reference(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Broadcast the reference attribute's ordering to all attributes.

    A single temporal ordering is derived from the reference attribute's mean
    profile and applied to every attribute. All attributes are thereby paired
    rank by rank: each one's highest value falls where the reference attribute
    peaks.
    """
    if reference_attribute_idx is None:
        raise ValueError("The 'reference' strategy requires a reference attribute.")
    n_attrs, n_timesteps = means.shape
    ref_order = means[reference_attribute_idx].argsort(kind="stable")
    return np.broadcast_to(ref_order, (n_attrs, n_timesteps))


def _medoid(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Order every attribute by the cluster medoid's own per-attribute ranks.

    The medoid is a real, physically consistent multivariate period, so
    reproducing its per-attribute rank pattern preserves its joint co-occurrence
    across all attribute pairs, while each attribute still takes the values of
    its own duration curve.
    """
    n_cands = cluster_data.shape[1]
    members = cluster_data.transpose(1, 0, 2).reshape(n_cands, -1)
    distances = np.linalg.norm(members[:, None, :] - members[None, :, :], axis=2)
    medoid_profile = cluster_data[:, deterministic_argmin(distances.sum(axis=0)), :]
    return np.round(medoid_profile, 10).argsort(axis=1, kind="stable")


def _consensus(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Derive one shared ordering from the first principal component of the means.

    Standardises every attribute's mean profile, takes the first principal
    component of the profile matrix as a consensus time axis, and broadcasts it
    to all attributes. Pairs the attributes rank by rank like ``reference``, but
    places the shared order without a manual reference choice.
    """
    n_attrs, n_timesteps = means.shape
    std = means.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    z = (means - means.mean(axis=1, keepdims=True)) / std
    scores = z.T @ _first_principal_component(z.T)
    shared_order = np.round(scores, 10).argsort(kind="stable")
    return np.broadcast_to(shared_order, (n_attrs, n_timesteps))


def _assignment(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Solve for the single shared ordering closest to the cluster mean profile.

    Assigns duration-curve ranks to timesteps to minimise the total squared
    deviation from the cluster's mean profile across all attributes
    simultaneously (a linear assignment problem). The cost of placing rank ``r``
    at timestep ``t`` is that squared deviation summed over attributes. Like
    ``reference`` and ``consensus`` it pairs the attributes rank by rank; only
    the placement of the shared order differs.
    """
    from scipy.optimize import linear_sum_assignment

    n_attrs, n_timesteps = means.shape
    cost = ((repr_values[:, :, None] - means[:, None, :]) ** 2).sum(axis=0)
    rank_idx, time_idx = linear_sum_assignment(cost)
    shared_order = np.empty(n_timesteps, dtype=int)
    shared_order[rank_idx] = time_idx
    return np.broadcast_to(shared_order, (n_attrs, n_timesteps))


def _order_from_template(template: np.ndarray, tie_break: np.ndarray) -> np.ndarray:
    """Rank order of ``template`` along its last axis, ties settled by ``tie_break``.

    A real period often holds one value at several time steps: a solar column is
    zero all night. Where the cluster's duration curve has more non-zero values
    than the template has, the surplus must land on some of those tied time
    steps. Plain time order would send it to the end of the period (sunshine
    late in the evening); ordering the tied steps by ``tie_break`` — the
    cluster's mean profile — sends it where the cluster as a whole is highest
    (dawn and dusk). Steps tied in both keep their time order.

    Args:
        template: Profiles whose ranks define the order, time steps last.
        tie_break: Same shape as ``template``; consulted only where
            ``template`` is tied.

    Returns:
        The argsort positions along the last axis.
    """
    return np.asarray(np.lexsort((tie_break, np.round(template, 10)), axis=-1))


def _best_member(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Order every attribute by the ranks of the best-fitting cluster member.

    Like ``medoid`` this borrows the timing of one real period, so values are
    paired the way they were in that period. The period is chosen for that
    purpose rather than for being central: every member is tried as the
    template, and the one whose resulting typical period comes closest to the
    cluster's pooled correlation matrix (over all members and time steps) is
    kept. Ties inside a member's profile follow the cluster mean profile, see
    :func:`_order_from_template`.

    The comparison uses standardised attributes, so column weights and scaling
    do not influence which member is chosen. All candidates share the same
    duration curves and hence the same variances, which leaves the pairing of
    values as the only thing that separates them.

    A single-attribute cluster has nothing to pair and is ordered like
    ``independent``; a one-member cluster is reproduced as that member.
    """
    n_attrs, n_cands, n_timesteps = cluster_data.shape
    if n_attrs < 2:
        return _independent(cluster_data, means, repr_values, reference_attribute_idx)

    orders = _order_from_template(
        cluster_data, np.broadcast_to(means[:, None, :], cluster_data.shape)
    )
    if n_cands == 1:
        return np.asarray(orders[:, 0, :])

    # The typical period each member would produce as the template.
    candidates = np.empty(cluster_data.shape)
    np.put_along_axis(
        candidates,
        orders,
        np.broadcast_to(repr_values[:, None, :], cluster_data.shape),
        axis=2,
    )

    pooled = cluster_data.reshape(n_attrs, -1)
    centre = pooled.mean(axis=1)
    scale = pooled.std(axis=1)
    # A constant attribute has no co-variation to reproduce; leaving it
    # unscaled makes it contribute nothing instead of dividing by zero.
    scale[np.ptp(pooled, axis=1) == 0] = 1.0

    standardised = (pooled - centre[:, None]) / scale[:, None]
    target = standardised @ standardised.T / pooled.shape[1]
    z = (candidates - centre[:, None, None]) / scale[:, None, None]

    # Squared Frobenius distance between each candidate's correlation matrix
    # R = Z Z^T / T and the pooled one, expanded so that only (T x T) Gram
    # matrices are formed per member — never an (attrs x attrs) matrix each,
    # which would not scale to wide data:
    #   ||R - Q||^2 = ||Z^T Z||^2 / T^2 - 2 <Z, Q Z> / T + ||Q||^2
    gram = z.transpose(1, 2, 0) @ z.transpose(1, 0, 2)
    own = (gram**2).sum(axis=(1, 2)) / n_timesteps**2
    cross = (z * (target @ z.reshape(n_attrs, -1)).reshape(z.shape)).sum(
        axis=(0, 2)
    ) / n_timesteps
    error = own - 2.0 * cross + (target**2).sum()

    return np.asarray(orders[:, deterministic_argmin(error), :])


_Strategy = Callable[[np.ndarray, np.ndarray, np.ndarray, int | None], np.ndarray]

_STRATEGIES: dict[str, _Strategy] = {
    "independent": _independent,
    "reference": _reference,
    "medoid": _medoid,
    "consensus": _consensus,
    "assignment": _assignment,
    "best_member": _best_member,
}

#: The ordering strategies supported by the distribution representation.
CONCURRENCY_METHODS: tuple[str, ...] = tuple(_STRATEGIES)


def compute_ordering(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    method: str | None,
    reference_attribute_idx: int | None,
) -> np.ndarray:
    """Derive the per-attribute time-axis ordering for one cluster.

    Args:
        cluster_data: Cluster members, shape ``(n_attrs, n_cands, n_timesteps)``.
        means: Per-attribute mean profile over the members, shape
            ``(n_attrs, n_timesteps)``, already rounded for stable tie-breaking.
        repr_values: Per-attribute ascending duration curve, shape
            ``(n_attrs, n_timesteps)``.
        method: One of :data:`CONCURRENCY_METHODS`. ``None`` falls back to
            ``"reference"`` when ``reference_attribute_idx`` is given, otherwise
            ``"independent"``.
        reference_attribute_idx: Attribute index used by the ``"reference"``
            strategy; ignored otherwise.

    Returns:
        The ordering array of shape ``(n_attrs, n_timesteps)``.
    """
    if method is None:
        method = "reference" if reference_attribute_idx is not None else "independent"
    try:
        strategy = _STRATEGIES[method]
    except KeyError:
        raise ValueError(
            f"Unknown concurrency method {method!r}. "
            f"Expected one of {CONCURRENCY_METHODS}."
        ) from None
    return strategy(cluster_data, means, repr_values, reference_attribute_idx)
