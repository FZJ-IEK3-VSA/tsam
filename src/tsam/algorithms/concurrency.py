"""Time-axis ordering strategies for the distribution representation.

The distribution (duration-curve) representation reproduces each attribute's set
of values but must decide *how to lay those values out in time*. Every strategy
here produces the same per-attribute duration curve — and therefore the same
marginal distribution — and differs only in how much cross-attribute
**concurrency** (co-incidence in time, i.e. the empirical copula) it preserves.

The strategies fall into two groups. ``independent``, ``medoid``,
``best_member``, ``correlation`` and ``balanced`` give every attribute its own
order, taken from the cluster's mean profile or from its real periods: the
medoid, the member whose timing best reproduces the cluster's correlations, one
such member per attribute chosen jointly (``correlation``), or that joint choice
refined by smooth pairwise time-step swaps (``balanced``). ``reference``,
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

from collections.abc import Callable, Sequence

import numpy as np

from tsam.algorithms.selection import deterministic_argmax, deterministic_argmin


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


def _member_candidates(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    fixed_profiles: dict[int, np.ndarray] | None = None,
    fitted_attributes: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The typical period each member would produce as the timing template.

    For every member and attribute the duration-curve values are laid out in
    the member's rank order (ties follow the cluster mean profile, see
    :func:`_order_from_template`). Candidates and cluster are then standardised
    with the cluster's pooled mean and spread per attribute, so that everything
    built on them is independent of column weights and scaling. All candidates
    share the same duration curves and hence the same variances, which leaves
    the pairing of values as the only thing that separates them.

    An attribute in ``fixed_profiles`` does not take its typical period from a
    duration curve at all: its course is given. Every member's candidate then
    holds that same course for it, so the attribute cannot be re-ordered, but
    the others are still judged on how well they pair with it.

    Returns:
        ``orders``, the rank order per attribute and member, shape
        ``(n_attrs, n_cands, n_timesteps)``; ``z``, the standardised candidates
        in the same shape; and ``target``, the cluster's pooled correlation
        matrix over all members and time steps, shape ``(n_attrs, n_attrs)``.
    """
    n_attrs = cluster_data.shape[0]
    orders = _order_from_template(
        cluster_data, np.broadcast_to(means[:, None, :], cluster_data.shape)
    )
    candidates = np.empty(cluster_data.shape)
    np.put_along_axis(
        candidates,
        orders,
        np.broadcast_to(repr_values[:, None, :], cluster_data.shape),
        axis=2,
    )
    for a in fitted_attributes or ():
        candidates[a] = cluster_data[a]

    pooled = cluster_data.reshape(n_attrs, -1)
    centre = pooled.mean(axis=1)
    scale = pooled.std(axis=1)
    # A constant attribute has no co-variation to reproduce; leaving it
    # unscaled makes it contribute nothing instead of dividing by zero.
    for a, profile in (fixed_profiles or {}).items():
        if np.ptp(pooled[a]) == 0 and np.ptp(profile) > 0:
            p_std = float(np.std(profile))
            if p_std > 0:
                centre[a] = float(np.mean(profile))
                scale[a] = p_std
    scale[(np.ptp(pooled, axis=1) == 0) & (scale == 0)] = 1.0
    scale[scale == 0] = 1.0

    standardised = (pooled - centre[:, None]) / scale[:, None]
    target = standardised @ standardised.T / pooled.shape[1]
    z = (candidates - centre[:, None, None]) / scale[:, None, None]
    for a, profile in (fixed_profiles or {}).items():
        z[a] = (profile - centre[a]) / scale[a]
    return orders, z, target


def _active_pair_weights(
    pair_weights: np.ndarray,
    varying: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero diagonal and constant attributes in ``pair_weights``; return ``(W, active)``."""
    w = np.array(pair_weights, dtype=float, copy=True)
    np.fill_diagonal(w, 0.0)
    w[~varying, :] = 0.0
    w[:, ~varying] = 0.0
    return w, w.sum(axis=1) > 0


def _closest_member(
    z: np.ndarray,
    target: np.ndarray,
    extra_cost: np.ndarray | None = None,
    pair_weights: np.ndarray | None = None,
) -> int:
    """Index of the member whose candidate best matches the pooled correlations.

    Minimises the squared Frobenius distance between each candidate's
    correlation matrix ``R = Z Z^T / T`` and the pooled one ``Q``, expanded so
    that only ``(T x T)`` Gram matrices are formed per member — never an
    ``(attrs x attrs)`` matrix each, which would not scale to wide data::

        ||R - Q||^2 = ||Z^T Z||^2 / T^2 - 2 <Z, Q Z> / T + ||Q||^2
    """
    n_attrs, n_cands, n_timesteps = z.shape
    if pair_weights is None:
        gram = z.transpose(1, 2, 0) @ z.transpose(1, 0, 2)
        own = (gram**2).sum(axis=(1, 2)) / n_timesteps**2
        cross = (z * (target @ z.reshape(n_attrs, -1)).reshape(z.shape)).sum(
            axis=(0, 2)
        ) / n_timesteps
        error = own - 2.0 * cross + (target**2).sum()
    else:
        error = np.empty(n_cands, dtype=float)
        step = 64
        for start in range(0, n_cands, step):
            block = z[:, start : start + step, :]
            corr = np.einsum("amt,bmt->mab", block, block) / n_timesteps
            diff_sq = (corr - target[None, :, :]) ** 2
            error[start : start + step] = (diff_sq * pair_weights[None, :, :]).sum(
                axis=(1, 2)
            )
    if extra_cost is not None:
        error = error + extra_cost
    return deterministic_argmin(error)


# Weight on a fitted real-course member's squared standardised mean offset from
# the cluster mean, preventing a single member's daily level offset from
# biasing ``price * generation`` sums across clusters.
_FITTED_MEAN_PENALTY = 0.5


def _fitted_mean_penalties(
    cluster_data: np.ndarray,
    z: np.ndarray,
    fitted_attributes: Sequence[int] | None,
    pair_weights: np.ndarray | None = None,
) -> np.ndarray | None:
    """Per-(attribute, member) penalty keeping fitted real courses near cluster mean."""
    if not fitted_attributes:
        return None
    n_attrs, n_cands, _ = cluster_data.shape
    pooled = cluster_data.reshape(n_attrs, -1)
    varying = np.ptp(pooled, axis=1) > 0
    penalties = np.zeros((n_attrs, n_cands))
    if pair_weights is None:
        n_varying = int(varying.sum())
        if n_varying < 2:
            return penalties
        for a in fitted_attributes:
            if varying[a]:
                penalties[a] = (
                    _FITTED_MEAN_PENALTY * (n_varying - 1) * (z[a].mean(axis=1) ** 2)
                )
    else:
        w_eff, _ = _active_pair_weights(pair_weights, varying)
        for a in fitted_attributes:
            deg = float(w_eff[a].sum())
            if varying[a] and deg > 0:
                penalties[a] = _FITTED_MEAN_PENALTY * deg * (z[a].mean(axis=1) ** 2)
    return penalties


def _best_member(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
    fixed_profiles: dict[int, np.ndarray] | None = None,
    fitted_attributes: Sequence[int] | None = None,
    selected_courses: dict[int, np.ndarray] | None = None,
    pair_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Order every attribute by the ranks of the best-fitting cluster member.

    Like ``medoid`` this borrows the timing of one real period, so values are
    paired the way they were in that period. The period is chosen for that
    purpose rather than for being central: every member is tried as the
    template, and the one whose resulting typical period comes closest to the
    cluster's pooled correlation matrix (over all members and time steps) is
    kept. See :func:`_member_candidates` for how the candidates are built.

    A single-attribute cluster has nothing to pair and is ordered like
    ``independent``; a one-member cluster is reproduced as that member.

    Attributes in ``fixed_profiles`` keep the given course; the member is then
    also chosen for how well the other attributes pair with those courses.
    """
    n_attrs, n_cands, _ = cluster_data.shape
    if n_attrs < 2:
        return _independent(cluster_data, means, repr_values, reference_attribute_idx)

    pooled = cluster_data.reshape(n_attrs, -1)
    varying = np.ptp(pooled, axis=1) > 0
    for a, prof in (fixed_profiles or {}).items():
        if np.ptp(prof) > 0:
            varying[a] = True
    w_eff: np.ndarray | None = None
    active: np.ndarray | None = None
    if pair_weights is not None:
        w_eff, active = _active_pair_weights(pair_weights, varying)
        if int(active.sum()) < 2:
            return _independent(
                cluster_data, means, repr_values, reference_attribute_idx
            )

    orders, z, target = _member_candidates(
        cluster_data, means, repr_values, fixed_profiles, fitted_attributes
    )
    if n_cands == 1:
        chosen = 0
    else:
        penalties = _fitted_mean_penalties(cluster_data, z, fitted_attributes, w_eff)
        extra = 2.0 * penalties.sum(axis=0) if penalties is not None else None
        chosen = _closest_member(z, target, extra, w_eff)
    if selected_courses is not None and fitted_attributes:
        for a in fitted_attributes:
            selected_courses[a] = cluster_data[a, chosen].copy()
    result = np.asarray(orders[:, chosen, :]).copy()
    if active is not None and pair_weights is not None and n_cands > 1:
        indep = _independent(cluster_data, means, repr_values, reference_attribute_idx)
        for a in range(n_attrs):
            if not active[a] and (pair_weights[a].sum() <= 0):
                result[a] = indep[a]
    return result


# Improvements smaller than this no longer count as one. It sits one decimal
# above the rounding used to break ties (see `tsam.algorithms.selection`), so a
# move is only taken when it is distinguishable from floating-point noise.
_MIN_IMPROVEMENT = 1e-9

# Dimensionless weights for `_balanced` pairwise time-step swap refinement,
# calibrated across multi-column energy and price series so correlation error,
# intra-period ramp ratio, and diurnal phase improve simultaneously.
_BALANCED_TIME_WEIGHT = 0.04
_BALANCED_RAMP_WEIGHT = 0.12


def _correlation(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
    fixed_profiles: dict[int, np.ndarray] | None = None,
    fitted_attributes: Sequence[int] | None = None,
    selected_courses: dict[int, np.ndarray] | None = None,
    pair_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Order each attribute by a real member's ranks, chosen jointly per attribute.

    ``best_member`` makes every attribute follow the same real period. One
    period can only match so many pairwise relations at once, and the more
    attributes there are, the less likely any single member fits them all.
    Here every attribute still follows the timing of a real member, but not
    necessarily the same one: starting from the best single member, the
    attribute-and-member change that brings the typical period's correlation
    matrix closest to the cluster's pooled one is applied, again and again,
    until no single change improves it. Each step strictly lowers the error, so
    the search ends, and it ends at or below the error of ``best_member``.

    Always taking the best available change (rather than sweeping the
    attributes in turn) makes the result independent of the column order.

    A single-attribute cluster has nothing to pair and is ordered like
    ``independent``; a one-member cluster is reproduced as that member.

    Attributes in ``fixed_profiles`` keep the given course. All their
    candidates are that one course, so no change of member ever improves them
    and the search leaves them alone, while every other attribute is fitted to
    them like to any other attribute.
    """
    n_attrs, n_cands, n_timesteps = cluster_data.shape
    if n_attrs < 2:
        return _independent(cluster_data, means, repr_values, reference_attribute_idx)

    pooled = cluster_data.reshape(n_attrs, -1)
    varying = np.ptp(pooled, axis=1) > 0
    for a, prof in (fixed_profiles or {}).items():
        if np.ptp(prof) > 0:
            varying[a] = True
    w_eff: np.ndarray | None = None
    active: np.ndarray | None = None
    if pair_weights is not None:
        w_eff, active = _active_pair_weights(pair_weights, varying)
        if int(active.sum()) < 2:
            return _independent(
                cluster_data, means, repr_values, reference_attribute_idx
            )

    orders, z, target = _member_candidates(
        cluster_data, means, repr_values, fixed_profiles, fitted_attributes
    )
    if n_cands == 1:
        if selected_courses is not None and fitted_attributes:
            for a in fitted_attributes:
                selected_courses[a] = cluster_data[a, 0].copy()
        return np.asarray(orders[:, 0, :])

    penalties = _fitted_mean_penalties(cluster_data, z, fitted_attributes, w_eff)
    extra = 2.0 * penalties.sum(axis=0) if penalties is not None else None
    attrs = np.arange(n_attrs)
    choice = np.full(n_attrs, _closest_member(z, target, extra, w_eff))
    current = z[attrs, choice, :].copy()

    # cost[a, n]: squared error of attribute a's correlations with all other
    # attributes if a followed member n and the others stayed as they are. The
    # total error changes by twice the change of this cost when a switches.
    cost = np.zeros((n_attrs, n_cands))
    for a in attrs:
        if active is not None and not active[a]:
            continue
        deviation = (z[a] @ current.T / n_timesteps - target[a]) ** 2
        if w_eff is not None:
            deviation *= w_eff[a][None, :]
        deviation[:, a] = 0.0
        cost[a] = deviation.sum(axis=1)
    if penalties is not None:
        cost += penalties

    # Far more moves than ever observed (a handful per attribute); the bound
    # only guards against cycling on accumulated rounding.
    for _ in range(50 * n_attrs):
        gain = cost[attrs, choice][:, None] - cost
        if active is not None:
            gain[~active] = -np.inf
        attr, member = divmod(deterministic_argmax(gain), n_cands)
        if gain[attr, member] <= _MIN_IMPROVEMENT:
            break
        # Only the terms that pair another attribute with `attr` change.
        replaced = current[attr].copy()
        current[attr] = z[attr, member]
        shift = (z @ current[attr] / n_timesteps - target[:, attr, None]) ** 2 - (
            z @ replaced / n_timesteps - target[:, attr, None]
        ) ** 2
        if w_eff is not None and active is not None:
            shift *= w_eff[:, attr, None]
            shift[~active] = 0.0
        shift[attr] = 0.0
        cost += shift
        choice[attr] = member

    if selected_courses is not None and fitted_attributes:
        for a in fitted_attributes:
            selected_courses[a] = cluster_data[a, choice[a]].copy()
    result = np.asarray(orders[attrs, choice, :]).copy()
    if active is not None and pair_weights is not None:
        indep = _independent(cluster_data, means, repr_values, reference_attribute_idx)
        for a in range(n_attrs):
            if not active[a] and (pair_weights[a].sum() <= 0):
                result[a] = indep[a]
    return result


def _balanced(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    reference_attribute_idx: int | None,
    fixed_profiles: dict[int, np.ndarray] | None = None,
    fitted_attributes: Sequence[int] | None = None,
    selected_courses: dict[int, np.ndarray] | None = None,
    pair_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Refine ``_correlation`` by deterministic 2-opt swaps for smoother trajectories.

    Raw member-rank templates (``best_member`` and ``correlation``) restrict
    each attribute to one of the discrete member rank orders in the cluster and
    score only zero-lag cross-correlation, which can inflate intra-period step
    changes (ramp rates) and survive poorly when adjacent time steps are later
    merged into segments.

    Starting from the ``_correlation`` permutation, this strategy performs
    deterministic steepest-descent pairwise swaps of time steps ``(t1, t2)``
    within individual attributes. Because ``repr_values`` is only permuted,
    every attribute's duration curve and integral remain completely unchanged,
    while the composite objective jointly reduces:

    1. Cross-attribute correlation distance to the pooled cluster target,
    2. Squared deviation from the attribute's cluster mean profile, and
    3. Relative deviation of the attribute's mean intra-period step ramp from
       the cluster members' real mean step ramp.

    Time steps where every member of the cluster holds the exact same value
    (such as night-time zero solar irradiance) remain pinned at that value.
    """
    n_attrs, n_cands, n_timesteps = cluster_data.shape
    if n_attrs < 2:
        return _independent(cluster_data, means, repr_values, reference_attribute_idx)
    if n_cands == 1 or n_timesteps < 2:
        return _correlation(
            cluster_data,
            means,
            repr_values,
            reference_attribute_idx,
            fixed_profiles,
            fitted_attributes,
            selected_courses,
            pair_weights,
        )

    chosen_fitted: dict[int, np.ndarray] = {}
    order = _correlation(
        cluster_data,
        means,
        repr_values,
        reference_attribute_idx,
        fixed_profiles,
        fitted_attributes,
        chosen_fitted,
        pair_weights,
    ).copy()
    if selected_courses is not None:
        selected_courses.update(chosen_fitted)
    fixed = {**(fixed_profiles or {}), **chosen_fitted}

    pooled = cluster_data.reshape(n_attrs, -1)
    varying = np.ptp(pooled, axis=1) > 0
    centre = pooled.mean(axis=1)
    scale = pooled.std(axis=1)
    for a in fixed:
        if not varying[a] and np.ptp(fixed[a]) > 0:
            f_std = float(np.std(fixed[a]))
            if f_std > 0:
                varying[a] = True
                centre[a] = float(np.mean(fixed[a]))
                scale[a] = f_std
    if int(varying.sum()) < 2:
        return order

    scale[~varying | (scale == 0)] = 1.0
    standardised = (pooled - centre[:, None]) / scale[:, None]
    target = standardised @ standardised.T / pooled.shape[1]

    pair_w = (
        np.ones((n_attrs, n_attrs))
        if pair_weights is None
        else np.array(pair_weights, dtype=float, copy=True)
    )
    np.fill_diagonal(pair_w, 0.0)
    pair_w[~varying, :] = 0.0
    pair_w[:, ~varying] = 0.0
    active_mask = pair_w.sum(axis=1) > 0
    n_active = int(active_mask.sum())
    if n_active < 2:
        return order
    mean_deg = float(pair_w.sum()) / n_active
    w_norm = pair_w / mean_deg if mean_deg > 0 else pair_w

    # Compute unrounded means from cluster_data so rescaling any column by a
    # tiny factor preserves exact floating-point invariance.
    z_means = (cluster_data.mean(axis=1) - centre[:, None]) / scale[:, None]
    z_members = (cluster_data - centre[:, None, None]) / scale[:, None, None]
    target_ramp = np.abs(np.diff(z_members, axis=2)).mean(axis=(1, 2))

    inv_order = np.empty_like(order)
    current = np.empty((n_attrs, n_timesteps))
    pinned_steps = np.zeros((n_attrs, n_timesteps), dtype=bool)
    for a in range(n_attrs):
        if a in fixed:
            current[a] = (fixed[a] - centre[a]) / scale[a]
            pinned_steps[a] = True
        else:
            raw_prof = np.empty(n_timesteps)
            raw_prof[order[a]] = repr_values[a]
            current[a] = (raw_prof - centre[a]) / scale[a]
            inv_order[a, order[a]] = np.arange(n_timesteps)
            span_a = float(np.ptp(pooled[a]))
            if span_a > 0:
                const_step = np.ptp(cluster_data[a], axis=0) == 0
                same_val = np.abs(raw_prof - cluster_data[a, 0]) <= 1e-12 * span_a
                pinned_steps[a] = const_step & same_val

    movable = [
        a
        for a in range(n_attrs)
        if a not in fixed
        and varying[a]
        and active_mask[a]
        and np.ptp(repr_values[a]) > 0
        and int((~pinned_steps[a]).sum()) >= 2
    ]
    if not movable:
        return order

    tri_i, tri_j = np.triu_indices(n_timesteps, k=1)
    adj_diag = np.arange(n_timesteps - 1)
    edge_mat = np.empty((n_timesteps, n_timesteps), dtype=float)
    inv_tm1 = 1.0 / (n_timesteps - 1)

    allowed_pairs = {
        a: (~pinned_steps[a, tri_i]) & (~pinned_steps[a, tri_j]) for a in movable
    }
    active_movable = [a for a in movable if allowed_pairs[a].any()]
    if not active_movable:
        return order

    w_rows: dict[int, np.ndarray] = {}
    for a in active_movable:
        wr = 2.0 * w_norm[a].copy()
        wr[a] = 0.0
        w_rows[a] = wr

    inv_t = 1.0 / n_timesteps
    inv_t2 = 1.0 / (n_timesteps**2)
    two_inv_t = 2.0 * inv_t

    two_delta_inv_t: dict[int, np.ndarray] = {}
    delta_sq_inv_t2: dict[int, np.ndarray] = {}
    static_d: dict[int, np.ndarray] = {}
    zm_time_coeff = {
        a: _BALANCED_TIME_WEIGHT * two_inv_t * (z_means[a, tri_j] - z_means[a, tri_i])
        for a in active_movable
    }

    def _refresh_attr_cache(a: int) -> None:
        za = current[a]
        delta_a = za[tri_j] - za[tri_i]
        two_delta_inv_t[a] = two_inv_t * delta_a
        delta_sq_inv_t2[a] = (delta_a * delta_a) * inv_t2
        d_time = delta_a * zm_time_coeff[a]
        r_star = float(target_ramp[a])
        if r_star > 1e-12:
            cur_edges = np.abs(np.diff(za))
            cur_ramp = float(cur_edges.sum()) * inv_tm1
            edge_mat.fill(0.0)
            # i > 0: |za[j] - za[i - 1]| - cur_edges[i - 1]
            edge_mat[1:, :] += np.abs(za[None, :] - za[:-1, None]) - cur_edges[:, None]
            # j < T - 1: |za[j + 1] - za[i]| - cur_edges[j]
            edge_mat[:, :-1] += np.abs(za[None, 1:] - za[:, None]) - cur_edges[None, :]
            # Non-adjacent (j != i + 1): |za[i + 1] - za[j]| - cur_edges[i] + |za[i] - za[j - 1]| - cur_edges[j - 1]
            na_i = np.abs(za[1:, None] - za[None, :]) - cur_edges[:, None]
            na_j = np.abs(za[:, None] - za[None, :-1]) - cur_edges[None, :]
            edge_mat[:-1, :] += na_i
            edge_mat[:, 1:] += na_j
            # Undo the non-adjacent terms on the superdiagonal (j == i + 1)
            edge_mat[adj_diag, adj_diag + 1] -= (
                na_i[adj_diag, adj_diag + 1] + na_j[adj_diag, adj_diag]
            )
            d_edge_sum = edge_mat[tri_i, tri_j]
            new_ramp = cur_ramp + d_edge_sum * inv_tm1
            inv_r_star = 1.0 / r_star
            d_ramp = _BALANCED_RAMP_WEIGHT * (
                ((new_ramp - r_star) * inv_r_star) ** 2
                - ((cur_ramp - r_star) * inv_r_star) ** 2
            )
            static_d[a] = d_time + d_ramp
        else:
            static_d[a] = d_time

    gram_by_a: dict[int, np.ndarray] = {}
    gram_pair_by_a: dict[int, np.ndarray] = {}
    touched_mask_cache: dict[tuple[int, int], np.ndarray] = {}

    for a in active_movable:
        _refresh_attr_cache(a)
        g_mat = (current.T * w_rows[a]) @ current
        gram_by_a[a] = g_mat
        s_diag = np.diag(g_mat)
        gram_pair_by_a[a] = s_diag[tri_i] + s_diag[tri_j] - 2.0 * g_mat[tri_i, tri_j]

    corr_cur = (current @ current.T) * inv_t

    for _ in range(25 * len(movable) * n_timesteps):
        best_gain = _MIN_IMPROVEMENT
        best_tie: tuple[int, int, float, float] | None = None
        best_move: tuple[int, int, int] | None = None

        for a in active_movable:
            valid = allowed_pairs[a]
            za = current[a]
            u = (w_rows[a] * (corr_cur[a] - target[a])) @ current
            d_corr = (
                two_delta_inv_t[a] * (u[tri_i] - u[tri_j])
                + delta_sq_inv_t2[a] * gram_pair_by_a[a]
            )
            gain_vec = -(d_corr + static_d[a])
            gain_vec[~valid] = -np.inf
            idx = deterministic_argmax(gain_vec)
            g_raw = float(gain_vec[idx])
            if not np.isfinite(g_raw):
                continue
            g_val = round(g_raw, 10)
            if g_val <= _MIN_IMPROVEMENT:
                continue
            t1, t2 = int(tri_i[idx]), int(tri_j[idx])
            tie_key = (
                t1,
                t2,
                round(float(za[t1]), 10),
                round(float(za[t2]), 10),
            )
            if g_val > best_gain or (
                g_val == best_gain and (best_tie is None or tie_key < best_tie)
            ):
                best_gain = g_val
                best_tie = tie_key
                best_move = (a, t1, t2)

        if best_move is None:
            break
        a_mv, t1, t2 = best_move
        z_old_mv = current[a_mv].copy()
        current[a_mv, t1], current[a_mv, t2] = current[a_mv, t2], current[a_mv, t1]
        z_new_mv = current[a_mv]
        r1, r2 = inv_order[a_mv, t1], inv_order[a_mv, t2]
        order[a_mv, r1], order[a_mv, r2] = t2, t1
        inv_order[a_mv, t1], inv_order[a_mv, t2] = r2, r1

        # Refresh single moved attribute's self-terms and correlation row/col
        _refresh_attr_cache(a_mv)
        new_corr_row = (current @ z_new_mv) * inv_t
        corr_cur[a_mv, :] = new_corr_row
        corr_cur[:, a_mv] = new_corr_row

        # Incrementally update gram_by_a & gram_pair_by_a for attributes weighted with a_mv
        pair_key = (t1, t2) if t1 < t2 else (t2, t1)
        touched = touched_mask_cache.get(pair_key)
        if touched is None:
            touched = (tri_i == t1) | (tri_i == t2) | (tri_j == t1) | (tri_j == t2)
            touched_mask_cache[pair_key] = touched
        ti_sub = tri_i[touched]
        tj_sub = tri_j[touched]

        dv1 = z_new_mv[t1] - z_old_mv[t1]  # == z_old_mv[t2] - z_old_mv[t1]
        for a in active_movable:
            if a == a_mv:
                continue
            w = float(w_rows[a][a_mv])
            if w == 0.0:
                continue
            g_mat = gram_by_a[a]
            # Rank-2 update restricted to rows/cols (t1, t2)
            delta_r1 = w * dv1 * z_new_mv
            delta_r2 = -w * dv1 * z_new_mv
            g_mat[t1, :] += delta_r1
            g_mat[t2, :] += delta_r2
            g_mat[:, t1] += delta_r1
            g_mat[:, t2] += delta_r2
            # Fix the 2x2 intersection (t1, t2) exact values:
            g_mat[t1, t1] += (
                w * (z_new_mv[t1] ** 2 - z_old_mv[t1] ** 2) - 2.0 * delta_r1[t1]
            )
            g_mat[t2, t2] += (
                w * (z_new_mv[t2] ** 2 - z_old_mv[t2] ** 2) - 2.0 * delta_r2[t2]
            )
            cross_change = w * (
                z_new_mv[t1] * z_new_mv[t2] - z_old_mv[t1] * z_old_mv[t2]
            )
            g_mat[t1, t2] += cross_change - delta_r1[t2] - delta_r2[t1]
            g_mat[t2, t1] = g_mat[t1, t2]
            gram_pair_by_a[a][touched] = (
                g_mat[ti_sub, ti_sub]
                + g_mat[tj_sub, tj_sub]
                - 2.0 * g_mat[ti_sub, tj_sub]
            )

    return order


_Strategy = Callable[[np.ndarray, np.ndarray, np.ndarray, int | None], np.ndarray]

_STRATEGIES: dict[str, _Strategy] = {
    "independent": _independent,
    "reference": _reference,
    "medoid": _medoid,
    "consensus": _consensus,
    "assignment": _assignment,
    "best_member": _best_member,
    "correlation": _correlation,
    "balanced": _balanced,
}

#: The ordering strategies supported by the distribution representation.
CONCURRENCY_METHODS: tuple[str, ...] = tuple(_STRATEGIES)

# Strategies that fit the pairing of attributes and can therefore take
# attributes with a given course into account. The others order every
# attribute from its own or a shared template and have no use for them.
_FIT_STRATEGIES: dict[str, Callable[..., np.ndarray]] = {
    "best_member": _best_member,
    "correlation": _correlation,
    "balanced": _balanced,
}


def compute_ordering(
    cluster_data: np.ndarray,
    means: np.ndarray,
    repr_values: np.ndarray,
    method: str | None,
    reference_attribute_idx: int | None,
    fixed_profiles: dict[int, np.ndarray] | None = None,
    fitted_attributes: Sequence[int] | None = None,
    selected_courses: dict[int, np.ndarray] | None = None,
    pair_weights: np.ndarray | None = None,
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
        fixed_profiles: Course per attribute index, shape ``(n_timesteps,)``,
            for attributes whose typical period is given rather than built
            from a duration curve. ``"best_member"`` and ``"correlation"`` order
            the other attributes to pair well with these courses too; the other
            strategies ignore them. The order returned for such an attribute
            is not used by the caller.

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
    if (
        fixed_profiles or fitted_attributes or pair_weights is not None
    ) and method in _FIT_STRATEGIES:
        return _FIT_STRATEGIES[method](
            cluster_data,
            means,
            repr_values,
            reference_attribute_idx,
            fixed_profiles,
            fitted_attributes,
            selected_courses,
            pair_weights,
        )
    return strategy(cluster_data, means, repr_values, reference_attribute_idx)
