"""Exact baselines for typed tree reconstruction and the rooted PCST relaxation."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def _solve(edges, costs, n, slot_counts=None):
    # Binary variables select edges. Continuous depth variables exclude directed cycles.
    m = len(edges)
    parents, children = np.asarray(edges, dtype=int).reshape(-1, 2).T
    constraints, lower, upper = [], [], []

    def constrain(row, lo, hi):
        constraints.append(row)
        lower.append(lo)
        upper.append(hi)

    for v in range(n):
        incoming, outgoing = children == v, parents == v
        if v:
            row = np.zeros(m + n)
            row[:m] = incoming
            constrain(row, 0, 1)
        if slot_counts is None:
            if v:
                row = np.zeros(m + n)
                row[:m] = outgoing.astype(float) - (n - 1) * incoming
                constrain(row, -np.inf, 0)
        else:
            for count, eligible in slot_counts[v]:
                row = np.zeros(m + n)
                row[:m] = (outgoing & eligible).astype(float) - (count * incoming if v else 0)
                rhs = 0 if v else count
                constrain(row, rhs, rhs)

    for k, (i, j) in enumerate(edges):
        if j < n:
            row = np.zeros(m + n)
            row[k], row[m + i], row[m + j] = n, 1, -1
            constrain(row, -np.inf, n - 1)

    result = milp(
        np.r_[costs, np.zeros(n)],
        integrality=np.r_[np.ones(m), np.zeros(n)],
        bounds=Bounds(0, np.r_[np.ones(m), 0, np.full(n - 1, n - 1)]),
        constraints=LinearConstraint(np.asarray(constraints).reshape(-1, m + n), lower, upper),
        options={'mip_rel_gap': 0},
    )
    if result.status != 0:
        raise ValueError(f'Exact tree optimization failed: {result.message}')
    return result.x[:m] > 0.5


def typed_tree(P, ins, types):
    """Maximize Bernoulli log likelihood over admissible adjacency matrices."""
    n = len(ins)
    edges = [(i, j + 1) for i in range(n) for j, t in enumerate(types) if i != j + 1 and t in ins[i]]
    rows, cols = np.asarray(edges, dtype=int).reshape(-1, 2).T
    cols = cols - 1
    p = np.clip(P[rows, cols], 1e-9, 1 - 1e-9)
    slots = [[(args.count(t), np.array([types[j] is t for j in cols], dtype=bool))
              for t in dict.fromkeys(args)] for args in ins]
    chosen = _solve(edges, np.log1p(-p) - np.log(p), n, slots)
    A = np.zeros(P.shape, int)
    A[rows[chosen], cols[chosen]] = 1
    return A


def rooted_pcst(P, n, prize, eps):
    """Solve the same symmetrized PCST objective used by the approximate stage."""
    weights = (P[:, :n] + P[:, :n].T) / 2
    np.fill_diagonal(weights, 0)
    rows, cols = np.where(weights[:, 1:] > eps)
    cols = cols + 1
    edges = list(zip(rows, cols))
    if not edges:
        return np.empty((0, 2), dtype=int)
    # Each non-root vertex in the tree contributes its prize through its unique incoming edge.
    chosen = _solve(edges, 1 - weights[rows, cols] + eps - prize, n)
    return np.column_stack((rows[chosen], cols[chosen]))
