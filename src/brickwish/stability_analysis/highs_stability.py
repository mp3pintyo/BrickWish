"""
Physics-based stability analysis solved with the open-source HiGHS LP solver (bundled with SciPy).

This is a licence-free re-implementation of ``stability_analysis.stability_score`` (which uses Gurobi).
It builds exactly the same force/torque model, but as a linear program:

* The Gurobi model contains the complementarity constraints ``n * f == 0`` (a knob contact is either pressed
  or pulled, not both), plus ``abs`` and ``max`` terms. Each pair ``(f, n)`` only ever enters the equilibrium
  equations through ``f - n`` (same lever arm), while the objective penalises ``f`` (``beta * sum f`` and
  ``alpha * max f``). Lowering both ``f`` and ``n`` by ``min(f, n)`` therefore keeps equilibrium and strictly
  lowers the objective, so every optimum already satisfies the complementarity constraints: they can be dropped.
* ``abs`` (minimised) becomes ``e_pos - e_neg`` with ``e_pos, e_neg >= 0``; ``max`` (minimised) becomes
  ``m >= f_k`` for all ``k``.

The result is an LP that HiGHS solves exactly and quickly, with the same optimum as the Gurobi model.
Forces are internally expressed in millinewtons for better numerical conditioning; this scales every objective
term by the same factor, so the optimal solution is unchanged.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .stability_analysis import StabilityConfig

_FORCE_SCALE = 1000.0  # N -> mN

# Diagnostics of the last solve (for tests): largest min(f, n) over all knob contact pairs.
# 0 means the LP optimum satisfies the complementarity constraints of the original (Gurobi) model, i.e. it is
# also an optimum of that model.
last_solve_info: dict = {}

# Knob contact points (dx, dy) offsets relative to the voxel centre, in brick units.
# 4-point connection: the upper brick is 1xN. 3-point connection: the upper brick is 2xN.
_FOUR_PT_OFFSETS = ((0.0, -0.25), (-0.25, 0.0), (0.0, 0.25), (0.25, 0.0))
_THREE_PT_OFFSETS = ((0.125, -0.125), (-0.25, 0.0), (0.125, 0.125))


class _LPBuilder:
    def __init__(self):
        self.n_vars = 0
        self.rows, self.cols, self.vals = [], [], []  # equality constraints, row = brick*5 + eq
        self.ub_rows, self.ub_cols, self.ub_vals = [], [], []
        self.n_ub = 0
        self.cost = []

    def new_vars(self, n: int, cost: float = 0.0) -> range:
        start = self.n_vars
        self.n_vars += n
        self.cost.extend([cost] * n)
        return range(start, start + n)

    def add(self, row: int, var: int, coeff: float):
        if coeff != 0.0:
            self.rows.append(row)
            self.cols.append(var)
            self.vals.append(coeff)

    def add_ub(self, terms: list[tuple[int, float]]):
        for var, coeff in terms:
            self.ub_rows.append(self.n_ub)
            self.ub_cols.append(var)
            self.ub_vals.append(coeff)
        self.n_ub += 1


def stability_score_highs(brick_structure: dict, brick_library: dict, cfg: StabilityConfig = StabilityConfig(),
                          supports: dict[int, list[tuple[float, float]]] | None = None):
    """
    Drop-in replacement for ``stability_score`` (Gurobi). Same inputs, same outputs:
    ``(analysis_score, num_vars, num_constr, total_t, solve_t)``, where ``analysis_score`` is a voxel grid with
    1 for unstable bricks, ``max_pull_force / T`` in [0, 1) for stable bricks and 0 for empty voxels.

    ``supports``: the structure does not lie on the ground but stands on wheels: brick number (counted from 0) -> points
    (x, y) in studs, where the ground pushes that brick up. The pin of the wheel carries the moment of that push.
    """
    t_start = time.time()
    world_dim = tuple(cfg.world_dimension)
    g = cfg.g
    T = cfg.T / 1000 * g * _FORCE_SCALE  # friction capacity of one knob contact
    H = cfg.brick_unit_height
    L = cfg.brick_unit_length
    alpha, beta = cfg.alpha, cfg.beta

    # Parse bricks
    bricks = []
    for key in sorted(brick_structure.keys(), key=lambda k: int(k)):
        b = brick_structure[key]
        brick_id = str(b['brick_id'])
        if brick_id in ('0', '1', '13'):
            continue
        lib = brick_library[brick_id]
        if b['ori'] == 0:
            h, w = lib['height'], lib['width']
        else:
            h, w = lib['width'], lib['height']
        bricks.append(dict(x=b['x'], y=b['y'], z=b['z'], h=h, w=w,
                           weight=lib['mass'] * g * _FORCE_SCALE,
                           four_pt=1 if min(h, w) < 2 else 0))
    n_bricks = len(bricks)
    analysis_score = np.zeros(world_dim)
    if n_bricks == 0:
        return analysis_score, 0, 0, time.time() - t_start, 0.0

    # Voxel -> brick index (-1 = empty)
    owner = -np.ones(world_dim, dtype=np.int64)
    for bi, b in enumerate(bricks):
        owner[b['x']:b['x'] + b['h'], b['y']:b['y'] + b['w'], b['z']] = bi

    lp = _LPBuilder()
    FX, FY, FZ, T1, T2 = range(5)

    def row(bi, eq):
        return bi * 5 + eq

    def centre(bi):
        b = bricks[bi]
        return b['x'] + (b['h'] - 1) / 2, b['y'] + (b['w'] - 1) / 2

    f_down_vars = [[] for _ in range(n_bricks)]  # pull forces acting on each brick from below
    fn_pairs = []

    # ---- Horizontal contacts between side-adjacent voxels of different bricks (same layer) ----
    # Gurobi: external_x_neg(i,j) == external_x_pos(i+1,j): one shared variable v >= 0 pushing the bricks apart.
    for axis in (0, 1):
        a = owner[:-1, :, :] if axis == 0 else owner[:, :-1, :]
        b_ = owner[1:, :, :] if axis == 0 else owner[:, 1:, :]
        mask = (a >= 0) & (b_ >= 0) & (a != b_)
        for lo, hi in zip(a[mask], b_[mask]):
            (v,) = lp.new_vars(1)
            if axis == 0:
                # lower-x brick: external_x_neg -> sum_x_neg, torque2_pos += H/2 v
                lp.add(row(lo, FX), v, -1.0)
                lp.add(row(lo, T2), v, H / 2)
                # higher-x brick: external_x_pos -> sum_x_pos, torque2_neg += H/2 v
                lp.add(row(hi, FX), v, 1.0)
                lp.add(row(hi, T2), v, -H / 2)
            else:
                # lower-y brick: external_y_neg -> sum_y_neg, torque1_neg += H/2 v
                lp.add(row(lo, FY), v, -1.0)
                lp.add(row(lo, T1), v, -H / 2)
                # higher-y brick: external_y_pos -> sum_y_pos, torque1_pos += H/2 v
                lp.add(row(hi, FY), v, 1.0)
                lp.add(row(hi, T1), v, H / 2)

    # ---- Vertical knob contacts (brick on brick, or brick on ground) ----
    def add_vertical_contact(lower, upper, i, j):
        """lower is a brick index or None (ground). (i, j) is the voxel column of the contact."""
        # Horizontal knob presses A=top_x_pos(lower)=bottom_x_neg(upper), B=top_x_neg=bottom_x_pos,
        # C=top_y_pos=bottom_y_neg, D=top_y_neg=bottom_y_pos
        A, B, C, D = lp.new_vars(4)
        offsets = _FOUR_PT_OFFSETS if bricks[upper]['four_pt'] else _THREE_PT_OFFSETS
        Fs = lp.new_vars(len(offsets), cost=beta)  # pull (f_down of upper / f_up of lower)
        Ns = lp.new_vars(len(offsets))  # press (n_up of upper / n_down of lower)

        # Upper brick: bottom forces
        cx, cy = centre(upper)
        lp.add(row(upper, FX), B, 1.0); lp.add(row(upper, FX), A, -1.0)
        lp.add(row(upper, FY), D, 1.0); lp.add(row(upper, FY), C, -1.0)
        lp.add(row(upper, T1), D, H / 2); lp.add(row(upper, T1), C, -H / 2)
        lp.add(row(upper, T2), A, H / 2); lp.add(row(upper, T2), B, -H / 2)
        for (dx, dy), F, N in zip(offsets, Fs, Ns):
            lp.add(row(upper, FZ), N, 1.0); lp.add(row(upper, FZ), F, -1.0)
            c1 = (j - cy + dy) * L
            c2 = -(i - cx + dx) * L
            lp.add(row(upper, T1), N, c1); lp.add(row(upper, T1), F, -c1)
            lp.add(row(upper, T2), N, c2); lp.add(row(upper, T2), F, -c2)
            f_down_vars[upper].append(F)
            fn_pairs.append((F, N))

        if lower is None:
            return
        # Lower brick: top forces (equal and opposite)
        cx, cy = centre(lower)
        lp.add(row(lower, FX), A, 1.0); lp.add(row(lower, FX), B, -1.0)
        lp.add(row(lower, FY), C, 1.0); lp.add(row(lower, FY), D, -1.0)
        lp.add(row(lower, T1), D, H / 2); lp.add(row(lower, T1), C, -H / 2)
        lp.add(row(lower, T2), A, H / 2); lp.add(row(lower, T2), B, -H / 2)
        for (dx, dy), F, N in zip(offsets, Fs, Ns):
            lp.add(row(lower, FZ), F, 1.0); lp.add(row(lower, FZ), N, -1.0)
            c1 = (j - cy + dy) * L
            c2 = -(i - cx + dx) * L
            lp.add(row(lower, T1), F, c1); lp.add(row(lower, T1), N, -c1)
            lp.add(row(lower, T2), F, c2); lp.add(row(lower, T2), N, -c2)

    for bi, b in enumerate(bricks):
        k = b['z']
        for i in range(b['x'], b['x'] + b['h']):
            for j in range(b['y'], b['y'] + b['w']):
                if k == 0:
                    if supports is None:
                        add_vertical_contact(None, bi, i, j)
                elif owner[i, j, k - 1] >= 0:
                    add_vertical_contact(int(owner[i, j, k - 1]), bi, i, j)

    for bi, points in (supports or {}).items():
        cx, cy = centre(bi)
        for px, py in points:  # voxel i is centred on i, its edges are at i and i + 1 studs
            (N,) = lp.new_vars(1)
            lp.add(row(bi, FZ), N, 1.0)
            lp.add(row(bi, T1), N, (py - 0.5 - cy) * L)
            lp.add(row(bi, T2), N, -(px - 0.5 - cx) * L)

    # ---- Residuals: expr - e_pos + e_neg = rhs (weight), |residual| = e_pos + e_neg ----
    rhs = np.zeros(n_bricks * 5)
    e_pos = lp.new_vars(n_bricks * 5, cost=1.0)
    e_neg = lp.new_vars(n_bricks * 5, cost=1.0)
    for r in range(n_bricks * 5):
        lp.add(r, e_pos[r], -1.0)
        lp.add(r, e_neg[r], 1.0)
    for bi, b in enumerate(bricks):
        rhs[row(bi, FZ)] = b['weight']  # sum_z_pos - sum_z_neg - weight = residual
        # Weight torques sum to zero over a symmetric brick footprint, so they add nothing to T1/T2.

    # ---- max pull force per brick: m_b >= F ----
    m_vars = {}
    for bi in range(n_bricks):
        if f_down_vars[bi]:
            (m,) = lp.new_vars(1, cost=alpha)
            m_vars[bi] = m
            for F in f_down_vars[bi]:
                lp.add_ub([(F, 1.0), (m, -1.0)])

    A_eq = sp.csr_matrix((lp.vals, (lp.rows, lp.cols)), shape=(n_bricks * 5, lp.n_vars))
    A_ub = sp.csr_matrix((lp.ub_vals, (lp.ub_rows, lp.ub_cols)), shape=(lp.n_ub, lp.n_vars)) if lp.n_ub else None
    b_ub = np.zeros(lp.n_ub) if lp.n_ub else None

    t_solve_start = time.time()
    res = linprog(np.asarray(lp.cost), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=rhs, bounds=(0, None),
                  method='highs')
    t_end = time.time()
    num_vars, num_constr = lp.n_vars, n_bricks * 5 + lp.n_ub
    if res.status != 0:
        print('Stability LP did not solve successfully:', res.message)
        return np.ones(world_dim), num_vars, num_constr, t_end - t_start, t_end - t_solve_start

    x = res.x
    if fn_pairs:
        fn = np.asarray(fn_pairs)
        last_solve_info['max_complementarity'] = float(np.minimum(x[fn[:, 0]], x[fn[:, 1]]).max())
    last_solve_info['objective'] = float(res.fun)
    residual = (x[list(e_pos)] + x[list(e_neg)]).reshape(n_bricks, 5)
    # Residuals are in mN / mN*m. A genuinely unbalanced brick has residuals of the order of its weight (>= 4 mN).
    residual_tol = 1e-6
    for bi, b in enumerate(bricks):
        max_f = max((x[F] for F in f_down_vars[bi]), default=0.0)
        min_c = T - max_f
        sl = (slice(b['x'], b['x'] + b['h']), slice(b['y'], b['y'] + b['w']), b['z'])
        if residual[bi].max() > residual_tol or min_c <= 0:
            analysis_score[sl] = 1.0
        else:
            analysis_score[sl] = 1 - min_c / T
    return analysis_score, num_vars, num_constr, t_end - t_start, t_end - t_solve_start
