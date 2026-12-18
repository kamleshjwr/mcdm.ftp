#!/usr/bin/env python3
"""
MCDM-based framework for selecting solution methods for transportation
problems under fuzzy cost uncertainty.

Authors of the paper: Kamlesh Kumar, Alka Sharma, Omprakash Sikhwal

Usage
-----
  python mcdm_ftp.py                 full experiment (320 + 40 instances)
  python mcdm_ftp.py --quick         small trial run (2 replicates, 20 scenarios)
  python mcdm_ftp.py --check-paper   recompute weights and rankings from the
                                     decision matrix printed in the paper
Options: --jobs N (parallel processes), --out DIR, --seed S

Section, table and equation numbers refer to the paper. Settings that the
paper does not specify are marked "ASSUMPTION".
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded timing (Section 4.4)

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack

# ---------------------------------------------------------------- settings
SIZES = (5, 10, 20, 40)
SPREADS = (0.10, 0.20, 0.30, 0.40)
REPLICATES = 20
SCENARIOS = 150
SEED = 2026                                 # ASSUMPTION: seed not in the paper

METHODS = {
    "A1": "NWCM", "A2": "LCM", "A3": "VAM", "A4": "RAM",
    "A5": "Classical (modal)", "A6": "Centroid", "A7": "Signed distance",
    "A8": "GMIR", "A9": "Pessimistic (a3)", "A10": "FLP (Lai-Hwang)",
    "A11": "PSO",
}
CODES = list(METHODS)
CRITERIA = ["C1", "C2", "C3", "C4", "C5"]
REDUCED = ["A3", "A5", "A6", "A7", "A8", "A9", "A11"]

AHP_MATRIX = np.array([                     # Table 3
    [1,   2,   5, 3,   4],
    [1/2, 1,   4, 2,   3],
    [1/5, 1/4, 1, 1/2, 1/2],
    [1/3, 1/2, 2, 1,   2],
    [1/4, 1/3, 2, 1/2, 1]])

PAPER_MATRIX = pd.DataFrame([               # Table 5, as published
    [182.928, 197.046, 0.074, 0.079, 224.443],
    [19.093, 23.988, 0.146, 0.906, 11.037],
    [8.868, 12.021, 0.966, 0.911, 8.741],
    [17.444, 21.824, 0.549, 1.440, 17.103],
    [1.204, 3.199, 7.016, 0.828, 0.885],
    [0.919, 2.693, 7.041, 0.631, 0.613],
    [0.937, 2.752, 7.177, 0.643, 0.599],
    [0.989, 2.841, 6.944, 0.678, 0.668],
    [1.436, 3.412, 6.996, 0.921, 0.815],
    [138.009, 150.554, 20.821, 1.808, 185.321],
    [6.937, 9.584, 130.435, 0.630, 11.859]], index=CODES, columns=CRITERIA)


# ------------------------------------------------ ranking functions (2)-(5)
RANKING = {
    "centroid": lambda a, b, c: (a + b + c) / 3,
    "signed":   lambda a, b, c: (a + 2*b + c) / 4,
    "gmir":     lambda a, b, c: (a + 4*b + c) / 6,
    "modal":    lambda a, b, c: b,
    "upper":    lambda a, b, c: c,
}


# --------------------------------------------- instance generator (Sec. 4.2)
def generate_instance(n, sigma, rng, independent=False):
    """Balanced n x n problem with triangular fuzzy costs (a1, a2, a3)."""
    supply = rng.integers(20, 101, n)
    # ASSUMPTION: equal multinomial probabilities
    demand = 5 + rng.multinomial(supply.sum() - 5*n, np.full(n, 1/n))
    a2 = rng.uniform(10, 100, (n, n))
    u = rng.uniform(0.2, 1.0, (n, n))
    v = rng.uniform(0.2, 1.0, (n, n))
    w = rng.uniform(0.5, 2.5, (n, n))
    # ASSUMPTION (Section 5.8): independent spreads are scaled by the mean
    # modal cost, 55, and the lower bound is kept at 1 or more.
    scale = 55.0 if independent else a2
    a1 = a2 - sigma*scale*u
    a3 = a2 + sigma*scale*v*w               # equation (9)
    if independent:
        a1 = np.maximum(a1, 1.0)
    return supply.astype(float), demand.astype(float), (a1, a2, a3)


# ------------------------------------------------ IBFS heuristics (A1-A4)
def nwcm(cost, supply, demand):
    s, d = supply.copy(), demand.copy()
    x = np.zeros_like(cost)
    i = j = 0
    while i < len(s) and j < len(d):
        q = min(s[i], d[j])
        x[i, j] = q
        s[i] -= q
        d[j] -= q
        if s[i] <= 0:
            i += 1
        else:
            j += 1
    return x


def lcm(cost, supply, demand):
    s, d = supply.copy(), demand.copy()
    x = np.zeros_like(cost)
    n = cost.shape[1]
    for k in np.argsort(cost, axis=None, kind="stable").tolist():
        i, j = divmod(k, n)
        if s[i] > 0 and d[j] > 0:
            q = min(s[i], d[j])
            x[i, j] = q
            s[i] -= q
            d[j] -= q
    return x


def vam(cost, supply, demand):
    s, d = supply.copy(), demand.copy()
    c = cost.copy()
    x = np.zeros_like(cost)
    m, n = c.shape
    rows, cols = m, n
    while rows and cols:
        if rows == 1 or cols == 1:          # only one line left: fill it
            for k in np.argsort(c, axis=None).tolist():
                i, j = divmod(k, n)
                if s[i] > 0 and d[j] > 0:
                    q = min(s[i], d[j])
                    x[i, j] += q
                    s[i] -= q
                    d[j] -= q
            break
        r2 = np.partition(c, 1, axis=1)[:, :2]
        c2 = np.partition(c, 1, axis=0)[:2]
        with np.errstate(invalid="ignore"):
            pr = np.where(s > 0, r2[:, 1] - r2[:, 0], -1.0)
            pc = np.where(d > 0, c2[1] - c2[0], -1.0)
        i, j = int(pr.argmax()), int(pc.argmax())
        if pr[i] >= pc[j]:
            j = int(c[i].argmin())
        else:
            i = int(c[:, j].argmin())
        q = min(s[i], d[j])
        x[i, j] += q
        s[i] -= q
        d[j] -= q
        if s[i] <= 0:
            c[i, :] = np.inf
            rows -= 1
        if d[j] <= 0:
            c[:, j] = np.inf
            cols -= 1
    return x


def ram(cost, supply, demand):
    s, d = supply.copy(), demand.copy()
    x = np.zeros_like(cost)
    rows, cols = np.arange(len(s)), np.arange(len(d))
    while len(rows) and len(cols):
        c = cost[np.ix_(rows, cols)]
        delta = c - c.max(1)[:, None] - c.max(0)
        a, b = divmod(int(delta.argmin()), len(cols))
        i, j = rows[a], cols[b]
        q = min(s[i], d[j])
        x[i, j] = q
        s[i] -= q
        d[j] -= q
        if s[i] <= 0:
            rows = np.delete(rows, a)
        if d[j] <= 0:
            cols = np.delete(cols, b)
    return x


# ---------------------------------------------------- MODI optimality phase
def _complete_basis(x, cost):
    """Add zero allocations until the basis is a spanning tree (degeneracy)."""
    m, n = x.shape
    parent = list(range(m + n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj = [set() for _ in range(m + n)]
    count = 0

    def add(i, j):
        nonlocal count
        a, b = find(i), find(m + j)
        if a == b:
            return False
        parent[a] = b
        adj[i].add(m + j)
        adj[m + j].add(i)
        count += 1
        return True

    for i, j in zip(*(v.tolist() for v in np.nonzero(x > 0))):
        if not add(i, j):
            raise ValueError("starting solution is not basic")
    if count < m + n - 1:
        for k in np.argsort(cost, axis=None).tolist():
            add(*divmod(k, n))
            if count == m + n - 1:
                break
    return adj


def modi(cost, x, tol=1e-9, max_iter=100000):
    """Improve a basic feasible solution x to optimality."""
    m, n = cost.shape
    x = x.copy()
    adj = _complete_basis(x, cost)
    c = cost.tolist()
    for it in range(max_iter):
        # potentials u_i + v_j = c_ij on the basis tree
        pot = [0.0]*(m + n)
        par = [-1]*(m + n)
        depth = [0]*(m + n)
        stack = [0]
        while stack:
            a = stack.pop()
            for b in adj[a]:
                if b != par[a]:
                    par[b] = a
                    depth[b] = depth[a] + 1
                    pot[b] = (c[a][b - m] if a < m else c[b][a - m]) - pot[a]
                    stack.append(b)
        p = np.array(pot)
        red = cost - p[:m, None] - p[m:]
        if it < 20*(m + n):
            k = int(red.argmin())           # most negative opportunity cost
            if red.flat[k] >= -tol:
                return x
        else:                               # Bland-type rule against cycling
            neg = np.flatnonzero(red < -tol)
            if not len(neg):
                return x
            k = int(neg[0])
        i, j = divmod(k, n)
        # closed loop = entering cell + tree path from column j to row i
        a, b = m + j, i
        left, right = [a], [b]
        while a != b:
            if depth[a] >= depth[b]:
                a = par[a]
                left.append(a)
            else:
                b = par[b]
                right.append(b)
        path = left + right[-2::-1]
        cells = [(q, r - m) if q < m else (r, q - m)
                 for q, r in zip(path, path[1:])]
        minus, plus = cells[0::2], cells[1::2]
        theta, leave = min((x[e], e) for e in minus)
        x[i, j] += theta
        for e in plus:
            x[e] += theta
        for e in minus:
            x[e] -= theta
        x[leave] = 0.0
        adj[leave[0]].discard(m + leave[1])
        adj[m + leave[1]].discard(leave[0])
        adj[i].add(m + j)
        adj[m + j].add(i)
    raise RuntimeError("MODI did not converge")


# ----------------------------------------------------- linear programming
def constraint_matrix(m, n):
    k = np.arange(m*n)
    a = coo_matrix((np.ones(2*m*n),
                    (np.r_[k // n, m + k % n], np.r_[k, k])), shape=(m + n, m*n))
    return a.tocsr()


def solve_lp(cost, a_eq, b_eq):
    r = linprog(cost.ravel(), A_eq=a_eq, b_eq=b_eq, method="highs-ds")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r


# --------------------------------------- Lai-Hwang FLP (A10), eqs (7)-(8)
def lai_hwang(a1, a2, a3, supply, demand):
    m, n = a2.shape
    a_eq = constraint_matrix(m, n)
    b_eq = np.r_[supply, demand]
    # all objectives written as minimization: z1, -z2, z3
    obj = np.stack([a2.ravel(), -(a2 - a1).ravel(), (a3 - a2).ravel()])
    plans = np.stack([solve_lp(o, a_eq, b_eq).x for o in obj])
    payoff = obj @ plans.T
    best, worst = payoff.min(1), payoff.max(1)
    gap = np.maximum(worst - best, 1e-12)
    # mu_k = (worst - z_k)/gap >= lambda
    a_ub = hstack([csr_matrix(obj), csr_matrix(gap[:, None])])
    a_eq2 = hstack([a_eq, csr_matrix((m + n, 1))])
    c = np.zeros(m*n + 1)
    c[-1] = -1.0
    r = linprog(c, A_ub=a_ub.tocsr(), b_ub=worst, A_eq=a_eq2.tocsr(), b_eq=b_eq,
                bounds=[(0, None)]*(m*n) + [(0, 1)], method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r.x[:-1].reshape(m, n)


# ------------------------------------------------------------- PSO (A11)
def _decode(keys, supply, demand, cost, n):
    """Open cells in decreasing order of their key and ship as much as
    possible through each. ASSUMPTION: one random key per cell (m*n keys)."""
    s, d = supply[:], demand[:]
    alloc, total, left = [], 0.0, sum(s)
    for k in np.argsort(-keys).tolist():
        i, j = divmod(k, n)
        if s[i] > 0 and d[j] > 0:
            q = min(s[i], d[j])
            alloc.append((i, j, q))
            total += q*cost[i][j]
            s[i] -= q
            d[j] -= q
            left -= q
            if left <= 0:
                break
    return total, alloc


def pso(cost, supply, demand, rng, particles=20, iterations=60,
        inertia=0.7, c1=1.5, c2=1.5):
    m, n = cost.shape
    c = cost.tolist()
    s, d = supply.tolist(), demand.tolist()
    pos = rng.random((particles, m*n))
    # one particle is seeded with the least-cost ordering of the cells
    pos[0] = ((cost.max() - cost)/np.ptp(cost)).ravel()
    vel = np.zeros_like(pos)
    best_pos, best_fit = pos.copy(), np.full(particles, np.inf)
    g_fit, g_pos, g_alloc = np.inf, None, None
    for it in range(iterations + 1):
        if it:
            r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
            vel = inertia*vel + c1*r1*(best_pos - pos) + c2*r2*(g_pos - pos)
            pos = pos + vel
        for p in range(particles):
            f, al = _decode(pos[p], s, d, c, n)
            if f < best_fit[p]:
                best_fit[p], best_pos[p] = f, pos[p]
                if f < g_fit:
                    g_fit, g_pos, g_alloc = f, pos[p].copy(), al
    x = np.zeros_like(cost)
    for i, j, q in g_alloc:
        x[i, j] += q
    return x


# ------------------------------------------------------- run the 11 methods
def solve_all(supply, demand, tfn, rng):
    """Return {code: plan} and {code: CPU time in ms}."""
    cen = RANKING["centroid"]

    def exact(name):
        c = RANKING[name](*tfn)
        return modi(c, vam(c, supply, demand))

    jobs = {
        "A1": lambda: nwcm(cen(*tfn), supply, demand),
        "A2": lambda: lcm(cen(*tfn), supply, demand),
        "A3": lambda: vam(cen(*tfn), supply, demand),
        "A4": lambda: ram(cen(*tfn), supply, demand),
        "A5": lambda: exact("modal"),
        "A6": lambda: exact("centroid"),
        "A7": lambda: exact("signed"),
        "A8": lambda: exact("gmir"),
        "A9": lambda: exact("upper"),
        "A10": lambda: lai_hwang(*tfn, supply, demand),
        "A11": lambda: pso(cen(*tfn), supply, demand, rng),
    }
    plans, times = {}, {}
    for code, job in jobs.items():
        t = time.perf_counter()
        x = job()
        times[code] = 1000*(time.perf_counter() - t)
        if not (np.allclose(x.sum(1), supply, atol=1e-5)
                and np.allclose(x.sum(0), demand, atol=1e-5)
                and x.min() > -1e-6):
            raise RuntimeError(f"{code}: infeasible plan")
        plans[code] = x
    return plans, times


# -------------------------------- scenario evaluation (Sec. 4.3, eq. (10))
def sample_costs(tfn, dist, rng):
    a, b, c = tfn
    if dist == "triangular":
        return rng.triangular(a, b, c)
    if dist == "pert":                      # mean (a + 4b + c)/6
        return a + (c - a)*rng.beta(1 + 4*(b - a)/(c - a), 1 + 4*(c - b)/(c - a))
    if dist == "uniform":
        return rng.uniform(a, c)
    raise ValueError(dist)


def evaluate(plans, supply, demand, tfn, dist, scenarios, rng):
    """Mean regret and CVaR(0.95) of regret (%) for every plan."""
    a_eq = constraint_matrix(len(supply), len(demand))
    b_eq = np.r_[supply, demand]
    flat = np.stack([plans[k].ravel() for k in CODES])
    reg = np.empty((scenarios, len(CODES)))
    for k in range(scenarios):
        c = sample_costs(tfn, dist, rng)
        z = solve_lp(c, a_eq, b_eq).fun
        reg[k] = 100*(flat @ c.ravel() - z)/z
    tail = math.ceil(0.05*scenarios)        # worst 5% of scenarios
    return reg.mean(0), np.sort(reg, axis=0)[-tail:].mean(0)


def run_instance(task):
    block, n, sigma, rep, dists, scenarios, seed = task
    ss = np.random.SeedSequence([seed, block == "independent", n,
                                 round(100*sigma), rep])
    g_inst, g_pso, *g_sc = (np.random.default_rng(s) for s in ss.spawn(5))
    supply, demand, tfn = generate_instance(n, sigma, g_inst,
                                            block == "independent")
    plans, times = solve_all(supply, demand, tfn, g_pso)
    rows = []
    for dist, g in zip(("triangular", "pert", "uniform"), g_sc):
        if dist not in dists:
            continue
        mean, cvar = evaluate(plans, supply, demand, tfn, dist, scenarios, g)
        for k, code in enumerate(CODES):
            rows.append(dict(block=block, size=n, spread=sigma, replicate=rep,
                             distribution=dist, method=code, regret=mean[k],
                             cvar95=cvar[k], time_ms=times[code]))
    return rows


# ------------------------------------------------- decision matrix (Table 5)
def decision_matrix(df):
    b = df[(df.block == "base") & (df.distribution == "triangular")]
    by_spread = b.groupby(["method", "spread"]).regret.mean().unstack()
    by_size = b.groupby(["method", "size"]).regret.mean().unstack()
    slope = by_spread.apply(
        lambda r: np.polyfit(r.index.to_numpy(float)*10, r.to_numpy(), 1)[0], axis=1)
    g = b.groupby("method")
    out = pd.DataFrame({
        "C1": g.regret.mean(), "C2": g.cvar95.mean(),
        "C3": g.time_ms.apply(lambda t: np.exp(np.log(t).mean())),
        "C4": slope.abs(), "C5": by_size[max(SIZES)] - by_size[min(SIZES)]})
    return out.loc[CODES], slope.loc[CODES]


def dominance(dm):
    x = dm.to_numpy()
    return {a: [b for j, b in enumerate(dm.index) if j != i
                and (x[j] <= x[i]).all() and (x[j] < x[i]).any()]
            for i, a in enumerate(dm.index)}


# --------------------------------------------------- weights (Section 4.5)
def ahp_weights(a=AHP_MATRIX, ri=1.12):
    val, vec = np.linalg.eig(a)
    k = val.real.argmax()
    w = np.abs(vec[:, k].real)
    lam = val.real[k]
    ci = (lam - len(a))/(len(a) - 1)
    return w/w.sum(), lam, ci, ci/ri


def minmax(x):
    """Min-max normalization of cost-type criteria (1 = best)."""
    return (x.max(0) - x)/(x.max(0) - x.min(0))


def critic_weights(x):
    r = minmax(x)
    info = r.std(0, ddof=1)*(1 - np.corrcoef(r.T)).sum(0)
    return info/info.sum()


def entropy_weights(x):
    p = minmax(x)
    p = p/p.sum(0)
    logp = np.log(np.where(p > 0, p, 1.0))
    div = 1 + (p*logp).sum(0)/np.log(len(x))
    return div/div.sum()


def all_weights(x):
    return {"AHP": ahp_weights()[0], "CRITIC": critic_weights(x),
            "Entropy": entropy_weights(x)}


# --------------------------------------------------- ranking (Section 4.6)
def topsis(x, w, norm="vector"):
    if norm == "vector":
        v = w*x/np.sqrt((x**2).sum(0))
        ideal, anti = v.min(0), v.max(0)
    else:
        v = w*minmax(x)
        ideal, anti = v.max(0), v.min(0)
    dp = np.sqrt(((v - ideal)**2).sum(1))
    dm = np.sqrt(((v - anti)**2).sum(1))
    return dm/(dp + dm)                     # equation (11)


def vikor(x, w, v=0.5):
    d = w*(1 - minmax(x))
    s, r = d.sum(1), d.max(1)

    def unit(z):
        return (z - z.min())/(z.max() - z.min())
    return v*unit(s) + (1 - v)*unit(r), s, r     # equation (12)


def compromise_set(names, q, s, r):
    """VIKOR compromise set and the acceptable-stability flag."""
    order = np.argsort(q, kind="stable")
    dq = 1/(len(q) - 1)
    best = order[0]
    stable = bool(s.argmin() == best or r.argmin() == best)
    if q[order[1]] - q[best] >= dq:
        chosen = order[:1] if stable else order[:2]
    else:
        chosen = [k for k in order if q[k] - q[best] < dq]
    return [names[k] for k in chosen], stable


def rank(score, descending):
    z = -score if descending else score
    return stats.rankdata(z, method="min").astype(int)


def rankings(dm):
    """Scores and ranks for all weight-method combinations (Table 8)."""
    x, out, sets = dm.to_numpy(), {}, {}
    for name, w in all_weights(x).items():
        cc = topsis(x, w)
        q, s, r = vikor(x, w)
        out[(name, "TOPSIS")] = cc
        out[(name, "TOPSIS rank")] = rank(cc, True)
        out[(name, "VIKOR")] = q
        out[(name, "VIKOR rank")] = rank(q, False)
        sets[name] = compromise_set(list(dm.index), q, s, r)
    return pd.DataFrame(out, index=dm.index), sets


def extra_rankings(dm):
    """Min-max TOPSIS on all methods and the reduced set (Table 9)."""
    x, out = dm.to_numpy(), {}
    for name, w in all_weights(x).items():
        out[("Min-max TOPSIS (all)", name)] = pd.Series(
            rank(topsis(x, w, "minmax"), True), dm.index)
    red = dm.loc[REDUCED]
    xr = red.to_numpy()
    wr = all_weights(xr)
    for name, w in wr.items():
        out[("TOPSIS (reduced)", name)] = pd.Series(rank(topsis(xr, w), True), red.index)
    for name, w in wr.items():
        out[("VIKOR (reduced)", name)] = pd.Series(rank(vikor(xr, w)[0], False), red.index)
    sets = {k: compromise_set(REDUCED, *vikor(xr, w)) for k, w in wr.items()}
    return pd.DataFrame(out).reindex(dm.index).astype("Int64"), wr, sets


def weight_sensitivity(dm):
    """60 perturbed rankings: 30 weight vectors x 2 methods (Section 5.6)."""
    x, base = dm.to_numpy(), ahp_weights()[0]
    r0 = {"TOPSIS": rank(topsis(x, base), True),
          "VIKOR": rank(vikor(x, base)[0], False)}
    rows = []
    for k, crit in enumerate(CRITERIA):
        for pct in (-50, -20, -10, 10, 20, 50):
            w = base.copy()
            w[k] *= 1 + pct/100
            rest = np.arange(len(w)) != k
            w[rest] *= (1 - w[k])/w[rest].sum()
            for meth, r in (("TOPSIS", rank(topsis(x, w), True)),
                            ("VIKOR", rank(vikor(x, w)[0], False))):
                order = [dm.index[i] for i in np.argsort(r, kind="stable")]
                rows.append(dict(criterion=crit, change_pct=pct, method=meth,
                                 first=order[0], top3=" ".join(order[:3]),
                                 ranks_changed=int((r != r0[meth]).sum())))
    return pd.DataFrame(rows)


# --------------------------------------------- statistical tests (Sec. 5.3)
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order]*(len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def wilcoxon_p(d):
    d = np.where(np.abs(d) < 1e-9, 0, d)    # identical plans
    if np.count_nonzero(d) < 5:
        return np.nan                       # too few pairs for a test
    return stats.wilcoxon(d[d != 0], method="approx").pvalue


def statistical_tests(df):
    b = df[(df.block == "base") & (df.distribution == "triangular")]
    t = b.pivot_table(index=["size", "spread", "replicate"], columns="method",
                      values="regret")[CODES].round(9)
    chi2, p = stats.friedmanchisquare(*(t[c] for c in CODES))
    ranks = t.rank(axis=1).mean()
    k, N = len(CODES), len(t)
    cd = stats.studentized_range.ppf(0.95, k, np.inf)/math.sqrt(2) \
        * math.sqrt(k*(k + 1)/(6*N))
    rows = []
    for a, c in [("A5", "A6"), ("A6", "A7"), ("A6", "A8"), ("A6", "A9"),
                 ("A5", "A9"), ("A2", "A3"), ("A3", "A4"), ("A3", "A11")]:
        d = (t[a] - t[c]).to_numpy()
        rows.append(dict(pair=f"{a} vs {c}", mean_diff=d.mean(),
                         identical_pct=100*(np.abs(d) < 1e-9).mean(),
                         first_better_pct=100*(d < -1e-9).mean(),
                         p=wilcoxon_p(d)))
    pairs = pd.DataFrame(rows)
    ok = pairs.p.notna()
    pairs.loc[ok, "p_holm"] = holm(pairs.p[ok])

    rows = []
    for (n, sp), g in t.groupby(level=["size", "spread"]):
        d = (g.A5 - g.A6).to_numpy()
        rows.append(dict(size=n, spread=sp, A5=g.A5.mean(), A6=g.A6.mean(),
                         reduction_pct=100*d.mean()/max(g.A5.mean(), 1e-12),
                         A6_better_pct=100*(d > 1e-9).mean(), p=wilcoxon_p(d)))
    return dict(chi2=chi2, p=p, N=N, k=k, cd=cd, ranks=ranks), pairs, pd.DataFrame(rows)


# ------------------------------------------------- MODI validation (Sec. 4.1)
def validate_modi(problems=300, seed=SEED):
    """Largest relative gap between MODI (from every IBFS) and the LP optimum."""
    rng = np.random.default_rng([seed, 999])
    gap = 0.0
    for _ in range(problems):
        n = int(rng.choice([3, 5, 8, 12, 20]))
        s, d, (_, c, _) = generate_instance(n, 0.2, rng)
        z = solve_lp(c, constraint_matrix(n, n), np.r_[s, d]).fun
        for start in (nwcm, lcm, vam, ram):
            gap = max(gap, abs((modi(c, start(c, s, d))*c).sum() - z)/z)
    return gap


# --------------------------------------------------------------- reporting
def mcdm_report(dm):
    x = dm.to_numpy()
    w, lam, ci, cr = ahp_weights()
    lines = [f"AHP: lambda_max = {lam:.3f}, CI = {ci:.3f}, CR = {cr:.3f}",
             "\nCriteria weights (Table 7)",
             pd.DataFrame(all_weights(x), index=CRITERIA).T.round(3).to_string()]
    tab, sets = rankings(dm)
    lines += ["\nTOPSIS and VIKOR (Table 8)", tab.round(3).to_string()]
    lines += [f"VIKOR compromise set, {k}: {', '.join(v[0])}; stability {v[1]}"
              for k, v in sets.items()]
    r = tab.loc[:, [c for c in tab.columns if c[1].endswith("rank")]].to_numpy()
    rho = stats.spearmanr(r).statistic[np.triu_indices(6, 1)]
    lines.append(f"Spearman correlation of the six rankings: "
                 f"{rho.min():.3f} to {rho.max():.3f}")
    ext, wr, rsets = extra_rankings(dm)
    lines += ["\nReduced-set weights",
              pd.DataFrame(wr, index=CRITERIA).T.round(3).to_string(),
              "\nAdditional rankings (Table 9)", ext.to_string()]
    lines += [f"Reduced VIKOR compromise set, {k}: {', '.join(v[0])}"
              for k, v in rsets.items()]
    sens = weight_sensitivity(dm)
    lines += [f"\nWeight sensitivity: first place {sens['first'].value_counts().to_dict()}, "
              f"top three {sens.top3.value_counts().to_dict()}, "
              f"at most {sens.ranks_changed.max()} ranks changed"]
    dom = dominance(dm)
    lines += ["\nDominated methods"] + [f"  {a} by {', '.join(b)}"
                                        for a, b in dom.items() if b]
    return "\n".join(lines), tab, ext, sens


def make_figures(df, rank_table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight"})
    b = df[(df.block == "base") & (df.distribution == "triangular")]
    sizes = sorted(b["size"].unique())

    fig, axes = plt.subplots(1, len(sizes), figsize=(7.2, 2.2), sharey=True)
    for ax, n in zip(axes, sizes):
        for code, lab, col in (("A5", "Classical (modal)", "#d95f2b"),
                               ("A6", "Fuzzy (centroid)", "#2a6fc9")):
            y = b[(b["size"] == n) & (b.method == code)].groupby("spread").regret.mean()
            ax.plot(100*y.index, y, "o-", ms=4, color=col, label=lab)
        ax.set(title=f"{n} x {n}", xlabel="Spread (%)")
    axes[0].set_ylabel("Mean regret (%)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(out/"figure2_regret.png")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for code, lab, col in (("A11", "PSO", "#d95f2b"),
                           ("A6", "Centroid VAM+MODI", "#2a6fc9"),
                           ("A3", "VAM (IBFS only)", "#1c9a73")):
        y = b[b.method == code].groupby("size").time_ms.median()
        ax.plot(y.index, y, "o-", ms=4, color=col, label=lab)
    ax.set(yscale="log", xlabel="Problem size (m = n)", xticks=sizes,
           ylabel="Median time (ms, log scale)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(out/"figure3_time.png")

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    pos = np.arange(len(CODES))
    for k, (name, col) in enumerate((("AHP", "#2a6fc9"), ("CRITIC", "#d95f2b"),
                                     ("Entropy", "#1c9a73"))):
        ax.bar(pos + 0.27*(k - 1), rank_table[(name, "TOPSIS")], 0.25,
               color=col, label=name)
    ax.set_xticks(pos, CODES)
    ax.set_ylabel("TOPSIS closeness")
    ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))
    fig.savefig(out/"figure4_topsis.png")
    plt.close("all")


def main():
    ap = argparse.ArgumentParser(description="MCDM framework for FTP method selection")
    ap.add_argument("--quick", action="store_true", help="small trial run")
    ap.add_argument("--check-paper", action="store_true",
                    help="recompute the rankings from the published Table 5")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel processes (use 1 for reliable timings)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()

    if a.check_paper:
        print(mcdm_report(PAPER_MATRIX)[0])
        return

    reps, scen = (2, 20) if a.quick else (REPLICATES, SCENARIOS)
    a.out.mkdir(parents=True, exist_ok=True)
    gap = validate_modi(30 if a.quick else 300, a.seed)
    print(f"MODI versus LP: largest relative gap {gap:.1e}", flush=True)

    tasks = [("base", n, sp, r,
              ("triangular", "pert", "uniform") if n in (10, 20) else ("triangular",),
              scen, a.seed) for n in SIZES for sp in SPREADS for r in range(reps)]
    tasks += [("independent", n, 0.30, r, ("triangular",), scen, a.seed)
              for n in (10, 20) for r in range(reps)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for k, res in enumerate(ex.map(run_instance, tasks), 1):
            rows += res
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} instances, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(a.out/"raw_results.csv", index=False)

    dm, slope = decision_matrix(df)
    text, tab, ext, sens = mcdm_report(dm)
    fr, pairs, cells = statistical_tests(df)
    dist = df[(df.block == "base") & df["size"].isin([10, 20])].pivot_table(
        index="method", columns="distribution", values="regret")
    dist = dist.loc[CODES, ["triangular", "pert", "uniform"]]
    ind = df[df.block == "independent"].pivot_table(
        index=["size", "replicate"], columns="method", values="regret")[CODES]
    named = dm.rename(index=lambda c: f"{c} {METHODS[c]}")
    report = "\n".join([
        f"Seed {a.seed}, {reps} replicates, {scen} scenarios",
        f"MODI versus LP, largest relative gap: {gap:.1e}",
        "\nDecision matrix (Table 5)", named.round(3).to_string(),
        f"Signed slope of A10 (Section 6.3): {slope['A10']:.2f}", "", text,
        f"\nFriedman chi2 = {fr['chi2']:.1f}, N = {fr['N']}, k = {fr['k']}, "
        f"p = {fr['p']:.2g}; Nemenyi CD = {fr['cd']:.3f}",
        "Average ranks: " + ", ".join(f"{c} {v:.2f}"
                                      for c, v in fr["ranks"].sort_values().items()),
        "\nWilcoxon tests (Table 6)",
        pairs.to_string(index=False, float_format=lambda v: f"{v:.3g}"),
        "\nScenario distributions (Table 10)", dist.round(3).to_string(),
        "\nClassical versus centroid (Table 11)",
        cells.to_string(index=False, float_format=lambda v: f"{v:.3g}"),
        "\nIndependent spreads, mean regret (Section 5.8)",
        ind.mean().round(2).to_string(),
        f"A6 better than A5 in {100*(ind.A6 < ind.A5 - 1e-9).mean():.1f}% of instances"])
    (a.out/"report.txt").write_text(report + "\n", encoding="utf-8")
    dm.to_csv(a.out/"table5_decision_matrix.csv")
    pairs.to_csv(a.out/"table6_wilcoxon.csv", index=False)
    tab.to_csv(a.out/"table8_rankings.csv")
    ext.to_csv(a.out/"table9_extra_rankings.csv")
    dist.to_csv(a.out/"table10_distributions.csv")
    cells.to_csv(a.out/"table11_classical_vs_centroid.csv", index=False)
    sens.to_csv(a.out/"weight_sensitivity.csv", index=False)
    make_figures(df, tab, a.out)
    print(report)


if __name__ == "__main__":
    main()
