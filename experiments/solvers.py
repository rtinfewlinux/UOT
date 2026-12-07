import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp

INF = math.inf


@dataclass
class Penalty:
    kind: str
    lam: np.ndarray
    gam: np.ndarray
    capped: bool = True


def make_penalty(kind, lam, gam, n, m, capped=True):
    if kind not in ('tv', 'quad', 'kl'):
        raise ValueError("kind must be 'tv', 'quad' or 'kl'")
    lam = np.full(n, float(lam)) if np.isscalar(lam) else np.asarray(lam, float)
    gam = np.full(m, float(gam)) if np.isscalar(gam) else np.asarray(gam, float)
    return Penalty(kind, lam, gam, capped)


def phi(x, c, kind):
    if kind == 'tv':
        return c - x
    if kind == 'quad':
        return (c - x) ** 2
    xs = np.where(x > 0, x, 1.0)
    return np.where(x > 0, x * np.log(xs / c), 0.0) - x + c


def bregman(x, y, kind):
    # Bregman divergence of phi(.;c); it does not depend on c
    if kind == 'quad':
        return (x - y) ** 2
    xs = np.where(x > 0, x, 1.0)
    return np.where(x > 0, x * np.log(xs / y), 0.0) - x + y


def value_R(u, v, a, b, r, s, P):
    return float(r @ u + P.lam @ phi(u, a, P.kind) + s @ v + P.gam @ phi(v, b, P.kind))


def F_C(T, C, a, b, P):
    u, v = T.sum(1), T.sum(0)
    return float(np.einsum('ij,ij->', C, T) + P.lam @ phi(u, a, P.kind) + P.gam @ phi(v, b, P.kind))


def uv(theta, a, b, r, s, P):
    if P.kind == 'quad':
        u = np.clip(a - (r - theta) / (2.0 * P.lam), 0.0, a)
        v = np.clip(b - (s + theta) / (2.0 * P.gam), 0.0, b)
        return u, v
    if P.kind == 'kl':
        eu = (theta - r) / P.lam
        ev = -(theta + s) / P.gam
        if P.capped:
            eu = np.minimum(eu, 0.0)
            ev = np.minimum(ev, 0.0)
        return a * np.exp(eu), b * np.exp(ev)
    raise ValueError("TV has no unique u(theta)")


def _G(theta, a, b, r, s, P):
    u, v = uv(theta, a, b, r, s, P)
    return u.sum() - v.sum()


# ---------------- TV: breakpoint sweep (Algorithm 1) ----------------

def _tv(a, b, r, s, P):
    p = r - P.lam
    q = P.gam - s
    ia = np.argsort(p, kind='stable')
    jb = np.argsort(-q, kind='stable')
    ps, qs = p[ia], q[jb]
    ca, cb = np.cumsum(a[ia]), np.cumsum(b[jb])
    total = min(ca[-1], cb[-1])
    t = np.unique(np.concatenate(([0.0], ca, cb)))
    t = t[t < total]
    ki = np.minimum(np.searchsorted(ca, t, side='right'), len(ps) - 1)
    kj = np.minimum(np.searchsorted(cb, t, side='right'), len(qs) - 1)
    bad = np.flatnonzero(ps[ki] >= qs[kj])
    beta = total if bad.size == 0 else t[bad[0]]
    return _tv_from_beta(a, b, p, q, ia, jb, ca, cb, beta)


def _tv_from_beta(a, b, p, q, ia, jb, ca, cb, beta):
    u = np.empty_like(a)
    v = np.empty_like(b)
    u[ia] = np.clip(beta - (ca - a[ia]), 0.0, a[ia])
    v[jb] = np.clip(beta - (cb - b[jb]), 0.0, b[jb])
    lo = max(p[u > 0].max(initial=-INF), q[v < b].max(initial=-INF))
    hi = min(p[u < a].min(initial=INF), q[v > 0].min(initial=INF))
    if lo == -INF and hi == INF:
        theta = 0.0
    elif hi == INF:
        theta = lo
    elif lo == -INF:
        theta = hi
    else:
        theta = 0.5 * (lo + hi)
    return u, v, theta


# ---------------- quadratic: breakpoint sweep ----------------

def _quad(a, b, r, s, P):
    t = np.unique(np.concatenate((r - 2.0 * P.lam * a, r, 2.0 * P.gam * b - s, -s)))
    return _linear_root(t, a, b, r, s, P)


def _linear_root(t, a, b, r, s, P):
    lo, hi = 0, len(t) - 1
    if _G(t[hi], a, b, r, s, P) <= 0.0:
        theta = t[hi]
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _G(t[mid], a, b, r, s, P) >= 0.0:
                hi = mid
            else:
                lo = mid
        g0, g1 = _G(t[lo], a, b, r, s, P), _G(t[hi], a, b, r, s, P)
        theta = t[hi] if g1 == g0 else t[lo] - g0 * (t[hi] - t[lo]) / (g1 - g0)
    u, v = uv(theta, a, b, r, s, P)
    return u, v, theta


# ---------------- KL ----------------

def _kl_closed(a, b, r, s, lam, gam):
    log_A = logsumexp(np.log(a) - r / lam)
    log_B = logsumexp(np.log(b) - s / gam)
    theta = lam * gam / (lam + gam) * (log_B - log_A)
    log_beta = (lam * log_A + gam * log_B) / (lam + gam)
    u = np.exp(log_beta - log_A + np.log(a) - r / lam)
    v = np.exp(log_beta - log_B + np.log(b) - s / gam)
    return u, v, theta


def _kl_exact(a, b, r, s, lam):
    # Proposition 3.9(b): lam = gam, with caps
    tt = np.unique(np.concatenate((r, -s)))
    K = len(tt)
    P1 = Penalty('kl', np.full(len(a), lam), np.full(len(b), lam), True)
    lo, hi = -1, K
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _G(tt[mid], a, b, r, s, P1) >= 0.0:
            hi = mid
        else:
            lo = mid
    if hi < K and _G(tt[hi], a, b, r, s, P1) == 0.0:
        theta = tt[hi]
    else:
        tl = tt[lo] if lo >= 0 else -INF
        th = tt[hi] if hi < K else INF
        full_u = r <= tl
        full_v = -s >= th
        Abar = a[full_u].sum()
        Bbar = b[full_v].sum()
        nu = Abar - Bbar
        la = np.log(a[~full_u]) - r[~full_u] / lam
        le = np.log(b[~full_v]) - s[~full_v] / lam
        if la.size == 0 and le.size == 0:
            theta = (th - 1.0) if tl == -INF else ((tl + 1.0) if th == INF else 0.5 * (tl + th))
        elif la.size == 0:
            theta = lam * (logsumexp(le) - math.log(nu))
        elif le.size == 0:
            theta = lam * (math.log(-nu) - logsumexp(la))
        else:
            log_alpha, log_eta = logsumexp(la), logsumexp(le)
            z0 = 0.5 * (log_eta - log_alpha)
            if nu == 0.0:
                d = 0.0
            else:
                w = math.log(0.5 * abs(nu)) - 0.5 * (log_alpha + log_eta)
                d = (w + math.log(2.0)) if w > 30.0 else math.asinh(math.exp(w))
                d = d if nu < 0.0 else -d
            theta = lam * (z0 + d)
    u, v = uv(theta, a, b, r, s, P1)
    return u, v, theta


def kl_bracket(a, b, r, s, P):
    # Lemma 3.13
    A0, B0 = a.sum(), b.sum()
    L = max(math.log(B0 / A0), 0.0)
    Lp = max(math.log(A0 / B0), 0.0)
    hi = max(r.max(), (P.gam * L - s).max())
    lo = min(-s.max(), (r - P.lam * Lp).min())
    return lo, hi


def _kl_brent(a, b, r, s, P, xtol=1e-14):
    if P.capped:
        lo, hi = kl_bracket(a, b, r, s, P)
        f = lambda t: _G(t, a, b, r, s, P)
        theta = lo if lo >= hi else brentq(f, lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=200)
    else:
        la, lb_ = np.log(a), np.log(b)
        f = lambda t: logsumexp(la + (t - r) / P.lam) - logsumexp(lb_ - (t + s) / P.gam)
        lo, hi, w = -1.0, 1.0, 1.0
        while f(lo) > 0.0:
            lo -= w
            w *= 2.0
        w = 1.0
        while f(hi) < 0.0:
            hi += w
            w *= 2.0
        theta = brentq(f, lo, hi, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=200)
    u, v = uv(theta, a, b, r, s, P)
    return u, v, theta


def _is_uniform(x):
    return np.ptp(x) <= 1e-12 * max(1.0, abs(x[0]))


def solve_separable(a, b, r, s, P, method='default'):
    if P.kind == 'tv':
        u, v, theta = _tv(a, b, r, s, P) if method != 'median' else tv_median(a, b, r, s, P)
    elif P.kind == 'quad':
        u, v, theta = _quad(a, b, r, s, P) if method != 'median' else quad_median(a, b, r, s, P)
    else:
        uniform = _is_uniform(P.lam) and _is_uniform(P.gam)
        if method == 'newton':
            u, v, theta = kl_newton(a, b, r, s, P)
        elif method == 'brent':
            u, v, theta = _kl_brent(a, b, r, s, P)
        elif uniform and not P.capped:
            u, v, theta = _kl_closed(a, b, r, s, P.lam[0], P.gam[0])
        elif uniform and P.capped and abs(P.lam[0] - P.gam[0]) <= 1e-12 * P.lam[0]:
            u, v, theta = _kl_exact(a, b, r, s, P.lam[0])
        else:
            u, v, theta = _kl_brent(a, b, r, s, P)
    return u, v, theta, value_R(u, v, a, b, r, s, P)


def lagrangian(a, b, r, s, P, theta):
    # valid lower bound on the separable problem for every theta
    if P.kind == 'tv':
        ku = r - P.lam - theta
        kv = s - P.gam + theta
        return float(np.minimum(ku, 0.0) @ a + P.lam @ a + np.minimum(kv, 0.0) @ b + P.gam @ b)
    u, v = uv(theta, a, b, r, s, P)
    return float((r - theta) @ u + P.lam @ phi(u, a, P.kind)
                 + (s + theta) @ v + P.gam @ phi(v, b, P.kind))


# ---------------- classical baselines for the reduced problem ----------------

def _median_search(t, h):
    # t: breakpoints, h nondecreasing. Returns two adjacent breakpoints around the root
    lo_v, hi_v = -INF, INF
    cand = t
    while cand.size:
        k = cand.size // 2
        x = np.partition(cand, k)[k]
        if h(x) >= 0.0:
            hi_v = x
            cand = cand[cand < x]
        else:
            lo_v = x
            cand = cand[cand > x]
    return lo_v, hi_v


def quad_median(a, b, r, s, P):
    t = np.concatenate((r - 2.0 * P.lam * a, r, 2.0 * P.gam * b - s, -s))
    h = lambda x: _G(x, a, b, r, s, P)
    lo, hi = _median_search(t, h)
    if hi == INF:
        theta = lo
    elif lo == -INF:
        theta = hi
    else:
        g0, g1 = h(lo), h(hi)
        theta = hi if g1 == g0 else lo - g0 * (hi - lo) / (g1 - g0)
    u, v = uv(theta, a, b, r, s, P)
    return u, v, theta


def tv_median(a, b, r, s, P):
    p = r - P.lam
    q = P.gam - s
    # Umax(x) - Vmin(x) is nondecreasing
    h = lambda x: a[p <= x].sum() - b[q > x].sum()
    lo, hi = _median_search(np.concatenate((p, q)), h)
    x = hi if hi < INF else lo
    umin, umax = a[p < x].sum(), a[p <= x].sum()
    vmin, vmax = b[q > x].sum(), b[q >= x].sum()
    beta = min(max(umin, vmin), min(umax, vmax))
    ia = np.argsort(p, kind='stable')
    jb = np.argsort(-q, kind='stable')
    return _tv_from_beta(a, b, p, q, ia, jb, np.cumsum(a[ia]), np.cumsum(b[jb]), beta)


def kl_newton(a, b, r, s, P, tol=1e-14, maxit=200):
    lo, hi = kl_bracket(a, b, r, s, P) if P.capped else (-1e3, 1e3)
    theta = 0.5 * (lo + hi)
    for _ in range(maxit):
        u, v = uv(theta, a, b, r, s, P)
        g = u.sum() - v.sum()
        if g > 0:
            hi = theta
        else:
            lo = theta
        if P.capped:
            dg = (u / P.lam)[theta < r].sum() + (v / P.gam)[theta > -s].sum()
        else:
            dg = (u / P.lam).sum() + (v / P.gam).sum()
        nxt = theta - g / dg if dg > 0 else 0.5 * (lo + hi)
        if not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)
        if abs(nxt - theta) <= tol * max(1.0, abs(theta)) or hi - lo <= tol * max(1.0, abs(theta)):
            theta = nxt
            break
        theta = nxt
    u, v = uv(theta, a, b, r, s, P)
    return u, v, theta


# ---------------- general costs ----------------

def c_transform(C, s):
    return (C - s[None, :]).min(axis=1)


def tau_schedule(final, start=1e-1):
    out = []
    t = start
    while t > final * 1.0000001:
        out.append(t)
        t /= 10.0
    out.append(final)
    return tuple(out)


def optimize_minorant(C, a, b, P, taus=(1e-1, 1e-2, 1e-3, 1e-4), maxiter=300,
                    init='fit', record_trace=False):
    if P.kind not in ('quad', 'kl'):
        raise ValueError("only 'quad' and 'kl' are supported")
    n, m = C.shape
    scale = float(np.median(np.abs(C))) + 1e-12
    s = C.mean(axis=0) - 0.5 * C.mean() if init == 'fit' else np.zeros(m)
    trace = []
    t0 = time.perf_counter()
    Z = np.empty_like(C)
    for trel in taus:
        tau = trel * scale

        def f(sv):
            np.subtract(sv[None, :], C, out=Z)
            np.divide(Z, tau, out=Z)
            lse = logsumexp(Z, axis=1)
            r_t = -tau * lse
            u, v, _, val = solve_separable(a, b, r_t, sv, P)
            np.subtract(Z, lse[:, None], out=Z)
            np.exp(Z, out=Z)
            return -val, u @ Z - v

        res = minimize(f, s, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=maxiter, maxcor=10, gtol=1e-12, ftol=1e-15))
        s = res.x
        if record_trace:
            r = c_transform(C, s)
            u, v, th, _ = solve_separable(a, b, r, s, P)
            trace.append(dict(tau=trel, elapsed=time.perf_counter() - t0, lower=lagrangian(a, b, r, s, P, th), n_iter=res.nit))
    r = c_transform(C, s)
    u, v, theta, val = solve_separable(a, b, r, s, P)
    lb = lagrangian(a, b, r, s, P, theta)
    return dict(r=r, s=s, u=u, v=v, theta=theta, value=val, lower=lb, trace=trace)


def penalty_mu(a, b, P):
    if P.kind == 'quad':
        return 2.0 * min(P.lam.min(), P.gam.min())
    return min((P.lam / a).min(), (P.gam / b).min())


def balanced_plan(u, v, C):
    import ot
    su, sv = u.sum(), v.sum()
    if su <= 0 or sv <= 0:
        return np.zeros_like(C)
    vv = v * (su / sv)
    return ot.emd(np.ascontiguousarray(u), np.ascontiguousarray(vv), np.ascontiguousarray(C), numItermax=10**9)


def recover(C, a, b, P, **kw):
    t0 = time.perf_counter()
    res = optimize_minorant(C, a, b, P, **kw)
    t1 = time.perf_counter()
    T = balanced_plan(res['u'], res['v'], C)
    t2 = time.perf_counter()
    ub = F_C(T, C, a, b, P)
    rho = C - res['r'][:, None] - res['s'][None, :]
    W = float(np.einsum('ij,ij->', rho, T))
    res.update(T=T, upper=ub, W_rho=W,
              identity_gap=abs(ub - res['value'] - W),
              t_minorant=t1 - t0, t_plan=t2 - t1, t_total=t2 - t0)
    return res


def additive_fit(C, a, b, P):
    t0 = time.perf_counter()
    r = C.mean(axis=1) - C.mean()
    s = C.mean(axis=0)
    R = r[:, None] + s[None, :]
    eps = float(np.abs(C - R).max())
    eps_minus = max(0.0, float((R - C).max()))
    u, v, th, _ = solve_separable(a, b, r, s, P)
    T = balanced_plan(u, v, C)
    ub = F_C(T, C, a, b, P)
    s2 = s - eps_minus
    u2, v2, th2, _ = solve_separable(a, b, r, s2, P)
    lb = lagrangian(a, b, r, s2, P, th2)
    return dict(upper=ub, lower=lb, eps=eps, eps_minus=eps_minus,
                u=u, v=v, T=T, t_total=time.perf_counter() - t0)


def calibrate_kappa(a, b, r, s, kind, lam_t, gam_t, capped=True, target=0.5):
    # Proposition 3.11: beta is nondecreasing in kappa
    bmax = min(a.sum(), b.sum())

    def ratio(lk):
        P = make_penalty(kind, math.exp(lk) * lam_t, math.exp(lk) * gam_t, len(a), len(b), capped)
        u = solve_separable(a, b, r, s, P)[0]
        return u.sum() / bmax - target

    lo, hi = -30.0, 30.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ratio(mid) >= 0.0:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-10:
            break
    return math.exp(hi)
