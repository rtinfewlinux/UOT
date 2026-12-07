import time

import numpy as np

from .solvers import F_C


def clarabel_P(C, a, b, P, tol=1e-9):
    import cvxpy as cp
    n, m = C.shape
    T = cp.Variable((n, m), nonneg=True)
    u = cp.sum(T, axis=1)
    v = cp.sum(T, axis=0)
    obj = cp.sum(cp.multiply(C, T))
    if P.kind == 'tv':
        obj += P.lam @ (a - u) + P.gam @ (b - v)
    elif P.kind == 'quad':
        obj += cp.sum(cp.multiply(P.lam, cp.square(a - u))) + cp.sum(cp.multiply(P.gam, cp.square(b - v)))
    else:
        obj += cp.sum(cp.multiply(P.lam, cp.rel_entr(u, a) - u + a))
        obj += cp.sum(cp.multiply(P.gam, cp.rel_entr(v, b) - v + b))
    cons = [u <= a, v <= b] if (P.capped or P.kind == 'tv') else []
    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=500)
    except Exception as e:
        return dict(ok=False, error=str(e)[:80])
    if T.value is None or prob.status not in ('optimal', 'optimal_inaccurate'):
        return dict(ok=False, error=prob.status)
    Tv = np.maximum(T.value, 0.0)
    return dict(ok=True, T=Tv, value=F_C(Tv, C, a, b, P), t=prob.solver_stats.solve_time, status=prob.status)


def clarabel_R(a, b, r, s, P, tol=1e-9):
    import cvxpy as cp
    u = cp.Variable(len(a), nonneg=True)
    v = cp.Variable(len(b), nonneg=True)
    obj = r @ u + s @ v
    if P.kind == 'tv':
        obj += P.lam @ (a - u) + P.gam @ (b - v)
    elif P.kind == 'quad':
        obj += cp.sum(cp.multiply(P.lam, cp.square(a - u))) + cp.sum(cp.multiply(P.gam, cp.square(b - v)))
    else:
        obj += cp.sum(cp.multiply(P.lam, cp.rel_entr(u, a) - u + a))
        obj += cp.sum(cp.multiply(P.gam, cp.rel_entr(v, b) - v + b))
    cons = [cp.sum(u) == cp.sum(v)]
    if P.capped or P.kind == 'tv':
        cons += [u <= a, v <= b]
    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=500)
    except Exception as e:
        return dict(ok=False, error=str(e)[:80])
    if u.value is None:
        return dict(ok=False, error=prob.status)
    return dict(ok=True, value=float(prob.value), t=prob.solver_stats.solve_time)


# the POT solvers handle KL without upper bounds and with uniform weights only

def pot_mm(C, a, b, lam, max_iter=10000, tol=1e-10):
    import ot
    t0 = time.perf_counter()
    T = ot.unbalanced.mm_unbalanced(a, b, C, reg_m=lam, div='kl', numItermax=max_iter, stopThr=tol)
    return np.asarray(T), time.perf_counter() - t0


def pot_lbfgsb(C, a, b, lam, max_iter=10000, tol=1e-12):
    import ot
    t0 = time.perf_counter()
    T = ot.unbalanced.lbfgsb_unbalanced(a, b, C, reg=0.0, reg_m=lam, reg_div='kl', regm_div='kl',
                                        numItermax=max_iter, stopThr=tol)
    return np.asarray(T), time.perf_counter() - t0


def pot_sinkhorn(C, a, b, lam, eps_rel=1e-2, max_iter=100000, tol=1e-9):
    # smaller eps makes the POT variants overflow on our instances
    import ot
    eps = eps_rel * float(np.median(C))
    t0 = time.perf_counter()
    T = ot.unbalanced.sinkhorn_unbalanced(a, b, C, reg=eps, reg_m=lam, method='sinkhorn_translation_invariant',
                                          numItermax=max_iter, stopThr=tol)
    return np.asarray(T), time.perf_counter() - t0
