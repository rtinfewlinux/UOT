from dataclasses import dataclass
from collections import deque
import math
import random
import time


@dataclass
class Penalty:
    kind: str
    lam: list
    gam: list
    capped: bool = True

def m_penalty(kind, lam, gam, n, m, capped=True):
    if kind not in ('tv', 'quad', 'kl'):
        raise ValueError("kind must be 'tv', 'quad' or 'kl'")
    lam_l = [float(lam)] * n if isinstance(lam, (int, float)) else [float(x) for x in lam]
    gam_l = [float(gam)] * m if isinstance(gam, (int, float)) else [float(x) for x in gam]
    return Penalty(kind, lam_l, gam_l, capped)


def logsumexp_list(vals):
    mx = max(vals)
    exp = math.exp
    return mx + math.log(sum(exp(x - mx) for x in vals))


def dot(x, y):
    return sum(xi * yi for xi, yi in zip(x, y))


def _median(vals):
    s = sorted(vals)
    k = len(s)
    mid = k // 2
    return s[mid] if k % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def phi_1(x, c, kind):
    if kind == 'tv':
        return c - x
    if kind == 'quad':
        d = c - x
        return d * d
    return x * math.log(x / c) - x + c if x > 0.0 else c


def Phi(u, v, a, b, r, s, P):
    """Objective of (R): sum r u + lam*phi(u;a) + sum s v + gam*phi(v;b)."""
    total = 0.0
    for i in range(len(u)):
        total += r[i] * u[i] + P.lam[i] * phi_1(u[i], a[i], P.kind)
    for j in range(len(v)):
        total += s[j] * v[j] + P.gam[j] * phi_1(v[j], b[j], P.kind)
    return total


def F_C(T, C, a, b, P):
    n, m = len(a), len(b)
    u = [sum(T[i]) for i in range(n)]
    v = [sum(T[i][j] for i in range(n)) for j in range(m)]
    trans = 0.0
    for i in range(n):
        Ci, Ti = C[i], T[i]
        for j in range(m):
            if Ti[j] != 0.0:
                trans += Ci[j] * Ti[j]
    pen_u = sum(P.lam[i] * phi_1(u[i], a[i], P.kind) for i in range(n))
    pen_v = sum(P.gam[j] * phi_1(v[j], b[j], P.kind) for j in range(m))
    return trans + pen_u + pen_v


def uv_theta(theta, a, b, r, s, P):
    n, m = len(a), len(b)
    if P.kind == 'quad':
        u = [min(max(a[i] - (r[i] - theta) / (2.0 * P.lam[i]), 0.0), a[i]) for i in range(n)]
        v = [min(max(b[j] - (s[j] + theta) / (2.0 * P.gam[j]), 0.0), b[j]) for j in range(m)]
    elif P.kind == 'kl':
        exp = math.exp
        if P.capped:
            u = [a[i] if theta >= r[i] else a[i] * exp((theta - r[i]) / P.lam[i]) for i in range(n)]
            v = [b[j] if theta <= -s[j] else b[j] * exp(-(theta + s[j]) / P.gam[j]) for j in range(m)]
        else:
            u = [a[i] * exp((theta - r[i]) / P.lam[i]) for i in range(n)]
            v = [b[j] * exp(-(theta + s[j]) / P.gam[j]) for j in range(m)]
    else:
        raise ValueError("TV has no unique u(theta)")
    return u, v

# greedy matching
def tv(a, b, r, s, P):
    n, m = len(a), len(b)
    p = [r[i] - P.lam[i] for i in range(n)]
    q = [P.gam[j] - s[j] for j in range(m)]
    ia = sorted(range(n), key=lambda i: p[i])
    jb = sorted(range(m), key=lambda j: -q[j])
    ra, rb = list(a), list(b)
    u, v = [0.0] * n, [0.0] * m
    i = j = 0
    while i < n and j < m and p[ia[i]] < q[jb[j]]:
        ii, jj = ia[i], jb[j]
        mv = ra[ii] if ra[ii] < rb[jj] else rb[jj]
        u[ii] += mv
        v[jj] += mv
        ra[ii] -= mv
        rb[jj] -= mv
        if ra[ii] <= 0.0:
            i += 1
        if rb[jj] <= 0.0:
            j += 1

    lo, hi = -math.inf, math.inf
    for i in range(n):
        if u[i] > 0.0 and p[i] > lo:
            lo = p[i]
        if u[i] < a[i] and p[i] < hi:
            hi = p[i]
    for j in range(m):
        if v[j] > 0.0 and q[j] < hi:
            hi = q[j]
        if v[j] < b[j] and q[j] > lo:
            lo = q[j]

    if lo == -math.inf and hi == math.inf:
        theta = 0.0
    elif hi == math.inf:
        theta = lo
    elif lo == -math.inf:
        theta = hi
    else:
        theta = 0.5 * (lo + hi)
    return u, v, theta


def quad(a, b, r, s, P):
    n, m = len(a), len(b)

    def G(t):
        u, v = uv_theta(t, a, b, r, s, P)
        return sum(u) - sum(v)

    pts = set()
    for i in range(n):
        pts.add(r[i] - 2.0 * P.lam[i] * a[i])
        pts.add(r[i])
    for j in range(m):
        pts.add(2.0 * P.gam[j] * b[j] - s[j])
        pts.add(-s[j])
    t = sorted(pts)

    lo, hi = 0, len(t) - 1
    if G(t[hi]) <= 0.0:
        theta = t[hi]
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if G(t[mid]) >= 0.0:
                hi = mid
            else:
                lo = mid
        g0, g1 = G(t[lo]), G(t[hi])
        theta = t[hi] if g1 == g0 else t[lo] - g0 * (t[hi] - t[lo]) / (g1 - g0)

    u, v = uv_theta(theta, a, b, r, s, P)
    return u, v, theta

# KL
def kl_closed(a, b, r, s, lam, gam):
    n, m = len(a), len(b)
    log, exp = math.log, math.exp
    log_A = logsumexp_list([log(a[i]) - r[i] / lam for i in range(n)])
    log_B = logsumexp_list([log(b[j]) - s[j] / gam for j in range(m)])
    theta = (lam * gam / (lam + gam)) * (log_B - log_A)
    log_beta = (lam * log_A + gam * log_B) / (lam + gam)
    u = [exp(log_beta - log_A + log(a[i]) - r[i] / lam) for i in range(n)]
    v = [exp(log_beta - log_B + log(b[j]) - s[j] / gam) for j in range(m)]
    val = lam * sum(a) + gam * sum(b) - (lam + gam) * exp(log_beta)
    return u, v, theta, val


def kl(a, b, r, s, lam):
    n, m = len(a), len(b)
    exp, log = math.exp, math.log
    inv_lam = 1.0 / lam
    tt = sorted(set(r) | {-sj for sj in s})
    K = len(tt)

    def G(t):
        su = sv = 0.0
        for i in range(n):
            su += a[i] if t >= r[i] else a[i] * exp((t - r[i]) * inv_lam)
        for j in range(m):
            sv += b[j] if t <= -s[j] else b[j] * exp(-(t + s[j]) * inv_lam)
        return su - sv

    lo, hi = -1, K
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if G(tt[mid]) >= 0.0:
            hi = mid
        else:
            lo = mid

    if hi < K and G(tt[hi]) == 0.0:
        theta = tt[hi]
    else:
        tl = tt[lo] if lo >= 0 else -math.inf
        th = tt[hi] if hi < K else math.inf
        Rc = S = 0.0
        p_logs, q_logs = [], []
        for i in range(n):
            if r[i] <= tl:
                Rc += a[i]
            else:
                p_logs.append(log(a[i]) - r[i] * inv_lam)
        for j in range(m):
            if -s[j] >= th:
                S += b[j]
            else:
                q_logs.append(log(b[j]) - s[j] * inv_lam)

        c = Rc - S
        if not p_logs and not q_logs:
            theta = (th - 1.0) if tl == -math.inf else ((tl + 1.0) if th == math.inf else 0.5 * (tl + th))
        elif not p_logs:
            theta = lam * (logsumexp_list(q_logs) - log(c))
        elif not q_logs:
            theta = lam * (log(-c) - logsumexp_list(p_logs))
        else:
            log_P = logsumexp_list(p_logs)
            log_Q = logsumexp_list(q_logs)
            z0 = 0.5 * (log_Q - log_P)
            log_half_PQ = 0.5 * (log_P + log_Q)
            if c == 0.0:
                delta = 0.0
            else:
                w = log(0.5 * abs(c)) - log_half_PQ
                d_abs = (w + log(2.0)) if w > 30.0 else math.asinh(exp(w))
                delta = d_abs if c < 0.0 else -d_abs
            theta = lam * (z0 + delta)

    P_eq = Penalty('kl', [lam] * n, [lam] * m, True)
    u, v = uv_theta(theta, a, b, r, s, P_eq)
    return u, v, theta


def _brentq(f, xa, xb, xtol=1e-14, rtol=8.88e-16, maxiter=100):
    fa = f(xa)
    if fa == 0.0:
        return xa
    fb = f(xb)
    if fb == 0.0:
        return xb
    if (fa > 0.0 and fb > 0.0) or (fa < 0.0 and fb < 0.0):
        raise ValueError("f(xa) and f(xb) must have opposite signs")

    xc, fc = xa, fa
    d = e = xb - xa
    for _ in range(maxiter):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            xc, fc = xa, fa
            d = e = xb - xa
        if abs(fc) < abs(fb):
            xa, xb, xc = xb, xc, xb
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * rtol * abs(xb) + 0.5 * xtol
        xm = 0.5 * (xc - xb)
        if abs(xm) <= tol or fb == 0.0:
            return xb
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if xa == xc:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (xb - xa) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        xa, fa = xb, fb
        xb += d if abs(d) > tol else (tol if xm >= 0.0 else -tol)
        fb = f(xb)
    return xb


def kl_brent(a, b, r, s, P):
    n, m = len(a), len(b)
    if P.capped:  # bracket of Lemma 3.13
        A0, B0 = sum(a), sum(b)
        L = max(math.log(B0 / A0), 0.0)
        Lp = max(math.log(A0 / B0), 0.0)
        th_hi = max(max(r), max(P.gam[j] * L - s[j] for j in range(m)))
        th_lo = min(-max(s), min(r[i] - P.lam[i] * Lp for i in range(n)))

        def G(t):
            u, v = uv_theta(t, a, b, r, s, P)
            return sum(u) - sum(v)

        theta = th_lo if th_lo >= th_hi else _brentq(G, th_lo, th_hi)
    else:
        # log domain to avoid overflow
        log = math.log
        log_a = [log(ai) for ai in a]
        log_b = [log(bj) for bj in b]

        def log_G(t):
            lr = logsumexp_list([log_a[i] + (t - r[i]) / P.lam[i] for i in range(n)])
            ls = logsumexp_list([log_b[j] - (t + s[j]) / P.gam[j] for j in range(m)])
            return lr - ls

        th_lo, th_hi, w = -1.0, 1.0, 1.0
        while log_G(th_lo) > 0.0:
            th_lo -= w
            w *= 2.0
        w = 1.0
        while log_G(th_hi) < 0.0:
            th_hi += w
            w *= 2.0
        theta = _brentq(log_G, th_lo, th_hi)

    u, v = uv_theta(theta, a, b, r, s, P)
    return u, v, theta


def separable(a, b, r, s, P):
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    r = [float(x) for x in r]
    s = [float(x) for x in s]

    if P.kind == 'tv':
        u, v, theta = tv(a, b, r, s, P)
    elif P.kind == 'quad':
        u, v, theta = quad(a, b, r, s, P)
    else:
        lam_u = all(math.isclose(x, P.lam[0], rel_tol=1e-12, abs_tol=1e-12) for x in P.lam)
        gam_u = all(math.isclose(x, P.gam[0], rel_tol=1e-12, abs_tol=1e-12) for x in P.gam)
        if lam_u and gam_u and not P.capped:
            u, v, theta, _ = kl_closed(a, b, r, s, P.lam[0], P.gam[0])
        elif lam_u and gam_u and P.capped and math.isclose(P.lam[0], P.gam[0], rel_tol=1e-12, abs_tol=1e-12):
            u, v, theta = kl(a, b, r, s, P.lam[0])
        else:
            u, v, theta = kl_brent(a, b, r, s, P)
    return u, v, theta, Phi(u, v, a, b, r, s, P)


def northwest(u, v, tol=1e-13):
    n, m = len(u), len(v)
    u_rem, v_rem = list(u), list(v)
    T = [[0.0] * m for _ in range(n)]
    i = j = 0
    while i < n and j < m:
        mv = u_rem[i] if u_rem[i] < v_rem[j] else v_rem[j]
        T[i][j] += mv
        u_rem[i] -= mv
        v_rem[j] -= mv
        if u_rem[i] <= tol:
            i += 1
        elif v_rem[j] <= tol:
            j += 1
        else:
            i += 1
    return T

# minorant optimization
def lagrangian(a, b, r, s, P, theta):
    n, m = len(a), len(b)
    if P.kind == 'tv':
        val = 0.0
        for i in range(n):
            slope_u = r[i] - P.lam[i] - theta
            ui = a[i] if slope_u < 0.0 else 0.0
            val += slope_u * ui + P.lam[i] * a[i]
        for j in range(m):
            slope_v = s[j] - P.gam[j] + theta
            vj = b[j] if slope_v < 0.0 else 0.0
            val += slope_v * vj + P.gam[j] * b[j]
        return val

    u, v = uv_theta(theta, a, b, r, s, P)
    val = 0.0
    for i in range(n):
        val += (r[i] - theta) * u[i] + P.lam[i] * phi_1(u[i], a[i], P.kind)
    for j in range(m):
        val += (s[j] + theta) * v[j] + P.gam[j] * phi_1(v[j], b[j], P.kind)
    return val


def c_transform(C, s):
    m = len(s)
    return [min(row[j] - s[j] for j in range(m)) for row in C]


def lbfgs_min(fun, s0, maxiter=300, m_mem=10, gtol=1e-7):
    m = len(s0)
    s = list(s0)
    f, g = fun(s)
    best_f, best_s = f, list(s)
    S_hist, Y_hist, Rho_hist = deque(maxlen=m_mem), deque(maxlen=m_mem), deque(maxlen=m_mem)
    H0 = 1.0
    nit = 0

    for it in range(maxiter):
        nit = it + 1
        gnorm = math.sqrt(dot(g, g))
        if gnorm <= gtol * max(1.0, math.sqrt(dot(s, s))):
            break

        q = list(g)
        k_len = len(S_hist)
        alphas = [0.0] * k_len
        for idx in range(k_len - 1, -1, -1):
            a_i = Rho_hist[idx] * dot(S_hist[idx], q)
            alphas[idx] = a_i
            yi = Y_hist[idx]
            for j in range(m):
                q[j] -= a_i * yi[j]

        z = [H0 * q[j] for j in range(m)]
        for idx in range(k_len):
            b_i = Rho_hist[idx] * dot(Y_hist[idx], z)
            diff = alphas[idx] - b_i
            si = S_hist[idx]
            for j in range(m):
                z[j] += si[j] * diff

        d = [-z[j] for j in range(m)]
        gd = dot(g, d)
        if gd >= 0.0:
            S_hist.clear(); Y_hist.clear(); Rho_hist.clear()
            d = [-g[j] for j in range(m)]
            gd = -dot(g, g)
            if gd == 0.0:
                break

        step = 1.0
        accepted = False
        while step >= 1e-12:
            s_new = [s[j] + step * d[j] for j in range(m)]
            f_new, g_new = fun(s_new)
            if f_new < best_f:
                best_f, best_s = f_new, list(s_new)
            if f_new <= f + 1e-4 * step * gd:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        sk = [s_new[j] - s[j] for j in range(m)]
        yk = [g_new[j] - g[j] for j in range(m)]
        sy = dot(sk, yk)
        yy = dot(yk, yk)
        if sy > 1e-12 * math.sqrt(dot(sk, sk) * yy):
            S_hist.append(sk)
            Y_hist.append(yk)
            Rho_hist.append(1.0 / sy)
            H0 = sy / yy
        s, f, g = s_new, f_new, g_new

    return best_s, best_f, nit


def optimize_minorant(C, a, b, P, taus=(1e-1, 1e-2, 1e-3, 1e-4), maxiter=300, verbose=False):
    if P.kind not in ('quad', 'kl'):
        raise ValueError("only 'quad' and 'kl' are supported")
    n, m = len(a), len(b)
    scale = _median([abs(C[i][j]) for i in range(n) for j in range(m)]) + 1e-12
    c_mean = sum(C[i][j] for i in range(n) for j in range(m)) / (n * m)
    s = [sum(C[i][j] for i in range(n)) / n - 0.5 * c_mean for j in range(m)]

    exp, log = math.exp, math.log
    for tau_rel in taus:
        tau = tau_rel * scale
        inv_tau = 1.0 / tau

        def fun(sv):
            r_tau = [0.0] * n
            P_soft = [None] * n
            for i in range(n):
                Ci = C[i]
                row = [-(Ci[j] - sv[j]) * inv_tau for j in range(m)]
                mx = max(row)
                exps = [exp(x - mx) for x in row]
                se = sum(exps)
                inv_se = 1.0 / se
                P_soft[i] = [e * inv_se for e in exps]
                r_tau[i] = -tau * (mx + log(se))

            u, v, _, val = separable(a, b, r_tau, sv, P)
            g_neg = [0.0] * m
            for i in range(n):
                ui, pi = u[i], P_soft[i]
                if ui != 0.0:
                    for j in range(m):
                        g_neg[j] += ui * pi[j]
            for j in range(m):
                g_neg[j] -= v[j]
            return -val, g_neg

        s, best_neg, nit = lbfgs_min(fun, s, maxiter=maxiter)
        if verbose:
            print(f"  tau/scale={tau_rel:g}  bound={-best_neg:.8f}  iters={nit}")

    r = c_transform(C, s)
    u, v, theta, _ = separable(a, b, r, s, P)
    lb = lagrangian(a, b, r, s, P, theta)
    return r, s, u, v, theta, lb


def balanced_ot(u, v, C, max_pivots=100000):
    n, m = len(u), len(v)
    su, sv = sum(u), sum(v)
    if su <= 0.0 or sv <= 0.0:
        return [[0.0] * m for _ in range(n)]

    v_ot = [x * (su / sv) for x in v]
    u_ot = list(u)

    T = [[0.0] * m for _ in range(n)]
    adj = [set() for _ in range(n + m)]

    i = j = 0
    ru, rv = u_ot[0], v_ot[0]
    while True:
        flow = ru if ru < rv else rv
        T[i][j] = flow
        adj[i].add(n + j)
        adj[n + j].add(i)
        ru -= flow
        rv -= flow
        if i == n - 1 and j == m - 1:
            break
        if i == n - 1:
            j += 1; rv = v_ot[j]
        elif j == m - 1:
            i += 1; ru = u_ot[i]
        elif ru <= rv:
            i += 1; ru = u_ot[i]
        else:
            j += 1; rv = v_ot[j]

    scale_c = max(1.0, max(abs(C[ri][cj]) for ri in range(n) for cj in range(m)))
    rc_tol = -1e-11 * scale_c

    zero_pivots = 0
    for _ in range(max_pivots):
        p = [0.0] * n
        q = [0.0] * m
        vis = [False] * (n + m)
        vis[0] = True
        bfs = deque([0])
        while bfs:
            nd = bfs.popleft()
            if nd < n:
                pnd, Cnd = p[nd], C[nd]
                for nb in adj[nd]:
                    if not vis[nb]:
                        vis[nb] = True
                        q[nb - n] = Cnd[nb - n] - pnd
                        bfs.append(nb)
            else:
                jj = nd - n
                qjj = q[jj]
                for nb in adj[nd]:
                    if not vis[nb]:
                        vis[nb] = True
                        p[nb] = C[nb][jj] - qjj
                        bfs.append(nb)

        ei = ej = -1
        best_rc = rc_tol
        bland = zero_pivots > 8
        for ri in range(n):
            Ci, pi, adj_ri = C[ri], p[ri], adj[ri]
            for cj in range(m):
                if (n + cj) in adj_ri:
                    continue
                rc = Ci[cj] - pi - q[cj]
                if rc < rc_tol:
                    if bland:
                        ei, ej = ri, cj
                        break
                    if rc < best_rc:
                        best_rc = rc
                        ei, ej = ri, cj
            if bland and ei != -1:
                break

        if ei == -1:
            break

        parent = [-1] * (n + m)
        parent[ei] = ei
        target = n + ej
        bfs = deque([ei])
        while bfs:
            cur = bfs.popleft()
            if cur == target:
                break
            for nb in adj[cur]:
                if parent[nb] == -1:
                    parent[nb] = cur
                    bfs.append(nb)

        path = []
        cur = target
        while cur != ei:
            path.append(cur)
            cur = parent[cur]
        path.append(ei)
        path.reverse()

        theta_piv = math.inf
        leave_idx = -1
        for k in range(0, len(path) - 1, 2):
            val = T[path[k]][path[k + 1] - n]
            if val < theta_piv:
                theta_piv = val
                leave_idx = k

        zero_pivots = (zero_pivots + 1) if theta_piv <= 1e-15 else 0

        T[ei][ej] += theta_piv
        for k in range(len(path) - 1):
            a_nd, b_nd = path[k], path[k + 1]
            if k % 2 == 0:
                nv = T[a_nd][b_nd - n] - theta_piv
                T[a_nd][b_nd - n] = nv if nv > 0.0 else 0.0
            else:
                T[b_nd][a_nd - n] += theta_piv

        li, lj = path[leave_idx], path[leave_idx + 1] - n
        T[li][lj] = 0.0
        adj[li].remove(n + lj)
        adj[n + lj].remove(li)
        adj[ei].add(n + ej)
        adj[n + ej].add(ei)

    return T


def recover_plan(C, a, b, P, **kw):
    r, s, u, v, theta, lb = optimize_minorant(C, a, b, P, **kw)
    T = balanced_ot(u, v, C)
    ub = F_C(T, C, a, b, P)
    delta = max(ub - lb, 0.0)
    if P.kind == 'quad':
        mu = 2.0 * min(min(P.lam), min(P.gam))
    else:
        mu = min(min(P.lam[i] / a[i] for i in range(len(a))),
                 min(P.gam[j] / b[j] for j in range(len(b))))
    return dict(
        T=T, r=r, s=s, u=u, v=v, theta=theta,
        lower=lb, upper=ub, gap=delta,
        marg_bound=math.sqrt(2.0 * delta / mu),
    )

def _ask_int(prompt, min_val=1):
    while True:
        try:
            v = int(input(prompt).strip())
            if v >= min_val:
                return v
            print(f"  Enter an integer >= {min_val}.")
        except ValueError:
            print("  Invalid integer.")


def _ask_floats(prompt, length, allow_single=False, positive_only=False):
    while True:
        raw = input(prompt).replace(",", " ").strip().split()
        try:
            vals = [float(x) for x in raw]
        except ValueError:
            print("  Enter real numbers separated by spaces or commas.")
            continue
        if allow_single and len(vals) == 1:
            vals = vals * length
        if len(vals) != length:
            need = f"{length} numbers (or a single shared one)" if allow_single else f"exactly {length} numbers"
            print(f"  Got {len(vals)} numbers, need {need}.")
            continue
        if positive_only and any(x <= 0.0 for x in vals):
            print("  Values must be > 0.")
            continue
        return vals


def _ask_penalty(allow_uncapped=False, allow_tv=True):
    kinds = ('tv', 'quad', 'kl') if allow_tv else ('quad', 'kl')
    msg = "('tv', 'quad', 'kl')" if allow_tv else "('quad', 'kl')"
    while True:
        kind = input(f"Penalty {msg} [default kl]: ").strip().lower() or 'kl'
        if kind in kinds:
            break
        print(f"  Choose one of {msg}.")
    capped = True
    if allow_uncapped and kind == 'kl':
        c = input("Upper bounds u <= a, v <= b? (y/n) [default y]: ").strip().lower()
        if c == 'n':
            capped = False
    return kind, capped


def _print_plan(T):
    n, m = len(T), len(T[0])
    nz = [(i, j, T[i][j]) for i in range(n) for j in range(m) if T[i][j] > 1e-12]
    print(f"  Positive entries: {len(nz)}")
    for i, j, val in nz[:20]:
        print(f"    supply {i + 1} -> demand {j + 1}: {val:.6g}")
    if len(nz) > 20:
        print(f"    ... ({len(nz) - 20} more)")


def run_demo():
    rng = random.Random(1)
    print("\n1) Separable cost, n=5, m=6")
    n, m = 5, 6
    a = [float(rng.randint(50, 149)) for _ in range(n)]
    b = [float(rng.randint(50, 149)) for _ in range(m)]
    r = [rng.uniform(0.5, 3.0) for _ in range(n)]
    s = [rng.uniform(0.5, 3.0) for _ in range(m)]
    for kind, lam, gam in [('tv', 4.0, 4.0), ('quad', 0.02, 0.02), ('kl', 1.5, 1.5), ('kl', 1.5, 0.8)]:
        P = m_penalty(kind, lam, gam, n, m)
        u, v, th, val = separable(a, b, r, s, P)
        lb = lagrangian(a, b, r, s, P, th)
        print(f"{kind:5s} lam={lam} gam={gam}: Alg1={val:.8f}  LB={lb:.8f}  "
              f"|sum u - sum v|={abs(sum(u) - sum(v)):.1e}")

    print("\n2) KL closed form")
    P0 = m_penalty('kl', 1.0, 1.0, n, m, capped=False)
    u, v, th, val = separable(a, b, r, s, P0)
    A = sum(a[i] * math.exp(-r[i]) for i in range(n))
    B = sum(b[j] * math.exp(-s[j]) for j in range(m))
    print(f"no caps : val={val:.10f}  formula (3.2)={sum(a)+sum(b)-2*math.sqrt(A*B):.10f}")

    Pc = m_penalty('kl', 1.0, 1.0, n, m, capped=True)
    r2 = [rng.uniform(-1.0, 4.0) for _ in range(n)]
    s2 = [rng.uniform(-1.0, 4.0) for _ in range(m)]
    ue, ve, the = kl(a, b, r2, s2, 1.0)
    ub, vb, thb = kl_brent(a, b, r2, s2, Pc)
    print(f"with caps: exact={Phi(ue,ve,a,b,r2,s2,Pc):.12f}  brent={Phi(ub,vb,a,b,r2,s2,Pc):.12f}  "
          f"|theta_exact-theta_brent|={abs(the-thb):.1e}")

    print("\n3) Non-separable cost")
    n, m = 6, 7
    a = [float(rng.randint(50, 149)) for _ in range(n)]
    b = [float(rng.randint(50, 149)) for _ in range(m)]
    r = [rng.uniform(0.0, 3.0) for _ in range(n)]
    s = [rng.uniform(0.0, 3.0) for _ in range(m)]
    C = [[r[i] + s[j] + 0.5 * rng.random() for j in range(m)] for i in range(n)]
    for kind, lam in [('quad', 0.01), ('kl', 1.0)]:
        P = m_penalty(kind, lam, lam, n, m)
        out = recover_plan(C, a, b, P)
        # check gap == sum((C_ij - r_i - s_j) * T_ij)
        w_rho = sum((C[i][j] - out['r'][i] - out['s'][j]) * out['T'][i][j]
                    for i in range(n) for j in range(m))
        print(f"{kind:5s}: lower={out['lower']:.6f}  F_C(plan)={out['upper']:.6f}  "
              f"gap={out['gap']:.2e}  W_rho={w_rho:.2e}  ||marg err||_2<={out['marg_bound']:.2e}")


def main():
    while True:
        print("  1. Separable cost C_ij = r_i + s_j")
        print("  2. General cost matrix C")
        print("  3. Run demo")
        print("  0. Quit")
        ch = input("Choose (0/1/2/3): ").strip()

        if ch == '0':
            break
        elif ch == '3':
            run_demo()
        elif ch == '1':
            n = _ask_int("Number of supply points n: ")
            m = _ask_int("Number of demand points m: ")
            a = _ask_floats(f"a ({n} numbers > 0): ", n, positive_only=True)
            b = _ask_floats(f"b ({m} numbers > 0): ", m, positive_only=True)
            kind, capped = _ask_penalty(allow_uncapped=True, allow_tv=True)
            lam = _ask_floats(f"lambda ({n} numbers or one, > 0): ", n, allow_single=True, positive_only=True)
            gam = _ask_floats(f"gamma ({m} numbers or one, > 0): ", m, allow_single=True, positive_only=True)
            r = _ask_floats(f"r ({n} numbers): ", n)
            s = _ask_floats(f"s ({m} numbers): ", m)

            P = m_penalty(kind, lam, gam, n, m, capped=capped)
            t0 = time.perf_counter()
            u, v, theta, val = separable(a, b, r, s, P)
            lb = lagrangian(a, b, r, s, P, theta)
            dt = (time.perf_counter() - t0) * 1000.0

            print(f"\nResult ({dt:.3f} ms)")
            print(f"  value = {val:.8f},  lagrangian = {lb:.8f},  theta = {theta:.8f}")
            print(f"  u = {[round(x, 6) for x in u]}")
            print(f"  v = {[round(x, 6) for x in v]}")
            if input("Build a plan by the northwest corner rule? (y/n) [y]: ").strip().lower() != 'n':
                _print_plan(northwest(u, v))

        elif ch == '2':
            n = _ask_int("Number of supply points n: ")
            m = _ask_int("Number of demand points m: ")
            a = _ask_floats(f"a ({n} numbers > 0): ", n, positive_only=True)
            b = _ask_floats(f"b ({m} numbers > 0): ", m, positive_only=True)
            kind, _ = _ask_penalty(allow_uncapped=False, allow_tv=False)
            lam = _ask_floats(f"lambda ({n} numbers or one, > 0): ", n, allow_single=True, positive_only=True)
            gam = _ask_floats(f"gamma ({m} numbers or one, > 0): ", m, allow_single=True, positive_only=True)
            print(f"Cost matrix C ({n} rows of {m} numbers):")
            C = [_ask_floats(f"  row {i + 1}: ", m) for i in range(n)]

            P = m_penalty(kind, lam, gam, n, m, capped=True)
            t0 = time.perf_counter()
            out = recover_plan(C, a, b, P, verbose=True)
            dt = (time.perf_counter() - t0) * 1000.0

            print(f"\nResult ({dt:.3f} ms)")
            print(f"  lower bound = {out['lower']:.8f}")
            print(f"  upper bound = {out['upper']:.8f}")
            print(f"  certified gap = {out['gap']:.4e}")
            print(f"  ||marg err||_2 <= {out['marg_bound']:.4e}")
            print(f"  u = {[round(x, 6) for x in out['u']]}")
            print(f"  v = {[round(x, 6) for x in out['v']]}")
            _print_plan(out['T'])
        else:
            print("  Invalid choice.")


if __name__ == "__main__":
    main()
