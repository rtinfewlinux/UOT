import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import json
import math
import platform
import sys
import time
import tracemalloc
import warnings
from multiprocessing import Pool

import numpy as np

from . import config as CH
from . import data as D
from . import baselines as O
from . import solvers as L

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
warnings.filterwarnings('ignore')


def _timed(f, reps):
    param = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = f()
        param.append(time.perf_counter() - t0)
    return res, float(np.median(param))


def _rel(x, y):
    return abs(x - y) / max(1.0, abs(y))


def _penalty_for(inst, kind, capped, target, r=None, s=None, uniform=False):
    n, m = len(inst['a']), len(inst['b'])
    if r is None:
        r, s = D.additive_split(inst['C'])
    lw = np.ones(n) if uniform else inst['lam_t']
    gw = np.ones(m) if uniform else inst['gam_t']
    k = L.calibrate_kappa(inst['a'], inst['b'], r, s, kind, lw, gw, capped, target)
    return L.make_penalty(kind, k * lw, k * gw, n, m, capped), k


def _northwest(u, v):
    n, m = len(u), len(v)
    T = np.zeros((n, m))
    ur, vr = u.copy(), v.copy()
    i = j = 0
    while i < n and j < m:
        x = min(ur[i], vr[j])
        T[i, j] += x
        ur[i] -= x
        vr[j] -= x
        if ur[i] <= 1e-13:
            i += 1
        elif vr[j] <= 1e-13:
            j += 1
        else:
            i += 1
    return T


# ---------------- E1 ----------------

def exp_E1(seed, _=None):
    c = CH.E1
    inst = D.make_instance('A', c['n'], c['m'], 0, seed)
    a, b, r, s, C = inst['a'], inst['b'], inst['r'], inst['s'], inst['C']
    rows = []
    for kind, capped in c['penalties']:
        P, k = _penalty_for(inst, kind, capped, CH.BETA_TARGET, r, s)
        u, v, th, val = L.solve_separable(a, b, r, s, P)
        ref = O.clarabel_P(C, a, b, P)
        refR = O.clarabel_R(a, b, r, s, P)
        T = _northwest(u, v)
        rows.append(dict(check='reduction', penalty=kind, caps=capped,
                         err_P=_rel(ref['value'], val) if ref['ok'] else math.nan,
                         err_R=_rel(refR['value'], val) if refR['ok'] else math.nan,
                         err_NW=_rel(L.F_C(T, C, a, b, P), val)))
        if kind in ('tv', 'quad'):
            # Proposition 3.4: find the threshold kappa0 and test both sides
            w = (lambda kk: kk * inst['lam_t']) if kind == 'tv' else (lambda kk: 2 * kk * inst['lam_t'] * a)
            z = (lambda kk: kk * inst['gam_t']) if kind == 'tv' else (lambda kk: 2 * kk * inst['gam_t'] * b)
            dk = lambda kk: (w(kk) - r).max() + (z(kk) - s).max()
            lo, hi = 0.0, 1.0
            while dk(hi) <= 0:
                hi *= 2.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if dk(mid) <= 0 else (lo, mid)
            for factor, predicted in ((1 - 1e-3, True), (1 + 1e-3, False)):
                kk = lo * factor
                P0 = L.make_penalty(kind, kk * inst['lam_t'], kk * inst['gam_t'], len(a), len(b), True)
                ref0 = O.clarabel_P(C, a, b, P0)
                is_zero = ref0['ok'] and ref0['T'].sum() <= 1e-6 * a.sum()
                rows.append(dict(check='zero_transport', penalty=kind, predicted=predicted, observed=is_zero,
                                 correct=bool(predicted == is_zero)))
    # closed form and Proposition 3.9(b)
    for lam in (0.5, 2.0, 8.0):
        P = L.make_penalty('kl', lam, lam, len(a), len(b), False)
        v1 = L.solve_separable(a, b, r, s, P)[3]
        v2 = L.solve_separable(a, b, r, s, P, method='brent')[3]
        rows.append(dict(check='kl_closed', lam=lam, err=_rel(v1, v2)))
        P = L.make_penalty('kl', lam, lam, len(a), len(b), True)
        v1 = L.solve_separable(a, b, r, s, P)[3]
        v2 = L.solve_separable(a, b, r, s, P, method='brent')[3]
        rows.append(dict(check='kl_exact', lam=lam, err=_rel(v1, v2)))
    return rows


# ---------------- E2 ----------------

def exp_E2(seed, n):
    inst = D.make_A_separable(n, n, seed)
    a, b, r, s = inst['a'], inst['b'], inst['r'], inst['s']
    rows = []
    for kind in CH.E2['penalties']:
        methods = {'tv': ['default', 'median'], 'quad': ['default', 'median'],
                   'kl': ['default', 'newton']}[kind]
        P, _ = _penalty_for(inst, kind, True, CH.BETA_TARGET, r, s)
        base = None
        for method in methods:
            res, t = _timed(lambda: L.solve_separable(a, b, r, s, P, method=method), CH.TIMING_REPS)
            base = res[3] if base is None else base
            rows.append(dict(penalty=kind, method=method, t=t, err=_rel(res[3], base)))
        if n <= CH.E2['clarabel_max']:
            ref0 = O.clarabel_R(a, b, r, s, P)
            rows.append(dict(penalty=kind, method='clarabel', t=ref0.get('t', math.nan),
                             err=_rel(ref0['value'], base) if ref0['ok'] else math.nan))
    # KL with uniform weights lam = gam: exact (3.9b) against Brent
    P, _ = _penalty_for(dict(inst, lam_t=np.ones(n), gam_t=np.ones(n)), 'kl', True, CH.BETA_TARGET, r, s)
    res1, t1 = _timed(lambda: L.solve_separable(a, b, r, s, P), CH.TIMING_REPS)
    res2, t2 = _timed(lambda: L.solve_separable(a, b, r, s, P, method='brent'), CH.TIMING_REPS)
    rows.append(dict(penalty='kl_uniform', method='exact', t=t1, err=0.0))
    rows.append(dict(penalty='kl_uniform', method='brent', t=t2, err=_rel(res2[3], res1[3])))
    P = L.make_penalty('kl', P.lam[0], P.lam[0], n, n, False)
    res1, t1 = _timed(lambda: L.solve_separable(a, b, r, s, P), CH.TIMING_REPS)
    res2, t2 = _timed(lambda: L.solve_separable(a, b, r, s, P, method='brent'), CH.TIMING_REPS)
    rows.append(dict(penalty='kl_uncapped', method='closed', t=t1, err=0.0))
    rows.append(dict(penalty='kl_uncapped', method='brent', t=t2, err=_rel(res2[3], res1[3])))
    return rows


def exp_E2_stability(seed, _=None):
    n = CH.E2['stability_n']
    inst = D.make_A_separable(n, n, seed)
    a, b, r, s = inst['a'], inst['b'], inst['r'], inst['s']
    P0, k0 = _penalty_for(dict(inst, lam_t=np.ones(n), gam_t=np.ones(n)), 'kl', True, CH.BETA_TARGET, r, s)
    rows = []
    for factor in CH.E2['stability_kappa']:
        lam = k0 * factor * float(np.median(r))
        P = L.make_penalty('kl', lam, lam, n, n, True)
        u1, v1, th1, g1 = L.solve_separable(a, b, r, s, P)
        u2, v2, th2, g2 = L.solve_separable(a, b, r, s, P, method='brent')
        finite = bool(np.isfinite(g1) and np.isfinite(u1).all())
        rows.append(dict(factor=factor, finite=finite, err=_rel(g1, g2),
                         resid_G=abs(u1.sum() - v1.sum()) / max(1.0, u1.sum())))
    return rows


# ---------------- E3 ----------------

def _certificate_row(C, a, b, P, ref, res, name):
    opt = ref['value'] if ref and ref.get('ok') else math.nan
    beta = res['u'].sum()
    d = dict(method=name, upper=res['upper'], lower=res['lower'], opt=opt)
    d['cert_gap'] = (res['upper'] - res['lower']) / abs(res['upper'])
    d['true_gap'] = (res['upper'] - opt) / abs(opt) if opt == opt else math.nan
    d['lb_valid'] = bool(res['lower'] <= opt + 1e-7 * abs(opt)) if opt == opt else None
    d['t'] = res['t_total']
    if name == 'minorant':
        delta = max(res['upper'] - res['lower'], 0.0)
        d['W_rho'] = res['W_rho'] / abs(res['upper'])
        d['identity_err'] = res['identity_gap'] / abs(res['upper'])
        d['t_minorant'] = res['t_minorant']
        d['t_plan'] = res['t_plan']
        if P.capped:
            d['marg_bound'] = math.sqrt(2 * delta / L.penalty_mu(a, b, P)) / beta
        if ref and ref.get('ok'):
            us, vs = ref['T'].sum(1), ref['T'].sum(0)
            d['marg_err'] = math.sqrt(((res['u'] - us) ** 2).sum() + ((res['v'] - vs) ** 2).sum()) / beta
            d['bregman'] = float(P.lam @ L.bregman(us, res['u'], P.kind) + P.gam @ L.bregman(vs, res['v'], P.kind))
            d['delta'] = delta
            d['bregman_ok'] = bool(d['bregman'] <= delta * (1 + 1e-6) + 1e-9)
    else:
        d['eps_rel'] = res['eps'] / float(np.median(C))
        d['apriori_bound'] = 2 * res['eps'] * min(a.sum(), b.sum()) / abs(res['upper'])
    return d


def _run_E3_instance(family, param, n, kind, capped, seed, target=CH.BETA_TARGET, track_memory=False):
    inst = D.make_instance(family, n, n, param, seed)
    C, a, b = inst['C'], inst['a'], inst['b']
    P, k = _penalty_for(inst, kind, capped, target)
    ref = O.clarabel_P(C, a, b, P) if n <= CH.N_REFERENCE else None
    f = L.additive_fit(C, a, b, P)
    if track_memory:
        tracemalloc.start()
    res = L.recover(C, a, b, P)
    peak = tracemalloc.get_traced_memory()[1] / 2**20 if track_memory else math.nan
    if track_memory:
        tracemalloc.stop()
    eps_rel = f['eps'] / float(np.median(C))
    rows = [_certificate_row(C, a, b, P, ref, f, 'fit'), _certificate_row(C, a, b, P, ref, res, 'minorant')]
    for d in rows:
        d.update(kappa=k, eps_med=eps_rel, beta_ratio=res['u'].sum() / min(a.sum(), b.sum()),
                 t_clarabel=ref.get('t', math.nan) if ref else math.nan)
    rows[1]['memory_MB'] = peak
    return rows


def exp_E3a(seed, cfg):
    family, param, kind, capped = cfg
    return _run_E3_instance(family, param, CH.E3A['n'], kind, capped, seed)


def exp_E3b(seed, cfg):
    family, param, n, kind, capped = cfg
    return _run_E3_instance(family, param, n, kind, capped, seed, track_memory=True)


# ---------------- E4 ----------------

def exp_E4(seed, cfg):
    family, param, n = cfg
    inst = D.make_instance(family, n, n, param, seed)
    C, a, b = inst['C'], inst['a'], inst['b']
    P, k = _penalty_for(inst, 'kl', False, CH.BETA_TARGET, uniform=True)
    lam = float(P.lam[0])
    rows = []
    res = L.recover(C, a, b, P)
    lb = res['lower']
    rows.append(dict(method='ours', value=res['upper'], t=res['t_total'], lower=lb))
    for name, f in (('pot_mm', O.pot_mm), ('pot_lbfgsb', O.pot_lbfgsb), ('pot_sinkhorn', O.pot_sinkhorn)):
        if n > CH.E4['max_size'][name]:
            continue
        try:
            T, t = f(C, a, b, lam)
            g = L.F_C(T, C, a, b, P) if np.isfinite(T).all() else math.nan
        except Exception:
            g, t = math.nan, math.nan
        rows.append(dict(method=name, value=g, t=t, lower=lb))
    if n <= CH.E4['max_size']['clarabel']:
        ref0 = O.clarabel_P(C, a, b, P)
        rows.append(dict(method='clarabel', value=ref0.get('value', math.nan), t=ref0.get('t', math.nan), lower=lb))
    for d in rows:
        d['cert_gap'] = (d['value'] - lb) / abs(lb) if d['value'] == d['value'] else math.nan
        d['lam'] = lam
    return rows


# ---------------- E6, E7 ----------------

def exp_E6(seed, cfg):
    family, param, level, kind, capped = cfg
    return _run_E3_instance(family, param, CH.E6['n'], kind, capped, seed, target=level)


def exp_E7(seed, cfg):
    family, param, kind, capped = cfg
    n = CH.E7['n']
    inst = D.make_instance(family, n, n, param, seed)
    C, a, b = inst['C'], inst['a'], inst['b']
    P, k = _penalty_for(inst, kind, capped, CH.BETA_TARGET)
    ref = O.clarabel_P(C, a, b, P)
    rows = []
    for init in CH.E7['inits']:
        for tau_final in CH.E7['tau_final']:
            res = L.recover(C, a, b, P, taus=L.tau_schedule(tau_final), init=init)
            d = _certificate_row(C, a, b, P, ref, res, 'minorant')
            d.update(init=init, tau_final=tau_final)
            rows.append(d)
    return rows


# ---------------- scheduling ----------------

def _jobs_for(exp, seeds, quick, large):
    has_D = D.have_road_data()
    keep_family = lambda family: family != 'D' or has_D
    v = []
    if exp == 'E1':
        v = [(s, None) for s in seeds]
    elif exp == 'E2':
        sizes = [10**3, 10**4] if quick else CH.E2['sizes']
        v = [(s, n) for n in sizes for s in seeds]
    elif exp == 'E2s':
        v = [(s, None) for s in seeds]
    elif exp == 'E3a':
        for family, params in CH.PARAMS.items():
            if not keep_family(family):
                continue
            for param in params:
                for kind, cp in CH.E3A['penalties']:
                    v += [(s, (family, param, kind, cp)) for s in seeds]
    elif exp == 'E3b':
        sizes = [100, 200] if quick else CH.E3B['sizes'] + (CH.E3B['extra'] if large else [])
        for family, param in CH.E3B['settings']:
            if not keep_family(family):
                continue
            for n in sizes:
                for kind, cp in CH.E3B['penalties']:
                    v += [(s, (family, param, n, kind, cp)) for s in seeds]
    elif exp == 'E4':
        sizes = [100] if quick else CH.E4['sizes']
        for family, param in CH.E4['settings']:
            if not keep_family(family):
                continue
            v += [(s, (family, param, n)) for n in sizes for s in seeds]
    elif exp == 'E6':
        for family, param in CH.E6['settings']:
            for level in CH.E6['targets']:
                for kind, cp in CH.E6['penalties']:
                    v += [(s, (family, param, level, kind, cp)) for s in seeds]
    elif exp == 'E7':
        for family, param in CH.E7['settings']:
            for kind, cp in CH.E7['penalties']:
                v += [(s, (family, param, kind, cp)) for s in seeds]
    if not has_D and exp in ('E3a', 'E3b', 'E4'):
        print('  [warning] NY road network not found, family D is skipped')
    return v


EXPERIMENTS = {'E1': exp_E1, 'E2': exp_E2, 'E2s': exp_E2_stability, 'E3a': exp_E3a, 'E3b': exp_E3b,
       'E4': exp_E4, 'E6': exp_E6, 'E7': exp_E7}


def _key(exp, job):
    return f"{exp}|{job[1]}|{job[0]}"


def _work(pack):
    exp, job, quick = pack
    if quick:
        _shrink()
    t0 = time.perf_counter()
    try:
        rows = EXPERIMENTS[exp](job[0], job[1])
        error = None
    except Exception as e:
        rows, error = [], f"{type(e).__name__}: {e}"[:200]
    for d in rows:
        d.update(exp=exp, seed=job[0], config=str(job[1]), key=_key(exp, job))
    return _key(exp, job), rows, error, time.perf_counter() - t0


def _shrink():
    CH.E1['n'], CH.E1['m'] = 12, 15
    CH.E3A['n'] = CH.E6['n'] = CH.E7['n'] = 60
    CH.N_REFERENCE = 200
    CH.TIMING_REPS = 2
    CH.E2['stability_n'] = 2000
    CH.E7['tau_final'] = [3e-3, 3e-4]


def _load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    done.add(json.loads(line)['key'])
                except Exception:
                    pass
    return done


def _write_environment():
    import scipy
    import ot
    info = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
              pot=ot.__version__, os=platform.platform(), cpu=platform.processor(),
              cores=os.cpu_count())
    try:
        import cvxpy
        import clarabel
        info.update(cvxpy=cvxpy.__version__, clarabel=clarabel.__version__)
    except Exception:
        pass
    try:
        import psutil
        info['ram_GB'] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    with open(os.path.join(RESULTS, 'environment.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)


def _parse_seeds(x):
    out = []
    for p in x.split(','):
        if '-' in p:
            u, v = p.split('-')
            out += list(range(int(u), int(v) + 1))
        else:
            out.append(int(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='E1,E2,E2s,E3a,E3b,E4,E6,E7')
    ap.add_argument('--seeds', default='0-29')
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument('--quick', action='store_true', help='smoke test with small sizes and 2 seeds')
    ap.add_argument('--large', action='store_true', help='add n = 10000 to E3b')
    args = ap.parse_args()
    seeds = [0, 1] if args.quick else _parse_seeds(args.seeds)
    if args.quick:
        _shrink()
    outdir = os.path.join(RESULTS, 'quick') if args.quick else RESULTS
    os.makedirs(outdir, exist_ok=True)
    _write_environment()
    for exp in args.exp.split(','):
        path = os.path.join(outdir, f'{exp}.jsonl')
        done = _load_done(path)
        job = [v for v in _jobs_for(exp, seeds, args.quick, args.large) if _key(exp, v) not in done]
        print(f'{exp}: {len(job)} jobs ({len(done)} already done), {args.jobs} workers')
        if not job:
            continue
        t0 = time.perf_counter()
        with open(path, 'a', encoding='utf-8') as f, Pool(args.jobs) as pool:
            for i, (key, rows, error, t) in enumerate(pool.imap_unordered(_work, [(exp, v, args.quick) for v in job]), 1):
                if error:
                    print(f'  error {key}: {error}')
                    continue
                for d in rows:
                    f.write(json.dumps(d, default=float) + '\n')
                f.flush()
                if i % max(1, len(job) // 20) == 0 or i == len(job):
                    elapsed = time.perf_counter() - t0
                    print(f'  {i}/{len(job)}  {elapsed / 60:.1f} min elapsed, about {elapsed / i * (len(job) - i) / 60:.1f} min left')


if __name__ == '__main__':
    main()
