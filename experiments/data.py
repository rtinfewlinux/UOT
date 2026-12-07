import gzip
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
FILE_NY = os.path.join(DATA_DIR, 'USA-road-d.NY.gr.gz')

FAMILY_CODE = {'A': 1, 'B1': 2, 'B2': 3, 'C1': 4, 'C2': 5, 'D': 6}


def rng_for(seed, family, n, param):
    pcode = int(round(1000 * float(param))) if param != 'all' else 999999
    return np.random.default_rng(np.random.SeedSequence([int(seed), FAMILY_CODE[family], int(n), pcode]))


def masses(rng, n, m):
    return rng.integers(50, 150, n).astype(float), rng.integers(50, 150, m).astype(float)


def base_weights(rng, n, m, sigma=0.5):
    return np.exp(sigma * rng.standard_normal(n)), np.exp(sigma * rng.standard_normal(m))


def family_A(rng, n, m):
    p = rng.uniform(0.0, 10.0, (n, 2))
    q = rng.uniform(-10.0, 0.0, (m, 2))
    r = np.abs(p).sum(1)
    s = np.abs(q).sum(1)
    return r[:, None] + s[None, :], r, s


def family_B1(rng, n, m, sigma):
    _, r, s = family_A(rng, n, m)
    R = r[:, None] + s[None, :]
    return R + sigma * np.median(R) * rng.uniform(0.0, 1.0, (n, m))


def family_B2(rng, n, m, delta):
    p = rng.uniform(0.0, 10.0, (n, 2))
    q = rng.uniform(delta - 10.0, delta, (m, 2))
    return np.abs(p[:, None, :] - q[None, :, :]).sum(2)


def _two_grids(rng, k, w=30):
    sz = w * w
    rows, cols, wts = [], [], []

    def edge(x, y):
        rows.extend([x, y])
        cols.extend([y, x])
        d = rng.uniform(0.5, 1.5)
        wts.extend([d, d])

    for base in (0, sz):
        for x in range(w):
            for y in range(w):
                i = base + x * w + y
                if x + 1 < w:
                    edge(i, i + w)
                if y + 1 < w:
                    edge(i, i + 1)
    for t in range(k):
        y = int((t + 0.5) * w / k)
        edge((w - 1) * w + y, sz + y)
    return csr_matrix((wts, (rows, cols)), shape=(2 * sz, 2 * sz)), sz


def family_C1(rng, n, m, k):
    G, sz = _two_grids(rng, int(k))
    src = rng.integers(0, sz, n)
    dst = sz + rng.integers(0, sz, m)
    return _distances(G, src, dst)


def family_C2(rng, n, m, K):
    K = int(K)
    p = rng.uniform(0.0, 10.0, (n, 2))
    q = rng.uniform(20.0, 30.0, (m, 2))
    h = np.column_stack((rng.uniform(12.0, 18.0, K), rng.uniform(0.0, 10.0, K)))
    handling = rng.uniform(0.0, 2.0, K)
    d1 = np.linalg.norm(p[:, None, :] - h[None, :, :], axis=2)
    d2 = np.linalg.norm(q[:, None, :] - h[None, :, :], axis=2)
    C = np.full((n, m), np.inf)
    for t in range(K):
        np.minimum(C, d1[:, t, None] + handling[t] + d2[None, :, t], out=C)
    return C


def _distances(G, src, dst, chunk=64):
    sources, inv = np.unique(src, return_inverse=True)
    D = np.empty((len(sources), len(dst)))
    for k in range(0, len(sources), chunk):
        d = dijkstra(G, directed=True, indices=sources[k:k + chunk])
        D[k:k + chunk] = d[:, dst]
    return D[inv]


_ROAD = {}


def load_ny():
    if 'G' in _ROAD:
        return _ROAD['G']
    if not os.path.exists(FILE_NY):
        raise FileNotFoundError(
            f"{FILE_NY} not found. Download USA-road-d.NY.gr.gz from the 9th DIMACS Challenge "
            "(http://www.diag.uniroma1.it/challenge9/download.shtml) and put it in data/.")
    u, v, w = [], [], []
    with gzip.open(FILE_NY, 'rt') as f:
        for line in f:
            if line.startswith('a '):
                _, x, y, d = line.split()
                u.append(int(x) - 1)
                v.append(int(y) - 1)
                w.append(float(d))
    N = max(max(u), max(v)) + 1
    G = csr_matrix((w, (u, v)), shape=(N, N))
    _, labels = connected_components(G, directed=True, connection='strong')
    largest = np.argmax(np.bincount(labels))
    keep = np.flatnonzero(labels == largest)
    G = G[keep][:, keep].tocsr()
    _ROAD['G'] = G
    return G


def family_D(rng, n, m, rho):
    G = load_ny()
    N = G.shape[0]
    if rho == 'all':
        src = rng.integers(0, N, n)
        dst = rng.integers(0, N, m)
    else:
        rho = float(rho)
        c1 = int(rng.integers(0, N))
        d1 = dijkstra(G, directed=True, indices=c1)
        hh = np.isfinite(d1)
        D = np.quantile(d1[hh], 0.3)
        c2 = int(np.argmin(np.abs(np.where(hh, d1, np.inf) - D)))
        d2 = dijkstra(G, directed=False, indices=c2)
        region_u = np.flatnonzero(d1 <= rho * D)
        region_v = np.flatnonzero(d2 <= rho * D)
        src = rng.choice(region_u, n, replace=len(region_u) < n)
        dst = rng.choice(region_v, m, replace=len(region_v) < m)
    return _distances(G, src, dst)


def make_A_separable(n, m, seed):
    # family A when only r and s are needed (large n, no cost matrix)
    rng = rng_for(seed, 'A', n, 0)
    a, b = masses(rng, n, m)
    lam_t, gam_t = base_weights(rng, n, m)
    r = rng.uniform(0.0, 10.0, (n, 2)).sum(1)
    s = -rng.uniform(-10.0, 0.0, (m, 2)).sum(1)
    return dict(a=a, b=b, r=r, s=s, lam_t=lam_t, gam_t=gam_t)


def have_road_data():
    return os.path.exists(FILE_NY)


def make_instance(family, n, m, param, seed):
    rng = rng_for(seed, family, n, param)
    a, b = masses(rng, n, m)
    lam_t, gam_t = base_weights(rng, n, m)
    r = s = None
    if family == 'A':
        C, r, s = family_A(rng, n, m)
    elif family == 'B1':
        C = family_B1(rng, n, m, float(param))
    elif family == 'B2':
        C = family_B2(rng, n, m, float(param))
    elif family == 'C1':
        C = family_C1(rng, n, m, param)
    elif family == 'C2':
        C = family_C2(rng, n, m, param)
    elif family == 'D':
        C = family_D(rng, n, m, param)
    else:
        raise ValueError(family)
    return dict(C=np.ascontiguousarray(C, dtype=float), a=a, b=b, r=r, s=s, lam_t=lam_t, gam_t=gam_t)


def additive_split(C):
    # additive two-way fit, used to calibrate the weights for non-separable costs
    r = C.mean(axis=1) - C.mean()
    s = C.mean(axis=0)
    return r, s
