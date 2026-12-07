# settings for all experiments. Change seeds or sizes here, not in the code.

SEEDS = list(range(30))
TIMING_REPS = 5            # timing repetitions per instance (median is kept); the seed is the statistical unit
N_REFERENCE = 300     # Clarabel on (P) is only run up to this size
BETA_TARGET = 0.5    # beta*/beta_max used to calibrate the weights

# E1: correctness of Section 3 (family A, separable cost)
E1 = dict(n=30, m=40, penalties=[('tv', True), ('quad', True), ('kl', True), ('kl', False)])

# E2: speed on separable costs
E2 = dict(sizes=[10**3, 10**4, 10**5, 10**6], clarabel_max=10**4,
          penalties=['tv', 'quad', 'kl'],
          stability_kappa=[1.0, 1e-1, 1e-2, 1e-3], stability_n=10**4)

# E3a: parameter sweep at n = m = 300 (replaces the old Table 2)
PARAMS = {
    'B1': [0.0, 0.03, 0.1, 0.3, 1.0],
    'B2': [0.0, 0.5, 1.0, 2.0, 4.0],
    'C1': [1, 2, 4, 8],
    'C2': [1, 2, 4, 8],
    'D': [0.05, 0.1, 0.2, 0.4, 'all'],
}
E3A = dict(n=300, penalties=[('quad', True), ('kl', True)])

# E3b: size sweep, one hard setting per family
E3B = dict(sizes=[300, 1000, 3000], extra=[10000],
           settings=[('B1', 0.3), ('B2', 2.0), ('C1', 4), ('C2', 4), ('D', 0.4)],
           penalties=[('quad', True), ('kl', True)])

# E4: dedicated solvers (KL without upper bounds, uniform weights)
E4 = dict(sizes=[300, 1000, 3000], settings=[('B1', 0.3), ('C2', 4), ('D', 0.4)],
          # largest size per baseline; at n = 1000 lbfgsb already needs about 5 minutes per instance
          max_size={'pot_mm': 3000, 'pot_lbfgsb': 1000, 'pot_sinkhorn': 3000, 'clarabel': 300})

# E6: sensitivity to the transport regime and to the caps
E6 = dict(n=300, settings=[('B1', 0.3), ('C2', 4)], targets=[0.25, 0.5, 0.9],
          penalties=[('quad', True), ('kl', True), ('kl', False)])

# E7: ablation (tau schedule, initialization) and tightness of Theorem 4.3(b)
E7 = dict(n=300, settings=[('B1', 0.3), ('C2', 4)], penalties=[('quad', True), ('kl', True)],
          tau_final=[3e-3, 3e-4, 3e-5, 3e-6], inits=['fit', 'zero'])
