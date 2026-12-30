"""
Simulation experiments. Every simulated number and figure in the manuscript
traces back to the .json files this script writes into ../results/.

Usage:  python experiments.py [NAME ...] [--procs P]      (default: all)

  regimes        example markets and the uniform-exposure benchmark (Sect. 5.1, Fig. 3)
  composition    supply composition against personalization (Result 1, Fig. 2a)
  phase          (beta, rho) maps (Sects. 5.2-5.3, Fig. 4)
  capture        match of the smaller audiences under strong reinforcement (Fig. 2d)
  transition     fine sweep of rho for three values of beta (Fig. 4)
  threshold      transition against lambda, eps, N, beta, churn and run length (Fig. 5)
  audience       finite samples of impressions (Fig. 5)
  network        location of the transition with local imitation (Sects. 5.7 and 6)
  fluctuations   long runs close to the transition (Sect. 5.2)
  start          markets started with popularity on one creator (Sect. 5.4)
  history        the same rule after an even and after a concentrated market (Sect. 5.4)
  ramps          rho raised and lowered under 16 niche settings (Sect. 5.4, Fig. 6, Table 3)
  rare           the same with rare innovation (Sect. 5.4)
  policy         interventions on a collapsed market (Sect. 5.5, Fig. 7)
  incentives     engagement against rho with unobserved quality (Sect. 5.6, Fig. 8a)
  switch         engagement after a platform raises rho (Sect. 5.6, Fig. 8b)
  robustness     one-at-a-time variants (Table 4)
  sensitivity    Latin hypercube and partial rank correlations (Methods)
  horizon        long runs (Methods)
"""
import json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
from multiprocessing import Pool
from model import Params, run, DEFAULT_MODES, heights_for_masses

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
PROCS = max(1, (os.cpu_count() or 2) - 1)
ISOLATED = [(0.65, 0.40, 0.08), (0.35, 0.92, 0.03)]   # audience masses 0.83 / 0.17


def pmap(func, jobs, chunk=4):
    with Pool(PROCS) as p:
        return p.map(func, jobs, chunksize=chunk)


def one(job):
    kw, seed = job
    return run(Params(seed=seed, **kw))['final']


def sweep(cfgs, n=20):
    """Run every configuration for seeds 0..n-1; returns {metric: [value per seed]} each."""
    o = pmap(one, [(kw, s) for kw in cfgs for s in range(n)])
    return [{k: [r[k] for r in o[i * n:(i + 1) * n]] for k in o[0]} for i in range(len(cfgs))]


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    with open(f'{RES}/{name}.json', 'w') as fh:
        json.dump(obj, fh)


def rows(cfgs, n=20):
    return [{'kw': kw, 'final': o} for kw, o in zip(cfgs, sweep(cfgs, n))]


def grid(*parts):
    return [round(float(r), 4) for p in parts for r in p]

# ---------------------------------------------------------------------------


def regimes():
    rhos = (0.0, 1.0, 1.1, 1.8)
    res = rows([dict(beta=3.0, rho=r) for r in rhos] + [dict(beta=1.0, rho=0.0, eps=1.0)], 40)
    for r, rho in zip(res, rhos):
        o = run(Params(beta=3.0, rho=rho, seed=0), frames=True)
        r['example'] = {'frames': o['frames'].tolist(), 'cframes': o['cframes'].tolist(), 't': o['t'].tolist()}
    save('regimes', res)


def composition():
    betas = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
    save('composition', rows([dict(beta=b, rho=r) for r in (0.0, 0.9) for b in betas]))


def phase():
    betas = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    rhos = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
    save('phase', {'betas': betas, 'rhos': rhos, 'rows': rows([dict(beta=b, rho=r) for b in betas for r in rhos], 10)})


def capture():
    """Strong reinforcement: when do the smaller audiences lose content of their own?"""
    rhos = grid(np.arange(1.25, 3.01, 0.25), np.arange(3.5, 8.01, 0.5))
    save('capture', rows([dict(beta=b, rho=r) for b in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0) for r in [0.0] + rhos]))


def transition():
    save('transition', rows([dict(beta=b, rho=r) for b in (1.0, 3.0, 6.0)
                             for r in grid(np.arange(0.8, 1.6001, 0.05))], 40))


RHO_FINE = grid(np.arange(0.95, 1.1999, 0.025), np.arange(1.2, 1.4001, 0.05))


def threshold():
    variants = ([('base', {})] +
                [('lam', dict(lam=v)) for v in (0.05, 0.1, 0.5, 1.0)] +
                [('eps', dict(eps=v)) for v in (0.0, 0.05, 0.1, 0.2, 0.3)] +
                [('N', dict(N=v)) for v in (50, 100, 400, 800)] +
                [('beta', dict(beta=v)) for v in (1.0, 6.0)] +
                [('churn', dict(churn=v)) for v in (0.01, 0.05)] +
                [('T', dict(T=600, burn=400)), ('T', dict(T=5000, burn=4000))])
    cfgs = [dict(beta=3.0, T=2000, burn=1000, rho=r) | kw for _, kw in variants for r in RHO_FINE]
    out, k = rows(cfgs, 40), len(RHO_FINE)
    save('threshold', [{'param': name, 'kw': kw, 'rhos': RHO_FINE, 'rows': out[i * k:(i + 1) * k]}
                       for i, (name, kw) in enumerate(variants)])


def audience():
    rhos = [0.8, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.1, 1.15, 1.2, 1.3]
    sizes = (0, 10000, 2000, 500)
    out, k = rows([dict(beta=3.0, rho=r, audience=A) for A in sizes for r in rhos], 40), len(rhos)
    save('audience', [{'A': A, 'rhos': rhos, 'rows': out[i * k:(i + 1) * k]} for i, A in enumerate(sizes)])


def network():
    """Location of the transition when all imitation is local (ten neighbours on a ring)."""
    save('network', {'param': 'peers', 'kw': dict(peers=10), 'rhos': RHO_FINE,
                     'rows': rows([dict(beta=3.0, T=2000, burn=1000, rho=r, peers=10) for r in RHO_FINE], 40)})


def windows(job):
    rho, seed = job
    o = run(Params(beta=3.0, rho=rho, T=10000, burn=9800, seed=seed))
    g = o['gini'][(o['t'] >= 600) & (o['t'] < 9800)]
    return [float(v.mean()) for v in np.split(g, len(g) // 40)]          # means over 200 periods


def fluctuations(n=20):
    """Is the spread between seeds near the transition a spread between runs or in time?"""
    rhos = (1.0, 1.05, 1.1)
    o = pmap(windows, [(r, s) for r in rhos for s in range(n)], 1)
    save('fluctuations', [{'rho': r, 'gini': o[i * n:(i + 1) * n]} for i, r in enumerate(rhos)])


def started(job):
    """Popularity starts with 90% on one creator placed at an audience centre."""
    kw, centre, seed = job
    N = Params().N
    x = np.random.default_rng([seed, 5]).uniform(0, 1, N)
    i = int(np.argmin(np.abs(x - centre)))
    x[i] = centre
    s = np.full(N, 0.1 / (N - 1)); s[i] = 0.9
    o = run(Params(seed=seed, T=1000, burn=800, **kw), x0=x, s0=s)
    return {'main': o['exp_main'].tolist(), 'nicheA': o['exp_nicheA'].tolist()}


def start():
    res = []
    for beta, rho in ((0.5, 1.5), (1.0, 2.0), (3.0, 2.0)):
        for lab, c in (('mainstream', 0.50), ('niche', 0.15)):
            o = pmap(started, [(dict(beta=beta, rho=rho), c, s) for s in range(40)])
            res.append({'beta': beta, 'rho': rho, 'start': lab, 't_step': 5,
                        **{k: np.mean([r[k] for r in o], axis=0).tolist() for k in ('main', 'nicheA')}})
    save('start', res)


def carried(job):
    """The same rule applied to a market with even and with concentrated popularity."""
    kw, rho, before, seed = job
    o0 = run(Params(beta=3.0, rho=before, seed=seed, **kw), return_state=True)
    return run(Params(beta=3.0, rho=rho, T=3000, burn=2000, seed=seed + 1000, **kw), x0=o0['x'], s0=o0['s'])['final']


def history(n=20):
    rhos = [0.95, 1.0, 1.025, 1.05, 1.075, 1.1, 1.125, 1.15, 1.175, 1.2, 1.25, 1.3]
    cfgs = [(dict(eps=e), r, b) for e in (0.02, 0.1, 0.2, 0.3) for b in (0.0, 1.8) for r in rhos]
    o = pmap(carried, [c + (s,) for c in cfgs for s in range(n)], 2)
    save('history', [{'eps': kw['eps'], 'rho': r, 'before': b,
                      'final': {k: [x[k] for x in o[i * n:(i + 1) * n]] for k in o[0]}} for i, (kw, r, b) in enumerate(cfgs)])


RAMP = [round(float(r), 2) for r in np.linspace(0, 2, 11)]


def ramp(job):
    """rho from 0 to 2 and back, 300 periods per step, then 2,000 periods at rho = 0.
    Every step draws fresh random numbers."""
    kw, seed = job
    x = s = None
    path = []
    for leg, rr in (('up', RAMP), ('dn', RAMP[::-1])):
        for r in rr:
            o = run(Params(beta=2.5, rho=r, T=300, burn=200, seed=[seed, len(path)], **kw), x0=x, s0=s, return_state=True)
            x, s = o['x'], o['s']
            path.append(dict(leg=leg, rho=r, **{k: o['final'][k] for k in
                                                ('cdiversity', 'welfare', 'sup_nicheA', 'sup_nicheB', 'wel_nicheA')}))
    o = run(Params(beta=2.5, rho=0.0, T=2000, burn=1800, seed=[seed, len(path)], **kw), x0=x, s0=s)
    return {'path': path, 'after': {k: o['final'][k] for k in ('cdiversity', 'sup_nicheA', 'sup_nicheB', 'wel_nicheA')}}


def _ramps(cells, seeds):
    o = iter(pmap(ramp, [(kw, s) for (_, kw), n in zip(cells, seeds) for s in range(n)], 1))
    return [{'cell': c, 'runs': [next(o) for _ in range(n)]} for (c, _), n in zip(cells, seeds)]


def ramps():
    cells = [(dict(geometry=geo, sigma_m=sm, p_innov=pi, p_entry_copy=pc),
              dict(sigma_m=sm, p_innov=pi, p_entry_copy=pc, **g))
             for geo, g in (('default', {}), ('isolated', dict(modes=ISOLATED, sigma_e=0.08)))
             for sm in (0.03, 0.015) for pi in (0.05, 0.0) for pc in (0.7, 1.0)]
    # 200 seeds for the isolated niche without innovation and random entry, 40 otherwise
    save('ramps', _ramps(cells, [200 if c['geometry'] == 'isolated' and not c['p_innov'] and c['p_entry_copy'] == 1 else 40
                                 for c, _ in cells]))


def rare():
    iso = dict(modes=ISOLATED, sigma_e=0.08, sigma_m=0.015, p_entry_copy=1.0)
    save('rare', _ramps([(dict(p_innov=v), dict(p_innov=v, **iso)) for v in (0.0005, 0.001, 0.002, 0.005, 0.01)], [40] * 5))


STATUS_QUO = dict(beta=2.5, rho=1.4)


def intervene(job):
    kw, seed = job
    o0 = run(Params(seed=seed, **STATUS_QUO), return_state=True)          # collapsed market
    return run(Params(seed=seed + 1000, T=600, burn=400, **(STATUS_QUO | kw)), x0=o0['x'], s0=o0['s'])['final']


def policy(n=40):
    fams = {'exploration': [dict(eps=v) for v in grid(np.linspace(0.02, 0.30, 8))],
            'divreg': [dict(gamma=v) for v in grid(np.linspace(0.0, 1.5, 8))],
            'derank': [dict(rho=v) for v in grid(np.linspace(1.4, 0.0, 8))]}
    cfgs = [(fam, kw) for fam, c in fams.items() for kw in c]
    o = pmap(intervene, [(kw, s) for _, kw in cfgs for s in range(n)], 2)
    res = {fam: [] for fam in fams}
    for i, (fam, kw) in enumerate(cfgs):
        res[fam].append({'kw': kw, 'final': {k: [r[k] for r in o[i * n:(i + 1) * n]] for k in o[0]}})
    save('policy', res)


def incentives():
    rhos = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.025, 1.05, 1.1, 1.2, 1.4, 1.6, 1.8]
    save('incentives', rows([dict(beta=3.0, rho=r, v_spread=v) for v in (0.0, 0.5, 0.9) for r in rhos], 40))


def switched(job):
    v, r0, r1, seed = job
    o0 = run(Params(beta=3.0, rho=r0, v_spread=v, seed=seed), return_state=True)
    o = run(Params(beta=3.0, rho=r1, v_spread=v, seed=seed + 1000, T=800, burn=600),
            x0=o0['x'], s0=o0['s'], v0=o0['v'], record_every=1)
    return o['welfare'].tolist()


WINDOWS = ((0, 25), (0, 50), (25, 50), (50, 100), (100, 200), (200, 400), (600, 800))


def switch(n=80):
    cfgs = [(v, 0.8, r1) for v in (0.0, 0.5, 0.9) for r1 in (0.8, 1.0, 1.2, 1.4, 1.8)]
    o = pmap(switched, [c + (s,) for c in cfgs for s in range(n)], 2)
    res = []
    for i, (v, r0, r1) in enumerate(cfgs):
        w = np.array(o[i * n:(i + 1) * n])
        res.append({'v_spread': v, 'rho_old': r0, 'rho_new': r1, 'mean': w.mean(axis=0).tolist(),
                    'windows': {f'{a}-{b}': w[:, a:b].mean(axis=1).tolist() for a, b in WINDOWS}})
    save('switch', res)


VARIANTS = {
    'baseline': {}, 'N=100': dict(N=100), 'N=400': dict(N=400),
    'sigma_e=0.08': dict(sigma_e=0.08), 'sigma_e=0.16': dict(sigma_e=0.16),
    'lam=0.05': dict(lam=0.05), 'lam=1.0': dict(lam=1.0),
    'churn=0': dict(churn=0.0), 'churn=0.05': dict(churn=0.05),
    'temp=0.05': dict(temp=0.05), 'temp=0.20': dict(temp=0.20),
    'relative': dict(rel_payoff=True), 'relative, churn=0': dict(rel_payoff=True, churn=0.0),
    'eta=0.05': dict(eta=0.05), 'eta=0.20': dict(eta=0.20),
    'innov=0': dict(p_innov=0.0), 'innov=0.15': dict(p_innov=0.15),
    'ring': dict(peers=10),
    'two modes': dict(modes=[(0.65, 0.35, 0.07), (0.35, 0.80, 0.05)]),
    'four modes': dict(modes=[(0.4, 0.5, 0.07), (0.25, 0.15, 0.04), (0.2, 0.8, 0.04), (0.15, 0.95, 0.03)]),
    'masses': dict(modes=heights_for_masses([0.60, 0.25, 0.15], DEFAULT_MODES)),
}


def robustness():
    pts = {'below': dict(beta=3.0, rho=0.8), 'above': dict(beta=3.0, rho=1.6)}
    out, n = sweep([p | v for p in pts.values() for v in VARIANTS.values()]), len(VARIANTS)
    save('robustness', {pt: {vn: out[i * n + j] for j, vn in enumerate(VARIANTS)} for i, pt in enumerate(pts)})


BOUNDS = dict(beta=(0.5, 6.0), rho=(0.0, 2.0), eps=(0.0, 0.3), sigma_e=(0.06, 0.20),
              eta=(0.02, 0.25), churn=(0.0, 0.08), lam=(0.05, 1.0))


def prcc(X, y):
    def rk(v):
        return np.argsort(np.argsort(v, axis=0), axis=0).astype(float)
    rX, ry, out = rk(X), rk(y), []
    for j in range(X.shape[1]):
        A = np.column_stack([np.delete(rX, j, axis=1), np.ones(len(y))])
        a, b = (v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (rX[:, j], ry))
        out.append(float(np.corrcoef(a, b)[0, 1]))
    return out


def sensitivity():
    from scipy.stats import qmc
    names = list(BOUNDS)
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=42).random(n=300),
                  [BOUNDS[k][0] for k in names], [BOUNDS[k][1] for k in names])
    outs = sweep([{k: float(v) for k, v in zip(names, row)} for row in X], 5)
    keys = ('cdiversity', 'cd_between', 'cd_within', 'diversity', 'welfare', 'gini')
    Y = {m: np.array([np.mean(o[m]) for o in outs]) for m in keys}
    save('sensitivity', {'names': names, 'X': X.tolist(), 'Y': {m: v.tolist() for m, v in Y.items()},
                         'prcc': {m: dict(zip(names, prcc(X, v))) for m, v in Y.items()}})


def horizon():
    cfgs = [dict(beta=3.0, rho=r, T=T, burn=T - 200) for r in (0.0, 1.0, 1.1, 1.8) for T in (600, 5000)]
    save('horizon', rows(cfgs))


ALL = ['regimes', 'composition', 'phase', 'capture', 'transition', 'threshold', 'audience', 'network', 'fluctuations', 'start', 'history', 'ramps', 'rare',
       'policy', 'incentives', 'switch', 'robustness', 'sensitivity', 'horizon']

if __name__ == '__main__':
    a = sys.argv[1:]
    if '--procs' in a:
        i = a.index('--procs'); PROCS = int(a[i + 1]); del a[i:i + 2]
    for w in a or ALL:
        t0 = time.time()
        globals()[w]()
        print('%s done in %.0fs' % (w, time.time() - t0), flush=True)
