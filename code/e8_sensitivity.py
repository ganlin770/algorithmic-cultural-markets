"""E8: global sensitivity (LHS + partial rank correlation), uniform-allocation
null benchmark, and long-horizon convergence diagnostics."""
import json
import numpy as np
import numpy.linalg as la
from multiprocessing import Pool
from scipy.stats import qmc
from model import Params, run

BOUNDS = dict(beta=(0.5, 6.0), rho=(0.0, 2.0), eps=(0.0, 0.3),
              sigma_e=(0.06, 0.20), eta=(0.02, 0.25), churn=(0.0, 0.08))
NAMES = list(BOUNDS)

def one(args):
    row, seed = args
    kw = {k: float(v) for k, v in zip(NAMES, row)}
    o = run(Params(seed=seed, **kw))
    return o['final']['cdiversity'], o['final']['welfare']

def rank(v):
    return np.argsort(np.argsort(v, axis=0), axis=0).astype(float)

def resid(v, others):
    A = np.column_stack([others, np.ones(len(v))])
    return v - A @ la.lstsq(A, v, rcond=None)[0]

def main():
    sampler = qmc.LatinHypercube(d=len(NAMES), seed=42)
    X = qmc.scale(sampler.random(n=80),
                  [BOUNDS[k][0] for k in NAMES], [BOUNDS[k][1] for k in NAMES])
    jobs = [(row, s) for row in X for s in range(3)]
    with Pool(9) as p:
        outs = p.map(one, jobs)
    Y = np.array(outs).reshape(len(X), 3, 2).mean(axis=1)

    rX = rank(X)
    sens = {}
    for j, k in enumerate(NAMES):
        others = np.delete(rX, j, axis=1)
        rx = resid(rX[:, j], others)
        sens[k] = {}
        for i, m in enumerate(('cdiversity', 'welfare')):
            ry = resid(rank(Y[:, i]), others)
            sens[k][m] = float(np.corrcoef(rx, ry)[0, 1])
    print('PRCC:', json.dumps(sens, indent=1))

    nulls = [run(Params(eps=1.0, beta=1.0, rho=0.0, seed=s))['final'] for s in range(8)]
    null_mean = {k: float(np.mean([n[k] for n in nulls])) for k in nulls[0]}
    print('uniform null:', {k: round(v, 3) for k, v in null_mean.items()})

    conv = {}
    for name, kw in (('rho0', dict(beta=3.0, rho=0.0)), ('rho1.0', dict(beta=3.0, rho=1.0)),
                     ('rho1.8', dict(beta=3.0, rho=1.8))):
        runs = [run(Params(T=1500, burn=0, seed=s, **kw)) for s in range(5)]
        t = runs[0]['t']
        cd = np.mean([r['cdiversity'] for r in runs], axis=0)
        conv[name] = {f'{lo}-{hi}': float(np.mean(cd[(t >= lo) & (t < hi)]))
                      for lo, hi in ((400, 600), (700, 900), (1300, 1500))}
    print('convergence:', json.dumps(conv, indent=1))

    json.dump({'prcc': sens, 'lhs_n': len(X), 'seeds_per_point': 3,
               'uniform_null': null_mean, 'convergence': conv},
              open('../results/E8_sensitivity.json', 'w'))
    print('saved E8')

if __name__ == '__main__':
    main()
