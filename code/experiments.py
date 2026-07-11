"""
Full experiment suite. Every number/figure in the manuscript traces back to
the .npz / .json files this script writes into ../results/.

Usage:  python experiments.py [E1 E2 E3 E4 E5 E6]   (default: all)
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from model import Params, run, reduced_equilibria

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
os.makedirs(RES, exist_ok=True)

ISOLATED = [(0.65, 0.40, 0.08), (0.35, 0.92, 0.03)]   # two-island geometry

def _one(job):
    kw, seed, keep_frames = job
    o = run(Params(seed=seed, **kw))
    out = {'final': o['final'], 'seed': seed, 'kw': {k: (v if not isinstance(v, list) else 'modes') for k, v in kw.items()}}
    if keep_frames:
        out['frames'] = o['frames'].tolist()
        out['cframes'] = o['cframes'].tolist()
        out['t'] = o['t'].tolist()
        out['series'] = {k: o[k].tolist() for k in ('cdiversity', 'welfare', 'gini')}
    return out

def pmap(jobs, procs=9):
    with Pool(procs) as p:
        return p.map(_one, jobs)

# E1 — three regimes, default 3-mode audience, beta=3 --------------------------
def E1():
    regimes = {'none': 0.0, 'moderate': 1.0, 'heavy': 1.8}
    res = {}
    for name, rho in regimes.items():
        jobs = [(dict(beta=3.0, rho=rho), s, s == 0) for s in range(10)]
        outs = pmap(jobs)
        res[name] = {
            'rho': rho,
            'final_mean': {k: float(np.mean([o['final'][k] for o in outs])) for k in outs[0]['final']},
            'final_sd': {k: float(np.std([o['final'][k] for o in outs])) for k in outs[0]['final']},
            'example': {k: outs[0][k] for k in ('frames', 'cframes', 't', 'series')},
        }
    json.dump(res, open(f'{RES}/E1_regimes.json', 'w'))
    print('E1 done')

# E2 — phase diagram over (beta, rho) ------------------------------------------
def E2():
    betas = np.linspace(0.5, 6.0, 12)
    rhos = np.linspace(0.0, 2.0, 13)
    seeds = range(6)
    jobs = [(dict(beta=float(b), rho=float(r)), s, False) for b in betas for r in rhos for s in seeds]
    t0 = time.time()
    outs = pmap(jobs)
    print('E2 runs=%d in %.0fs' % (len(jobs), time.time() - t0))
    keys = ('cdiversity', 'diversity', 'welfare', 'gini', 'viable', 'cov_nicheA', 'cov_nicheB')
    grid = {k: np.zeros((len(betas), len(rhos))) for k in keys}
    i = 0
    for bi in range(len(betas)):
        for ri in range(len(rhos)):
            chunk = outs[i:i + len(seeds)]; i += len(seeds)
            for k in keys:
                grid[k][bi, ri] = np.mean([o['final'][k] for o in chunk])
    np.savez(f'{RES}/E2_phase.npz', betas=betas, rhos=rhos, **grid)
    print('E2 done')

# E3 — irreversibility: reduced bifurcation + ABM ramps ------------------------
def E3():
    # (a) reduced-model bifurcation branches
    rhos = np.linspace(0, 0.999, 200)
    branches = {}
    for k in (1, 4):
        pts = []
        for r in rhos:
            roots, stab = reduced_equilibria(0.6, 0.5, float(r), k)
            for p, st in zip(roots, stab):
                pts.append((float(r), float(p), bool(st)))
        branches[f'k{k}'] = pts
    json.dump(branches, open(f'{RES}/E3a_bifurcation.json', 'w'))

    # (b) ABM ramp up/down, isolated geometry, innovation on vs off
    def ramp(seed, p_innov, p_entry_copy):
        rup = np.linspace(0, 2, 11); rdn = rup[::-1]
        x0 = s0 = None; path = []
        for leg, rr in (('up', rup), ('dn', rdn)):
            for r in rr:
                o = run(Params(beta=2.5, rho=float(r), T=300, burn=200, seed=seed,
                               p_innov=p_innov, p_entry_copy=p_entry_copy,
                               sigma_m=0.015, sigma_e=0.08, modes=ISOLATED),
                        x0=x0, s0=s0, return_state=True)
                x0, s0 = o['x'], o['s']
                path.append(dict(leg=leg, rho=float(r),
                                 cdiversity=o['final']['cdiversity'],
                                 cov_niche=o['final']['cov_nicheA'],
                                 welfare=o['final']['welfare']))
        # cov_nicheA here refers to modes[1]? modes order: [main, niche]; cov_main->modes[0], cov_nicheA->modes[1]
        return path

    res = {}
    for name, (pi, pc) in {'innovation_on': (0.05, 0.7), 'innovation_off': (0.0, 1.0)}.items():
        allp = [ramp(s, pi, pc) for s in range(8)]
        # aggregate by (leg, rho)
        agg = {}
        for path in allp:
            for step in path:
                key = (step['leg'], round(step['rho'], 3))
                agg.setdefault(key, []).append(step)
        res[name] = [dict(leg=leg, rho=rho,
                          cdiversity=float(np.mean([s['cdiversity'] for s in v])),
                          cdiversity_sd=float(np.std([s['cdiversity'] for s in v])),
                          cov_niche=float(np.mean([s['cov_niche'] for s in v])),
                          welfare=float(np.mean([s['welfare'] for s in v])))
                     for (leg, rho), v in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1]))]
    json.dump(res, open(f'{RES}/E3b_ramps.json', 'w'))
    print('E3 done')

# E4 — policy levers in the collapsed regime -----------------------------------
def E4():
    base = dict(beta=2.5, rho=1.4)
    seeds = range(8)
    fams = {
        'exploration': [dict(base, eps=float(e)) for e in np.linspace(0.02, 0.30, 8)],
        'divreg': [dict(base, gamma=float(g)) for g in np.linspace(0.0, 1.5, 8)],
        'derank': [dict(beta=2.5, rho=float(r)) for r in np.linspace(0.0, 1.4, 8)],
    }
    res = {}
    for fam, cfgs in fams.items():
        rows = []
        for kw in cfgs:
            outs = pmap([(kw, s, False) for s in seeds])
            rows.append({'kw': {k: v for k, v in kw.items()},
                         **{k: float(np.mean([o['final'][k] for o in outs]))
                            for k in ('cdiversity', 'welfare', 'gini', 'viable', 'cov_nicheA', 'cov_nicheB')}})
        res[fam] = rows
    json.dump(res, open(f'{RES}/E4_policy.json', 'w'))
    print('E4 done')

# E5 — robustness one-at-a-time -------------------------------------------------
def E5():
    points = {'subcritical': dict(beta=3.0, rho=0.8), 'supercritical': dict(beta=3.0, rho=1.6)}
    variants = {
        'baseline': {},
        'N=100': dict(N=100), 'N=400': dict(N=400),
        'sigma_e=0.08': dict(sigma_e=0.08), 'sigma_e=0.16': dict(sigma_e=0.16),
        'churn=0': dict(churn=0.0), 'churn=0.05': dict(churn=0.05),
        'temp=0.05': dict(temp=0.05), 'temp=0.20': dict(temp=0.20),
        'eta=0.05': dict(eta=0.05), 'eta=0.20': dict(eta=0.20),
        'two_modes': dict(modes=[(0.65, 0.35, 0.07), (0.35, 0.80, 0.05)]),
        'four_modes': dict(modes=[(0.4, 0.5, 0.07), (0.25, 0.15, 0.04), (0.2, 0.8, 0.04), (0.15, 0.95, 0.03)]),
        'no_innovation': dict(p_innov=0.0),
        'high_innovation': dict(p_innov=0.15),
    }
    res = {}
    for pt, ptkw in points.items():
        res[pt] = {}
        for vn, vkw in variants.items():
            kw = dict(ptkw); kw.update(vkw)
            outs = pmap([(kw, s, False) for s in range(5)])
            res[pt][vn] = {k: [float(np.mean([o['final'][k] for o in outs])),
                               float(np.std([o['final'][k] for o in outs]))]
                           for k in ('cdiversity', 'welfare', 'gini', 'viable')}
    json.dump(res, open(f'{RES}/E5_robustness.json', 'w'))
    print('E5 done')

# E6 — fine transition curve -----------------------------------------------------
def E6():
    rhos = np.linspace(0.8, 1.6, 17)
    res = {}
    for beta in (2.5, 3.0, 4.0):
        rows = []
        for r in rhos:
            outs = pmap([(dict(beta=beta, rho=float(r)), s, False) for s in range(20)])
            vals = [o['final']['cdiversity'] for o in outs]
            wf = [o['final']['welfare'] for o in outs]
            rows.append(dict(rho=float(r), mean=float(np.mean(vals)), sd=float(np.std(vals)),
                             welfare=float(np.mean(wf))))
        res[f'beta{beta}'] = rows
    json.dump(res, open(f'{RES}/E6_transition.json', 'w'))
    print('E6 done')

if __name__ == '__main__':
    which = sys.argv[1:] or ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']
    t0 = time.time()
    for w in which:
        globals()[w]()
    print('all done in %.0fs' % (time.time() - t0))
