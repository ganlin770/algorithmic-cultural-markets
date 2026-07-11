"""E4b: policy levers applied as INTERVENTIONS on a collapsed market (state
continuation), replacing fresh-init comparisons; plus across-seed outcome
distribution near the transition (bimodality check)."""
import json
import numpy as np
from multiprocessing import Pool
from model import Params, run

BASE = dict(beta=2.5, rho=1.4)

def one(args):
    fam, kw, seed = args
    # grow the collapsed status quo first
    o0 = run(Params(seed=seed, **BASE), return_state=True)
    kw2 = dict(BASE); kw2.update(kw)
    o = run(Params(seed=seed + 1000, T=300, burn=200, **kw2), x0=o0['x'], s0=o0['s'])
    return fam, json.dumps(kw), seed, o['final']

def trans(args):
    rho, seed = args
    o = run(Params(beta=3.0, rho=rho, seed=seed))
    return rho, seed, o['final']['cdiversity']

def main():
    fams = {
        'exploration': [dict(eps=float(e)) for e in np.linspace(0.02, 0.30, 8)],
        'divreg': [dict(gamma=float(g)) for g in np.linspace(0.0, 1.5, 8)],
        'derank': [dict(rho=float(r)) for r in np.linspace(0.0, 1.4, 8)],
    }
    jobs = [(fam, kw, s) for fam, cfgs in fams.items() for kw in cfgs for s in range(8)]
    with Pool(9) as p:
        outs = p.map(one, jobs)
    res = {}
    for fam, cfgs in fams.items():
        rows = []
        for kw in cfgs:
            sel = [o for f, k, s, o in outs if f == fam and k == json.dumps(kw)]
            rows.append({'kw': kw, **{m: float(np.mean([o[m] for o in sel]))
                for m in ('cdiversity', 'welfare', 'gini', 'viable', 'cov_nicheA', 'cov_nicheB')}})
        res[fam] = rows
    json.dump(res, open('../results/E4b_intervention.json', 'w'))
    print('E4b saved')

    tjobs = [(r, s) for r in (1.0, 1.05, 1.10, 1.15, 1.25) for s in range(20)]
    with Pool(9) as p:
        touts = p.map(trans, tjobs)
    dist = {}
    for r, s, v in touts:
        dist.setdefault(str(r), []).append(v)
    for r, vs in dist.items():
        vs = np.array(vs)
        print('rho=%s: below0.5=%d/20, values=%s' % (r, int((vs < 0.5).sum()),
              ' '.join('%.2f' % v for v in sorted(vs))))
    json.dump({k: sorted(v) for k, v in dist.items()}, open('../results/E4b_transition_dist.json', 'w'))
    print('dist saved')

if __name__ == '__main__':
    main()
