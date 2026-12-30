"""
Analytical results: curves behind Figs. 2 and 5, numerical checks of the proofs
in Appendix A, and the supply-share variant of Appendix B.
Writes ../results/analytics.json.
"""
import json, os
import numpy as np
from model import audience_components, DEFAULT_MODES
from reduced import (phi, pstar, fixed_points, rho_capture, rho_cap, g_curve, ideal_free, elasticity,
                     concentrated_from, supply_equilibria, supply_onset, supply_closed_form)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
GRID = np.linspace(0, 1, 201)
COMP = audience_components(GRID, DEFAULT_MODES)
F, MASS = COMP.sum(axis=0), COMP.sum(axis=1)
CENTRES = np.array([m[1] for m in DEFAULT_MODES])
SIG = 0.12
MU = float(np.exp(-0.35 ** 2 / (2 * SIG ** 2)))           # match between adjacent audience centres


def q(x):
    return np.exp(-(GRID[:, None] - np.atleast_1d(x)[None, :]) ** 2 / (2 * SIG ** 2))


def frozen(rho, lam=0.2, eps=0.0, beta=3.0, N=60, T=600, lead=1.05, v=(1.0, 1.0), seed=0):
    """Allocation rule of the agent-based model with positions held fixed.
    Creators 0 and 1 share the position 0.5; returns the path of ln(s_0/s_1)."""
    x = np.random.default_rng(seed).uniform(0, 1, N)
    x[:2] = 0.5
    Q = q(x); B = Q ** beta
    ls = np.full(N, -np.log(N)); ls[0] += np.log(lead)     # log popularity avoids underflow
    vv = np.ones(N); vv[:2] = v
    path = []
    for _ in range(T):
        path.append(ls[0] - ls[1])
        a = np.exp(rho * ls)
        P = (1 - eps) * B * a / (B @ a)[:, None] + eps / N
        e = vv * (F @ (P * Q)); e /= e.sum()
        ls = np.logaddexp(np.log1p(-lam) + ls if lam < 1 else -np.inf, np.log(lam * np.maximum(e, 1e-300)))
    return np.array(path)


def checks():
    rng = np.random.default_rng(1)
    out = {}
    # Result 1: residual of the fixed point and stability of the joint dynamics, rho in [0, 1]
    worst, unstable, n = 0.0, 0, 5000
    for _ in range(n):
        aM = rng.uniform(.5, .95); mu = rng.uniform(0, .95); kappa = rng.uniform(0, .999 * (1 - aM) / aM)
        rho = rng.uniform(0, 1); p = pstar(kappa, aM)
        worst = max(worst, abs(float(phi(p, rho, kappa, aM, mu, nM=p, nN=1 - p)) - p))
        G = elasticity(p / (1 - p), kappa, aM, mu)
        lam, c = rng.uniform(.01, 1), rng.uniform(.01, 5)
        J = np.array([[-lam * (1 - G * rho), lam * G * (1 - rho)], [c * G * rho, -c * (1 - G * (1 - rho))]])
        unstable += not np.linalg.eigvals(J).real.max() < 0
    out['result1'] = {'cases': n, 'max_residual': worst, 'unstable': int(unstable)}
    # elasticity G: closed form against finite differences, range
    w = np.exp(rng.uniform(-12, 12, 20000)); k, a, m = rng.uniform(0, 1, (3, 20000))
    a = .01 + .98 * a
    G = elasticity(w, k, a, m); d = 1e-4

    def lo(w):
        X, Y = w / (w + k), k * w / (k * w + 1)
        return np.log(a * X + (1 - a) * m * Y) - np.log(a * m * k / (w + k) + (1 - a) / (k * w + 1))
    out['G'] = {'min': float(G.min()), 'max': float(G.max()),
                'max_error': float(np.abs(G - (lo(w * np.exp(d)) - lo(w * np.exp(-d))) / (2 * d)).max())}
    # Result 3: at most one stable state with two leaders, present exactly below rho_cap
    wrong, most, n3 = 0, 0, 2000
    for i in range(n3):
        aM = 0.5 if i % 10 == 0 else rng.uniform(.5, .95)
        mu, kappa = rng.uniform(0, .95), rng.uniform(.02, .98)
        cap = rho_cap(kappa, aM, mu)
        rho = 1 + (max(cap, 1.05) - 1) * rng.choice([rng.uniform(.05, .97), rng.uniform(1.03, 2)])
        stable = sum(st for _, st in fixed_points(rho, kappa, aM, mu, n=20000))
        most, wrong = max(most, stable), wrong + (stable != (1 if rho < cap else 0))
    out['result3'] = {'cases': n3, 'most_stable_states': int(most), 'mismatches': int(wrong)}
    U = np.linspace(-20, 20, 4001)
    out['g_closed_form'] = max(float(np.abs(np.gradient(U - g_curve(U, k, a, m), U)[1:-1] - elasticity(np.exp(U), k, a, m)[1:-1]).max())
                               for k, a, m in ((.1, .6, .5), (.4, .5, 0.0), (.9, .8, .3)))
    # Result 2: direction of the popularity gap between co-located creators
    out['result2'] = []
    for rho in (0.5, 0.9, 1.0, 1.1, 1.5):
        for lam in (0.05, 0.2, 1.0):
            for beta in (0.0, 1.0, 6.0):
                p = frozen(rho, lam=lam, beta=beta, T=60, lead=1.5, seed=3)
                d = np.diff(p)[(p[:-1] > 1e-9) & (p[1:] < 100)]      # until closed or saturated
                out['result2'].append({'rho': rho, 'lam': lam, 'beta': beta,
                                       'gap': 'closes' if (d < 0).all() else 'opens' if (d > 0).all() else
                                       'constant' if np.abs(d).max() < 1e-10 else 'mixed'})
    # Result 4: limit ratio for creators of unequal quality; critical lead above rho = 1
    out['result4'] = [{'rho': r, 'limit': float(np.exp(frozen(r, T=20000, v=(0.9, 0.6), lead=0.5)[-1])),
                       'formula': 1.5 ** (1 / (1 - r))} for r in (0.3, 0.6, 0.8)]
    crit = 1.5 ** (1 / 0.5)
    below, above = (frozen(1.5, v=(0.6, 0.9), lead=crit * c, T=400) for c in (0.99, 1.01))
    out['result4_above_one'] = {'rho': 1.5, 'critical_lead': crit, 'just_below': 'loses' if below[-1] < below[0] else 'wins',
                                'just_above': 'wins' if above[-1] > above[0] else 'loses'}
    out['result3_symmetric'] = [{'kappa': k, 'mu': m, 'numeric': float(rho_capture(k, .5, m)),
                                 'formula': (1 + k) * (1 + m * k) / (2 * k * (1 + m))} for k in (.1, .25, .5) for m in (0.0, .5)]
    out['supply_k1_error'] = max(abs(supply_equilibria(.6, .5, l, 1)[0][0] - supply_closed_form(l)) for l in np.linspace(.01, .99, 40))
    return out


def main():
    res = {'mass': MASS.tolist(), 'mu': MU, 'checks': checks()}
    betas = np.round(np.concatenate([np.arange(0.1, 1.5, 0.02), np.arange(1.5, 6.01, 0.1)]), 3)
    aM = float(MASS[0])
    res['composition'] = {'beta': betas.tolist(),
                          'three_types': [ideal_free(q(CENTRES), F, b).tolist() for b in betas],
                          'two_types': [float(pstar(MU ** b, aM)) for b in betas],
                          'beta_min': float(np.log(aM / (1 - aM)) / np.log(1 / MU))}
    # personalization below which a niche is unserved at the equal-payoff mix
    def unserved(j, others):
        lo, hi = 0.05, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            p = np.zeros(3); p[others] = ideal_free(q(CENTRES)[:, others], F, mid)
            K = q(CENTRES) ** mid; pay = ((F / (K @ p))[:, None] * q(CENTRES) * K).sum(axis=0)
            lo, hi = (lo, mid) if pay[j] > pay[0] else (mid, hi)
        return hi
    res['composition']['unserved_below'] = {'nicheA': unserved(1, [0]), 'nicheB': unserved(2, [0, 1])}
    res['pair_paths'] = {str(r): np.exp(np.minimum(frozen(r, T=401, lead=1.5), 12)).tolist() for r in (0.8, 0.9, 1.0, 1.05, 1.1, 1.2)}
    res['branches_beta1'] = [(float(r), float(S), st) for r in np.linspace(1.002, 4, 600) for S, st in fixed_points(r, MU, aM, MU)]
    bs = [0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
    res['capture'] = {'beta': bs}
    for lab, m in (('nicheA', MASS[1]), ('nicheB', MASS[2])):
        res['capture'][lab] = [float(rho_capture(MU ** b, float(aM / (aM + m)), MU)) for b in bs]
    # exploration: share of a mainstream creator's engagement that comes from the floor
    reach = (F @ q(CENTRES)).tolist()
    res['reach'] = reach
    res['exploration'] = []
    for eps, W in ((0.0, None), (0.02, None), (0.05, None), (0.1, None), (0.2, None), (0.3, None)):
        thr = json.load(open(f'{RES}/threshold.json'))
        row = next(d for d in thr if (d['kw'] == {'eps': eps}) or (eps == 0.02 and d['param'] == 'base'))
        W = float(np.mean(row['rows'][0]['final']['welfare']))
        share = [eps * r / W for r in reach]
        n = [141, 39, 19]
        res['exploration'].append({'eps': eps, 'W': W, 'share': share, 'equal_sharing_unstable_from': [1 / (1 - s) for s in share],
                                   'concentrated_state_from': [concentrated_from(k, s) for k, s in zip(n, share)]})
    res['supply_variant'] = {
        'k1': [(float(l), supply_closed_form(l)) for l in np.linspace(0, 0.99, 100)],
        'k1_points': {str(l): supply_closed_form(l) for l in (0.25, 0.5, 0.75, 0.95)},
        'onset': {str(k): supply_onset(k) for k in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)}}
    json.dump(res, open(f'{RES}/analytics.json', 'w'))
    c = res['checks']
    print('Result 1:', c['result1']); print('G:', c['G'])
    print('Result 3:', c['result3'], 'closed form of g:', c['g_closed_form'], 'unserved below', res['composition']['unserved_below'])
    print('Result 2:', sorted({(r['rho'], r['gap']) for r in c['result2']}))
    print('Result 4:', c['result4'], c['result4_above_one'])
    print('symmetric capture:', max(abs(r['numeric'] - r['formula']) for r in c['result3_symmetric']))
    print('supply variant:', res['supply_variant']['k1_points'], res['supply_variant']['onset'], c['supply_k1_error'])
    print('masses', MASS, 'beta_min', res['composition']['beta_min'], 'reach', reach)
    for e in res['exploration']:
        print({k: np.round(v, 3).tolist() for k, v in e.items()})
    print('capture', {k: np.round(v, 2).tolist() for k, v in res['capture'].items()})


if __name__ == '__main__':
    main()
