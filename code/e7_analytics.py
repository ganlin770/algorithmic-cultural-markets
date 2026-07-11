"""E7: reduced-model analytics — closed-form k=1 equilibrium (verified against
numerical root-finding) and saddle-node onset rho_c(k)."""
import json
import numpy as np
from model import reduced_equilibria

aM, mu = 0.6, 0.5

def pstar_k1(rho, aM=0.6, mu=0.5):
    if rho == 0:
        return aM
    d = (1 - mu) * rho
    A = -d * (2 * aM - 1)
    B = 2 * aM * d + rho - d - 1
    C = aM * (1 - rho)
    disc = B * B - 4 * A * C
    for r in ((-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)):
        if 0 < r < 1:
            return r
    return float('nan')

def main():
    for rho in np.linspace(0.01, 0.99, 20):     # verification: closed form vs numerics
        roots, _ = reduced_equilibria(aM, mu, float(rho), 1)
        assert abs(roots[0] - pstar_k1(rho)) < 1e-3, rho
    print('closed form matches numerical roots (k=1) to 1e-3')

    def n_eq(rho, k):
        return len(reduced_equilibria(aM, mu, rho, k, n=4001)[0])
    rows = []
    for k in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]:
        lo, hi = 0.0, 0.999
        if n_eq(hi, k) < 3:
            rows.append((k, None)); continue
        for _ in range(30):
            mid = (lo + hi) / 2
            if n_eq(mid, k) >= 3: hi = mid
            else: lo = mid
        rows.append((k, round(hi, 4)))
    json.dump({'aM': aM, 'mu': mu,
               'pstar_k1': [(float(r), float(pstar_k1(r))) for r in np.linspace(0, 0.99, 100)],
               'rho_c': [(float(k), (float(v) if v else None)) for k, v in rows]},
              open('../results/E7_analytics.json', 'w'))
    print('saved E7:', rows)

if __name__ == '__main__':
    main()
