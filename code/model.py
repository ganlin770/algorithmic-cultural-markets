"""
Creator-side dynamics under algorithmic allocation.

Agent-based model: N creators positioned in a 1-D style space [0,1] adapt
their position under exposure allocated by a recommender that mixes
personalized matching (exponent beta), popularity bias (exponent rho) and
uniform exploration (share eps). Audience tastes follow a fixed mixture
density. Crowding is endogenous: co-located creators split exposure.

Order of events within a period: allocation and engagement are computed at the
positions x(t); outcome measures are recorded for that same allocation; then
popularity, creator positions and churn are updated.

All results in the paper are produced by this module. No empirical data.
"""
import numpy as np

# ----------------------------- audience -----------------------------------

DEFAULT_MODES = [(0.60, 0.50, 0.08),   # mainstream   (height, centre, s.d.)
                 (0.25, 0.15, 0.05),   # niche A
                 (0.15, 0.85, 0.04)]   # niche B


def audience_components(grid, modes):
    """(J, G) array of mode components; the total over all cells is one.
    The first entry of each mode is a peak height, so the audience mass of a
    mode is its row sum (0.72, 0.19, 0.09 for DEFAULT_MODES)."""
    u = np.array([w * np.exp(-0.5 * ((grid - mu) / sig) ** 2) for w, mu, sig in modes])
    return u / u.sum()


def audience_density(grid, modes):
    return audience_components(grid, modes).sum(axis=0)


def heights_for_masses(masses, modes, G=201):
    """Peak heights that give the modes the requested audience masses."""
    grid = np.linspace(0, 1, G)
    raw = np.array([np.exp(-0.5 * ((grid - mu) / sig) ** 2).sum() for _, mu, sig in modes])
    h = np.asarray(masses, float) / raw
    h /= h.sum()
    return [(float(a), mu, sig) for a, (_, mu, sig) in zip(h, modes)]

# ----------------------------- simulation ---------------------------------

BINS = 25                               # style bins behind the headline entropies
BIN_SET = (10, 15, 25, 50, 100)         # alternatives for the robustness check


class Params:
    def __init__(self, **kw):
        self.N = 200            # creators
        self.G = 201            # audience taste grid
        self.T = 600            # periods
        self.burn = 400         # burn-in before measuring
        self.beta = 3.0         # personalization strength (match exponent)
        self.rho = 0.0          # popularity-bias exponent
        self.eps = 0.02         # exploration floor (uniform share)
        self.gamma = 0.0        # diversity-regularization exponent (0 = off)
        self.h = 0.05           # bandwidth of the crowding kernel
        self.sigma_e = 0.12     # taste-match kernel width
        self.lam = 0.20         # popularity EMA rate
        self.eta = 0.10         # per-period adaptation probability
        self.sigma_m = 0.03     # imitation noise
        self.p_innov = 0.05     # innovation prob within adaptation (random reposition)
        self.temp = 0.10        # Fermi temperature (payoff scale for switching)
        self.rel_payoff = False # True: Fermi rule compares e_i / mean(e)
        self.peers = 0          # 0: imitation of anyone; K > 0: of the K nearest on a ring
        self.churn = 0.02       # fraction of creators replaced per period
        self.p_entry_copy = 0.7 # entrant copies a success (vs uniform entry)
        self.audience = 0       # 0 = expected engagement; A > 0 = A sampled impressions
        self.v_spread = 0.0     # creator quality v ~ U[1 - v_spread, 1]
        self.modes = DEFAULT_MODES
        self.seed = 0
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


FINAL_KEYS = ('diversity', 'cdiversity', 'cd_between', 'cd_within',
              'welfare', 'gini', 'viable', 'neff', 'top1',
              'cov_main', 'cov_nicheA', 'cov_nicheB',
              'sup_main', 'sup_nicheA', 'sup_nicheB',
              'exp_main', 'exp_nicheA', 'exp_nicheB',
              'wel_main', 'wel_nicheA', 'wel_nicheB',
              'see_main', 'see_nicheA', 'see_nicheB')


def run(par, record_every=5, x0=None, s0=None, v0=None, return_state=False, frames=False):
    rng = np.random.default_rng(par.seed)
    aux = np.random.default_rng([par.seed, 777])     # separate stream: sampling and quality
    grid = np.linspace(0, 1, par.G)
    comp = audience_components(grid, par.modes)      # (J, G)
    f = comp.sum(axis=0)
    mass = comp.sum(axis=1)
    centres = np.array([m[1] for m in par.modes])
    N = par.N

    x = rng.uniform(0, 1, N) if x0 is None else x0.copy()
    s = np.full(N, 1.0 / N) if s0 is None else s0.copy()
    if par.v_spread > 0:
        v = aux.uniform(1 - par.v_spread, 1, N) if v0 is None else v0.copy()
    else:
        v = np.ones(N)

    def match(z):
        return np.exp(-(grid[:, None] - z[None, :]) ** 2 / (2 * par.sigma_e ** 2))

    Q = match(x)                                     # (G, N), updated only for movers
    B = np.power(np.clip(Q, 1e-12, None), par.beta)
    BQ = B * Q

    rec = {k: [] for k in ('t',) + FINAL_KEYS}
    hc_bins = {b: [] for b in BIN_SET}
    fr, cfr = [], []

    for t in range(par.T):
        # --- allocation: P(i|y) = eps/N + (1-eps) q^beta s^rho d^-gamma / sum(.) ---
        a = np.power(np.clip(s, 1e-12, None), par.rho)
        if par.gamma > 0:
            a = a / np.power(local_density(x, par.h), par.gamma)
        c = (1 - par.eps) * f / (B @ a)
        keep = t % record_every == 0 or t == par.T - 1
        if par.audience or keep:                     # full (G, N) matrix only when needed
            P = B * a
            P *= (1 - par.eps) / P.sum(axis=1, keepdims=True)
            P += par.eps / N

        # --- engagement ---
        if par.audience:                             # finite sample of impressions
            n_y = aux.multinomial(par.audience, f)
            on = np.flatnonzero(n_y)
            p_on = P[on]
            seen = aux.multinomial(n_y[on], p_on / p_on.sum(axis=1, keepdims=True))
            hits = aux.binomial(seen, Q[on] * v)
            e = hits.sum(axis=0) / par.audience      # realized: drives the dynamics
            e_bar = v * ((f @ (P * Q)))              # expected: used for the outcomes
            expo = f @ P
        else:                                        # expectation over the audience
            e = v * (a * (c @ BQ) + par.eps / N * (f @ Q))
            e_bar = e
            expo = a * (c @ B) + par.eps / N

        # --- record: same-period positions and exposure ---
        if keep:
            rec['t'].append(t)
            rec['diversity'].append(entropy_norm(x))
            for b in BIN_SET:
                hc_bins[b].append(entropy_norm(x, expo, b))
            rec['cdiversity'].append(hc_bins[BINS][-1])
            hb = entropy_between(x, expo, centres)
            rec['cd_between'].append(hb)
            rec['cd_within'].append(rec['cdiversity'][-1] - hb)
            rec['welfare'].append(float(e_bar.sum()))
            rec['gini'].append(gini(e_bar))
            rec['viable'].append(float(np.mean(e_bar > 0.5 * e_bar.mean())))
            share = expo / expo.sum()
            rec['neff'].append(float(1 / np.sum(share ** 2)))
            rec['top1'].append(float(share.max()))
            near = np.argmin(np.abs(x[:, None] - centres[None, :]), axis=1)
            wy = np.einsum('gn,gn->g', P, Q * v)     # expected engagement by taste
            for m, key in enumerate(('main', 'nicheA', 'nicheB')):
                if m < len(centres):
                    rec['cov_' + key].append(float(np.mean(np.abs(x - centres[m]) < 0.10)))
                    rec['sup_' + key].append(float(np.mean(near == m)))
                    rec['exp_' + key].append(float(share[near == m].sum()))
                    rec['wel_' + key].append(float(comp[m] @ wy / mass[m]))
                    seen_m = comp[m] @ P / mass[m]   # exposure of this audience by creator
                    rec['see_' + key].append(float(1 / np.sum(seen_m ** 2)))
                else:
                    for pre in ('cov_', 'sup_', 'exp_', 'wel_', 'see_'):
                        rec[pre + key].append(float('nan'))
            if frames:
                fr.append(np.histogram(x, bins=50, range=(0, 1))[0] / N)
                cfr.append(np.histogram(x, bins=50, range=(0, 1), weights=share)[0])

        # --- popularity: EMA of engagement shares ---
        s = (1 - par.lam) * s + par.lam * e / max(e.sum(), 1e-12)

        # --- creator adaptation: pairwise imitation (Fermi rule) ---
        moved = []
        idx = np.where(rng.random(N) < par.eta)[0]
        if idx.size:
            if par.peers:
                step = rng.integers(1, par.peers // 2 + 1, idx.size) * rng.choice([-1, 1], idx.size)
                j = (idx + step) % N
            else:
                j = rng.integers(0, N, idx.size)
            gap = e[j] - e[idx]
            if par.rel_payoff:
                gap = gap / max(e.mean(), 1e-12)
            p_sw = 1.0 / (1.0 + np.exp(np.clip(-gap / par.temp, -700, 700)))
            sw = rng.random(idx.size) < p_sw
            innov = rng.random(idx.size) < par.p_innov
            tgt = np.where(sw, x[j] + rng.normal(0, par.sigma_m, idx.size), x[idx])
            tgt = np.where(innov, rng.uniform(0, 1, idx.size), tgt)
            x[idx] = np.clip(tgt, 0, 1)
            moved.append(idx)

        # --- churn: worst performers replaced ---
        k = int(round(par.churn * N))
        if k:
            # sampled engagement contains exact ties, which are broken at random
            order = np.lexsort((aux.random(N), e)) if par.audience else np.argsort(e)
            worst = order[:k]
            copy = rng.random(k) < par.p_entry_copy
            if par.peers:                            # best of the neighbours on the ring
                near = (worst[:, None] + np.r_[-(par.peers // 2):0, 1:par.peers // 2 + 1]) % N
                src = near[np.arange(k), np.argmax(e[near], axis=1)]
            else:
                src = rng.choice(order[-max(N // 5, 1):], k)
            newx = np.where(copy, x[src] + rng.normal(0, par.sigma_m, k), rng.uniform(0, 1, k))
            x[worst] = np.clip(newx, 0, 1)
            s[worst] = e.mean() / max(e.sum(), 1e-12)
            if par.v_spread > 0:
                v[worst] = aux.uniform(1 - par.v_spread, 1, k)
            moved.append(worst)

        if moved:
            mv = np.unique(np.concatenate(moved))
            Q[:, mv] = match(x[mv])
            B[:, mv] = np.power(np.clip(Q[:, mv], 1e-12, None), par.beta)
            BQ[:, mv] = B[:, mv] * Q[:, mv]

    out = {k: np.array(val) for k, val in rec.items()}
    sel = out['t'] >= par.burn
    out['final'] = {k: float(np.mean(out[k][sel])) for k in FINAL_KEYS}
    out['final'].update({f'hc{b}': float(np.mean(np.array(hc_bins[b])[sel])) for b in BIN_SET})
    if frames:
        out['frames'], out['cframes'] = np.array(fr), np.array(cfr)
    if return_state:
        out['x'], out['s'], out['v'] = x, s, v
    return out

# ----------------------------- helpers -------------------------------------


def local_density(x, h):
    """d_i = mean over j of exp(-(x_i - x_j)^2 / 2h^2)."""
    D2 = (x[:, None] - x[None, :]) ** 2
    return np.exp(-D2 / (2 * h * h)).mean(axis=1)


def entropy_norm(x, w=None, bins=BINS):
    """Shannon entropy of the binned style distribution, divided by ln(bins).
    Weighted by exposure it is consumption diversity, unweighted supply diversity."""
    h, _ = np.histogram(x, bins=bins, range=(0, 1), weights=w)
    tot = h.sum()
    if tot <= 0:
        return 0.0
    p = h / tot
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))


def entropy_between(x, w, centres, bins=BINS):
    """Part of the binned entropy that is due to the split between styles (bins
    grouped by nearest audience centre); the remainder is within styles."""
    h, edges = np.histogram(x, bins=bins, range=(0, 1), weights=w)
    mid = (edges[:-1] + edges[1:]) / 2
    grp = np.argmin(np.abs(mid[:, None] - centres[None, :]), axis=1)
    p = np.array([h[grp == g].sum() for g in range(len(centres))]) / h.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))


def gini(v):
    v = np.sort(np.clip(v, 0, None))
    n = v.size
    if v.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))
