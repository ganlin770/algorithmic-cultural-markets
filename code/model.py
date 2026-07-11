"""
Creator-side dynamics under algorithmic allocation.

Agent-based model: N creators positioned in a 1-D style space [0,1] adapt
their position under exposure allocated by a recommender that mixes
personalized matching (exponent beta), popularity bias (exponent rho) and
uniform exploration (share eps). Audience tastes follow a fixed mixture
density. Crowding is endogenous: co-located creators split exposure.

All results in the paper are produced by this module. No empirical data.
"""
import numpy as np

# ----------------------------- audience -----------------------------------

def audience_density(grid, modes):
    """Mixture of truncated Gaussians on [0,1]. modes: list of (weight, mu, sigma)."""
    f = np.zeros_like(grid)
    for w, mu, sig in modes:
        f += w * np.exp(-0.5 * ((grid - mu) / sig) ** 2)
    f /= f.sum()
    return f

DEFAULT_MODES = [(0.60, 0.50, 0.08),   # mainstream
                 (0.25, 0.15, 0.05),   # niche A
                 (0.15, 0.85, 0.04)]   # niche B

# ----------------------------- simulation ---------------------------------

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
        self.sigma_e = 0.12     # taste-match kernel width
        self.lam = 0.20         # popularity EMA rate
        self.eta = 0.10         # per-period adaptation probability
        self.sigma_m = 0.03     # imitation noise
        self.p_innov = 0.05     # innovation prob within adaptation (random reposition)
        self.temp = 0.10        # Fermi temperature (payoff scale for switching)
        self.churn = 0.02       # fraction of creators replaced per period
        self.p_entry_copy = 0.7 # entrant copies a success (vs uniform entry)
        self.modes = DEFAULT_MODES
        self.seed = 0
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


def run(par: Params, record_every=5, x0=None, s0=None, return_state=False):
    rng = np.random.default_rng(par.seed)
    grid = np.linspace(0, 1, par.G)
    f = audience_density(grid, par.modes)                    # (G,)

    x = rng.uniform(0, 1, par.N) if x0 is None else x0.copy()
    s = np.full(par.N, 1.0 / par.N) if s0 is None else s0.copy()

    hist_frames, chist_frames = [], []
    metrics = {k: [] for k in
        ('t', 'diversity', 'cdiversity', 'welfare', 'gini', 'viable',
         'cov_main', 'cov_nicheA', 'cov_nicheB', 'std_x')}

    for t in range(par.T):
        # --- allocation ---
        D2 = (grid[:, None] - x[None, :]) ** 2                # (G,N)
        Q = np.exp(-D2 / (2 * par.sigma_e ** 2))              # match propensity
        W = np.power(np.clip(Q, 1e-12, None), par.beta) * np.power(np.clip(s, 1e-12, None), par.rho)
        if par.gamma > 0:                                     # diversity regularization:
            dens = local_density(x, 0.05)                     # penalize crowded styles
            W = W / np.power(dens, par.gamma)
        P = W / W.sum(axis=1, keepdims=True)
        P = par.eps / par.N + (1 - par.eps) * P               # exploration floor

        # --- engagement (expected, unit audience mass) ---
        e = (f[:, None] * P * Q).sum(axis=0)                  # (N,)
        s = (1 - par.lam) * s + par.lam * e / max(e.sum(), 1e-12)

        # --- creator adaptation: pairwise imitation (Fermi rule) ---
        upd = rng.random(par.N) < par.eta
        idx = np.where(upd)[0]
        if idx.size:
            j = rng.integers(0, par.N, idx.size)
            p_sw = 1.0 / (1.0 + np.exp(-(e[j] - e[idx]) / par.temp))
            sw = rng.random(idx.size) < p_sw
            innov = rng.random(idx.size) < par.p_innov
            tgt = np.where(sw, x[j] + rng.normal(0, par.sigma_m, idx.size), x[idx])
            tgt = np.where(innov, rng.uniform(0, 1, idx.size), tgt)
            x[idx] = np.clip(tgt, 0, 1)

        # --- churn: worst performers replaced ---
        k = int(round(par.churn * par.N))
        if k:
            worst = np.argsort(e)[:k]
            copy = rng.random(k) < par.p_entry_copy
            best_pool = np.argsort(e)[-max(par.N // 5, 1):]
            src = rng.choice(best_pool, k)
            newx = np.where(copy, x[src] + rng.normal(0, par.sigma_m, k), rng.uniform(0, 1, k))
            x[worst] = np.clip(newx, 0, 1)
            s[worst] = e.mean() / max(e.sum(), 1e-12)

        # --- record ---
        if t % record_every == 0 or t == par.T - 1:
            hist_frames.append(np.histogram(x, bins=50, range=(0, 1))[0] / par.N)
            expo_now = (f[:, None] * P).sum(axis=0)
            chist_frames.append(np.histogram(x, bins=50, range=(0, 1), weights=expo_now)[0]
                                / max(expo_now.sum(), 1e-12))
            metrics['t'].append(t)
            metrics['diversity'].append(entropy_norm(x))
            expo = (f[:, None] * P).sum(axis=0)               # exposure per creator
            metrics['cdiversity'].append(entropy_norm_weighted(x, expo))
            metrics['welfare'].append(float((f[:, None] * P * Q).sum()))
            metrics['gini'].append(gini(e))
            metrics['viable'].append(float(np.mean(e > 0.5 / par.N)))
            for mi, key in enumerate(('cov_main', 'cov_nicheA', 'cov_nicheB')):
                if mi < len(par.modes):
                    metrics[key].append(float(np.mean(np.abs(x - par.modes[mi][1]) < 0.10)))
                else:
                    metrics[key].append(float('nan'))
            metrics['std_x'].append(float(np.std(x)))

    out = {k: np.array(v) for k, v in metrics.items()}
    out['frames'] = np.array(hist_frames)
    out['cframes'] = np.array(chist_frames)
    sel = out['t'] >= par.burn
    out['final'] = {k: float(np.mean(out[k][sel])) for k in
                    ('diversity', 'cdiversity', 'welfare', 'gini', 'viable',
                     'cov_main', 'cov_nicheA', 'cov_nicheB', 'std_x')}
    if return_state:
        out['x'], out['s'] = x, s
    return out

# ----------------------------- helpers -------------------------------------

def local_density(x, h):
    D2 = (x[:, None] - x[None, :]) ** 2
    return np.exp(-D2 / (2 * h * h)).mean(axis=1)

def entropy_norm(x, bins=25):
    h, _ = np.histogram(x, bins=bins, range=(0, 1))
    p = h / h.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))

def entropy_norm_weighted(x, w, bins=25):
    """Entropy of the style distribution weighted by exposure — diversity of
    what audiences actually see, as opposed to what creators supply."""
    h, _ = np.histogram(x, bins=bins, range=(0, 1), weights=w)
    tot = h.sum()
    if tot <= 0:
        return 0.0
    p = h / tot
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))

def gini(v):
    v = np.sort(np.clip(v, 0, None))
    n = v.size
    if v.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum()))

# ------------------------ reduced two-type model ---------------------------

def reduced_payoffs(p, aM, mu, rho, k):
    """Two content types; leakage of niche audience toward mainstream content
    is rho * ranking(S_M) with ranking sharpness k (S = supply share proxy).
    Returns per-creator payoffs (piM, piN)."""
    aN = 1 - aM
    SM, SN = p, 1 - p
    rank = SM ** k / (SM ** k + SN ** k) if (SM > 0 or SN > 0) else 0.5
    leak_MN = rho * rank            # niche users shown mainstream content
    leak_NM = rho * (1 - rank)      # mainstream users shown niche content
    # Engagement bookkeeping:
    #  mainstream users: (1-leak_NM) exposures to M content (match=1), leak_NM to N (match=mu)
    #  niche users:      (1-leak_MN) exposures to N content (match=1), leak_MN to M (match=mu)
    EM = aM * (1 - leak_NM) * 1.0 + aN * leak_MN * mu
    EN = aN * (1 - leak_MN) * 1.0 + aM * leak_NM * mu
    piM = EM / max(p, 1e-9)
    piN = EN / max(1 - p, 1e-9)
    return piM, piN

def reduced_flow(p, aM, mu, rho, k, scale=1.0):
    piM, piN = reduced_payoffs(p, aM, mu, rho, k)
    return scale * p * (1 - p) * (piM - piN)

def reduced_equilibria(aM, mu, rho, k, n=20001):
    ps = np.linspace(1e-6, 1 - 1e-6, n)
    fl = np.array([reduced_flow(p, aM, mu, rho, k) for p in ps])
    roots, stab = [], []
    sign = np.sign(fl)
    for i in range(n - 1):
        if sign[i] != sign[i + 1] and sign[i] != 0:
            r = ps[i] + (ps[i + 1] - ps[i]) * abs(fl[i]) / (abs(fl[i]) + abs(fl[i + 1]))
            roots.append(r)
            stab.append(fl[i] > 0)      # flow decreasing through root => stable
    return roots, stab
