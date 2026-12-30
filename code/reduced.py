"""
Reduced models.

Main text (Sects. 3.3 and 4): two styles, mainstream M (audience mass aM >= 1/2)
and niche (aN = 1 - aM). The match is 1 within a style and mu < 1 across styles.
The allocation rule is that of the agent-based model, so a mismatched item has
weight kappa = mu ** beta and popularity enters as s ** rho, where s is a share
of recent engagement. S is the popularity share of M, p its supply share.

Appendix B: the variant in which the ranking depends on supply shares.
"""
import numpy as np


def phi(S, rho, kappa, aM, mu, nM=1.0, nN=1.0):
    """Engagement share of M when popularity S (1 - S) is spread evenly over
    nM (nN) creators; Eq. (8) of the paper for nM = nN = 1."""
    wM = nM ** (1 - rho) * S ** rho
    wN = nN ** (1 - rho) * (1 - S) ** rho
    X = wM / (wM + kappa * wN)               # mainstream audience on M content
    Y = kappa * wM / (kappa * wM + wN)       # niche audience on M content
    EM = aM * X + (1 - aM) * mu * Y
    EN = aM * mu * (1 - X) + (1 - aM) * (1 - Y)
    return EM / (EM + EN)


def pstar(kappa, aM):
    """Result 1: supply share of M when all creators earn the same."""
    return 1.0 if kappa >= (1 - aM) / aM else (aM - kappa * (1 - aM)) / (1 - kappa)


def elasticity(w, kappa, aM, mu):
    """chi = d ln(E_M / E_N) / d ln w, with w the ratio of ranking weights (Appendix A)."""
    X, Y, aN = w / (w + kappa), kappa * w / (kappa * w + 1), 1 - aM
    Xc, Yc = kappa / (w + kappa), 1 / (kappa * w + 1)
    EM, EN = aM * X + aN * mu * Y, aM * mu * Xc + aN * Yc
    return (aM * X * Xc + aN * mu * Y * Yc) / EM + (aM * mu * X * Xc + aN * Y * Yc) / EN


def ideal_free(Q, f, beta, tol=1e-13):
    """Supply shares of creators placed at given positions (columns of Q) at which
    every occupied position earns the same per creator, for audience density f."""
    K = Q ** beta
    p = np.full(Q.shape[1], 1 / Q.shape[1])
    for _ in range(400000):
        pay = ((f / (K @ p))[:, None] * Q * K).sum(axis=0)
        new = p * (1 + 0.1 * (pay / (p @ pay) - 1))
        new /= new.sum()
        if np.abs(new - p).max() < tol:
            break
        p = new
    return p


def fixed_points(rho, kappa, aM, mu, n=4000):
    """Interior fixed points of S -> phi(S) with one leading creator per style,
    found in log-odds z = ln(S / (1 - S)); returns [(S, stable), ...]."""
    z = np.linspace(-80.0, 80.0, n)
    lk = np.log(kappa) if kappa > 0 else -np.inf
    with np.errstate(divide='ignore'):
        lmu = np.log(mu)

    def h(u):                                # log-odds of phi(S) minus log-odds of S
        w = rho * u
        dx, dy = np.logaddexp(w, lk), np.logaddexp(lk + w, 0.0)
        lEM = np.logaddexp(np.log(aM) + w - dx, np.log(1 - aM) + lmu + lk + w - dy)
        lEN = np.logaddexp(np.log(aM) + lmu + lk - dx, np.log(1 - aM) - dy)
        return lEM - lEN - u
    v, out = h(z), []
    for i in np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:])):
        lo, hi, s = z[i], z[i + 1], np.sign(v[i])
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.sign(h(mid)) == s else (lo, mid)
        out.append((1 / (1 + np.exp(-(lo + hi) / 2)), bool(s > 0)))
    return out


def rho_capture(kappa, aM, mu, hi=12.0):
    """Largest rho at which both styles can keep a leading creator (nan if above hi)."""
    def keeps(r):
        return any(st for _, st in fixed_points(r, kappa, aM, mu))
    lo = 1.0 + 1e-6
    if not keeps(lo):
        return 1.0
    if keeps(hi):
        return np.nan
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if keeps(mid) else (lo, mid)
    return (lo + hi) / 2


def g_curve(U, kappa, aM, mu):
    """g(U) = U - ln(E_M / E_N) in the closed form of Eq. (A1), with U = ln w."""
    aN = 1 - aM
    A, B = kappa * (aM + mu * aN), aM + mu * kappa ** 2 * aN
    C, D = aN + mu * kappa ** 2 * aM, kappa * (aN + mu * aM)
    return np.logaddexp(np.log(C) + U, np.log(D)) - np.logaddexp(np.log(A) + U, np.log(B))


def rho_cap(kappa, aM, mu):
    """Eq. (A8); for aM = 1/2 the supremum is Eq. (11)."""
    if aM == 0.5:
        return (1 + kappa) * (1 + mu * kappa) / (2 * kappa * (1 + mu))
    U = np.concatenate([np.geomspace(1e-6, 1, 20000), np.linspace(1, 400, 200000)])
    return float((U / (U - g_curve(U, kappa, aM, mu))).max())


def concentrated_from(n, share):
    """Smallest rho at which a state with one leader exists among n co-located
    creators who draw a given share of their engagement from the exploration floor."""
    s = np.linspace(2 / n, 1 - 1e-9, 20001)

    def exists(r):
        w, o = s ** r, (n - 1) * ((1 - s) / (n - 1)) ** r
        return (share / n + (1 - share) * w / (w + o) > s).any()
    lo, hi = 1.0, 1 / (1 - share) + 0.3
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if exists(mid) else (mid, hi)
    return float(hi)

# ------------------------------------------- Appendix B: ranking by supply shares


def supply_gap(p, aM, mu, leak, k):
    """pi_M(p) - pi_N(p) with ranking function R(p) = p^k / (p^k + (1-p)^k)."""
    R = p ** k / (p ** k + (1 - p) ** k)
    EM = aM * (1 - leak * (1 - R)) + (1 - aM) * leak * R * mu
    EN = (1 - aM) * (1 - leak * R) + aM * leak * (1 - R) * mu
    return EM / p - EN / (1 - p)


def supply_equilibria(aM, mu, leak, k, n=20001):
    p = np.linspace(1e-6, 1 - 1e-6, n)
    v = supply_gap(p, aM, mu, leak, k)
    i = np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:]))
    return [(float(p[j] + (p[j + 1] - p[j]) * abs(v[j]) / (abs(v[j]) + abs(v[j + 1]))), bool(v[j] > 0)) for j in i]


def supply_onset(k, aM=0.6, mu=0.5):
    """Smallest leakage at which three equilibria exist (None if there is none)."""
    lo, hi = 0.0, 0.9999
    if len(supply_equilibria(aM, mu, hi, k)) < 3:
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(supply_equilibria(aM, mu, mid, k)) >= 3 else (mid, hi)
    return hi


def supply_closed_form(leak, aM=0.6, mu=0.5):
    """Interior root of the quadratic for k = 1."""
    d = (1 - mu) * leak
    if d == 0:
        return aM
    c = [-d * (2 * aM - 1), 2 * aM * d + leak - d - 1, aM * (1 - leak)]
    return float([r for r in np.roots(c).real if 0 < r < 1][0])
