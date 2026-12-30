"""Figures 1-8 of the paper. Reads ../results/, writes ../figures/FigN.eps, .tif and .png."""
import io, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from model import audience_density, DEFAULT_MODES

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, '..', 'results'), os.path.join(HERE, '..', 'figures')
W = 174 / 25.4                                        # full text width, inches
BLUE, RED, GREEN, INK, MUTED = '#2a6fc9', '#d9552b', '#1f8f5f', '#1a1a1a', '#666666'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f4f8fd', '#c3daf3', '#7fb0e4', '#3a7cc9', '#1d4f94', '#0d2c5a'])
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
    'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'axes.edgecolor': INK,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'lines.linewidth': 1.4, 'lines.markersize': 4.2, 'legend.frameon': False, 'legend.handlelength': 1.9,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600})


def load(name):
    return json.load(open(f'{RES}/{name}.json'))


def mean(f, k):
    return float(np.mean(f[k]))


def ci(f, k):
    v = np.asarray(f[k])
    return 1.96 * v.std(ddof=1) / np.sqrt(v.size)


def tint(c, t=0.75):
    return tuple(1 - (1 - v) * (1 - t) for v in to_rgb(c))


def panel(ax, letter, dx=-0.17, dy=1.03):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def band(ax, x, m, h, c, **kw):
    ax.fill_between(x, np.subtract(m, h), np.add(m, h), color=tint(c), lw=0, zorder=1)
    ax.plot(x, m, color=c, zorder=3, **kw)


def save(fig, n):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(f'{FIG}/Fig{n}.eps')
    buf = io.BytesIO(); fig.savefig(buf, dpi=600, format='png')
    Image.open(buf).convert('RGB').save(f'{FIG}/Fig{n}.tif', compression='tiff_lzw', dpi=(600, 600))    # RGB, no transparency
    fig.savefig(f'{FIG}/Fig{n}.png', dpi=300)
    plt.close(fig)
    print('Fig', n)

# ------------------------------------------------------------------ Fig. 1


def fig1():
    fig = plt.figure(figsize=(W, 72 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 174); ax.set_ylim(0, 72); ax.axis('off')
    lo, hi = 14, 56                                   # vertical extent of the style space
    y = lambda s: lo + s * (hi - lo)
    # creators
    pos = np.array([.09, .12, .15, .17, .21, .38, .42, .45, .47, .49, .505, .52, .54, .57, .6, .63, .81, .845, .875])
    ax.plot([24, 24], [lo, hi], color=MUTED, lw=.7)
    ax.scatter(np.full(pos.size, 24), y(pos), s=14, marker='o', color=RED, zorder=4, lw=.5, ec='white')
    ax.text(24, 63.5, 'Creators', ha='center', fontsize=9, fontweight='bold')
    ax.text(24, 59, r'styles $x_i$', ha='center')
    # platform
    ax.add_patch(Rectangle((60, 21), 54, 31, fc='white', ec=INK, lw=1))
    ax.text(87, 63.5, 'Platform', ha='center', fontsize=9, fontweight='bold')
    ax.text(87, 59, 'allocation rule', ha='center')
    ax.text(87, 44.5, r'exposure $\propto\ q(x_i,y)^{\beta}\, s_i^{\,\rho}$', ha='center', fontsize=9.5)
    ax.text(87, 37.6, r'plus a uniform share $\varepsilon$', ha='center')
    ax.plot([64, 110], [34.3, 34.3], color='#bbbbbb', lw=.6)
    ax.text(87, 28.6, r'popularity $s_i$: moving average', ha='center')
    ax.text(87, 24.2, r'of engagement shares, rate $\lambda$', ha='center')
    # audience
    g = np.linspace(0, 1, 300); f = audience_density(g, DEFAULT_MODES); f = f / f.max() * 17
    ax.fill_betweenx(y(g), 146, 146 + f, color=tint(BLUE, .7), lw=0)
    ax.plot(146 + f, y(g), color=BLUE, lw=1.2); ax.plot([146, 146], [lo, hi], color=MUTED, lw=.7)
    ax.text(152, 63.5, 'Audience', ha='center', fontsize=9, fontweight='bold')
    ax.text(152, 59, r'tastes $y \sim f(y)$', ha='center')
    for c, lab in ((.5, 'mainstream'), (.15, 'niche A'), (.85, 'niche B')):
        ax.text(144.5, y(c), lab, ha='right', va='center', fontsize=8, color=MUTED)

    def arrow(p0, p1, c=INK, rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9, lw=1.1, color=c,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
    arrow((28, 36), (59, 36)); ax.text(43.5, 37.6, 'content', ha='center')
    arrow((115, 46), (133, 46)); ax.text(124, 47.6, 'exposure', ha='center')
    arrow((133, 27), (115, 27), GREEN); ax.text(124, 28.6, 'engagement', ha='center')
    ax.plot([87, 87, 24], [21, 6, 6], color=GREEN, lw=1.1); arrow((24, 6), (24, 12.6), GREEN)
    ax.text(55, 8, r'engagement $e_i$ received by each creator', ha='center')
    ax.text(55, 1.8, 'imitation, innovation and turnover of creators', ha='center', color=MUTED)
    save(fig, 1)

# ------------------------------------------------------------------ Fig. 2


def fig2():
    A, C, K = load('analytics'), load('composition'), load('capture')
    fig, axs = plt.subplots(2, 2, figsize=(W, 132 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.06, h_pad=.06, wspace=.06, hspace=.06)
    ax = axs[0, 0]; panel(ax, 'a')
    b = np.array(A['composition']['beta']); T = np.array(A['composition']['three_types'])
    for j, (key, c, mk, lab, yy) in enumerate((('sup_main', BLUE, 'o', 'mainstream', .79), ('sup_nicheA', RED, 's', 'niche A', .25),
                                               ('sup_nicheB', GREEN, '^', 'niche B', .025))):
        ax.plot(b, T[:, j], color=c, zorder=2)
        for rho, fc in ((0.0, c), (0.9, 'white')):
            r = [x for x in C if x['kw']['rho'] == rho and x['kw']['beta'] <= 4]
            ax.plot([x['kw']['beta'] for x in r], [mean(x['final'], key) for x in r], mk, color=c, mfc=fc, mew=.9,
                    ms=5.6 if rho == 0 else 2.8, zorder=3 if rho == 0 else 4)
        ax.text(3.0, yy, lab, ha='center', color=INK)
    ax.set(xlabel=r'personalization $\beta$', ylabel='share of creators', xlim=(0, 4.15), ylim=(-.03, 1.04))
    ax.legend(handles=[Line2D([], [], color=MUTED, label='equal-payoff mix'),
                       Line2D([], [], color=MUTED, marker='o', ls='', ms=5.6, label=r'simulated, $\rho=0$'),
                       Line2D([], [], color=MUTED, marker='o', mfc='white', ls='', ms=2.8, label=r'simulated, $\rho=0.9$')],
              loc='upper right', bbox_to_anchor=(1.0, .635), borderaxespad=0)

    ax = axs[0, 1]; panel(ax, 'b')
    sty = {'0.8': (BLUE, '-'), '0.9': (BLUE, '--'), '1.0': (MUTED, '-'), '1.05': (RED, ':'), '1.1': (RED, '--'), '1.2': (RED, '-')}
    for r, (c, ls) in sty.items():
        v = np.array(A['pair_paths'][r]); ax.plot(np.arange(v.size), v, color=c, ls=ls)
    ax.set_yscale('log'); ax.set(xlim=(0, 300), ylim=(.55, 1000), xlabel='period', ylabel=r'popularity ratio $s_i/s_j$')
    ax.set_yticks([1, 10, 100, 1000], ['1', '10', '100', '1000']); ax.minorticks_off()
    for r, x, yv in (('1.2', 57, 230), ('1.1', 112, 230), ('1.05', 222, 72), ('1.0', 296, 1.78)):
        ax.text(x, yv, (r'$\rho=$' if r == '1.2' else '') + r, ha='right')
    ax.text(296, .66, '0.8 and 0.9', ha='right')

    ax = axs[1, 0]; panel(ax, 'c')
    P = [(r, s, st) for r, s, st in A['branches_beta1']]
    st = np.array([(r, s) for r, s, k in P if k]); un = np.array([(r, s) for r, s, k in P if not k])
    ax.plot(st[:, 0], st[:, 1], color=BLUE, lw=2)
    up = un[un[:, 1] > np.interp(un[:, 0], st[:, 0], st[:, 1], right=.5)]
    # split the unstable branches into the one above and the one below the stable branch
    end = st[-1]
    a = un[(un[:, 0] <= end[0]) & (un[:, 1] > np.interp(un[:, 0], st[:, 0], st[:, 1]))]
    d = un[~((un[:, 0] <= end[0]) & (un[:, 1] > np.interp(un[:, 0], st[:, 0], st[:, 1])))]
    ax.plot(a[:, 0], a[:, 1], color=RED, ls='--'); ax.plot(d[:, 0], d[:, 1], color=RED, ls='--')
    for yv in (0, 1):
        ax.plot([1, 4], [yv, yv], color=BLUE, lw=2, clip_on=False)
    ax.axvline(1, color=MUTED, lw=.7, ls=':')
    ax.text(1.12, .63, 'both styles keep a leader'); ax.text(4, .945, 'mainstream takes all', ha='right', va='top')
    ax.text(1.12, .045, 'niche takes all', va='bottom')
    ax.set(xlabel=r'popularity bias $\rho$', ylabel='mainstream popularity share $S$', xlim=(.9, 4.05), ylim=(-.03, 1.03))
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=2, label='stable'), Line2D([], [], color=RED, ls='--', label='unstable')],
              loc='center right', bbox_to_anchor=(1, .36), borderaxespad=0)

    ax = axs[1, 1]; panel(ax, 'd')
    H = half_match(K)
    for key, c, mk, ls, lab in (('nicheA', RED, 's', '-', 'niche A'), ('nicheB', GREEN, '^', '--', 'niche B')):
        ax.plot(A['capture']['beta'], A['capture'][key], color=c, ls=ls)
        h = np.array(H[key]); ax.errorbar(h[:, 0], h[:, 1], yerr=[h[:, 1] - h[:, 2], h[:, 3] - h[:, 1]], fmt=mk, color=c,
                                          ms=5, elinewidth=.9, capsize=2)
    ax.set(xlabel=r'personalization $\beta$', ylabel=r'$\rho$ at which own content is lost', xlim=(.4, 4.15), ylim=(.8, 8.5))
    ax.legend(handles=[Line2D([], [], color=RED, label='niche A, reduced model'), Line2D([], [], color=RED, marker='s', ls='', ms=5, label='niche A, simulated'),
                       Line2D([], [], color=GREEN, ls='--', label='niche B, reduced model'), Line2D([], [], color=GREEN, marker='^', ls='', ms=5, label='niche B, simulated')],
              loc='upper left', borderaxespad=0.2)
    save(fig, 2)


def cross(x, y, lev, down=True):
    y = np.asarray(y) if down else -np.asarray(y); lev = lev if down else -lev
    for i in range(len(x) - 1):
        if y[i] >= lev > y[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (y[i] - lev) / (y[i] - y[i + 1])
    return np.nan


def half_match(K, boot=1000):
    """rho at which the match of a niche audience has fallen to half its value at rho = 0,
    with a bootstrap interval over seeds: {audience: [(beta, value, low, high)]}."""
    out, g = {}, np.random.default_rng(0)
    for a in ('nicheA', 'nicheB'):
        out[a] = []
        for b in sorted({r['kw']['beta'] for r in K}):
            rs = sorted((r for r in K if r['kw']['beta'] == b), key=lambda r: r['kw']['rho'])
            x = [r['kw']['rho'] for r in rs]; M = np.array([r['final']['wel_' + a] for r in rs]); n = M.shape[1]
            f = lambda Z: cross(x[1:], Z.mean(1)[1:], Z.mean(1)[0] / 2)
            bt = [f(M[:, g.integers(0, n, n)]) for _ in range(boot)]
            out[a].append((b, f(M), *np.nanpercentile(bt, [2.5, 97.5])))
    return out

# ------------------------------------------------------------------ Fig. 3


def fig3():
    E = [r for r in load('regimes') if 'example' in r]
    fig, axs = plt.subplots(2, len(E), figsize=(W, 88 / 25.4), sharex=True, sharey=True, layout='constrained')
    for c, r in enumerate(E):
        for i, k in enumerate(('frames', 'cframes')):
            ax = axs[i, c]; A = np.array(r['example'][k]).T
            im = ax.imshow(A, aspect='auto', origin='lower', cmap=SEQ, extent=[0, r['example']['t'][-1], 0, 1], vmin=0, vmax=.25,
                           interpolation='none')
            for m in DEFAULT_MODES:
                ax.axhline(m[1], color=RED, ls=':', lw=.8)
            ax.spines[['top', 'right']].set_visible(True); ax.set_yticks([0, .5, 1], ['0', '0.5', '1']); ax.set_xticks([0, 300, 600])
            ax.text(0, 1.03, 'abcdefgh'[i * len(E) + c], transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
        axs[0, c].text(.5, 1.04, r'$\rho=%s$' % ('0' if r['kw']['rho'] == 0 else r['kw']['rho']), transform=axs[0, c].transAxes, ha='center', va='bottom')
        axs[1, c].set_xlabel('period')
    axs[0, 0].set_ylabel('style (creators)'); axs[1, 0].set_ylabel('style (exposure)')
    cb = fig.colorbar(im, ax=axs, fraction=.025, pad=.015, extend='max'); cb.set_label('share per style bin'); cb.outline.set_linewidth(.6)
    save(fig, 3)

# ------------------------------------------------------------------ Fig. 4


def fig4():
    T, P = load('transition'), load('phase')
    fig, axs = plt.subplots(2, 2, figsize=(W, 132 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.06, h_pad=.06, wspace=.06, hspace=.06)
    ax = axs[0, 0]; panel(ax, 'a')
    for b, c, ls, mk in ((1.0, RED, '--', 's'), (3.0, BLUE, '-', 'o'), (6.0, GREEN, ':', '^')):
        r = [x for x in T if x['kw']['beta'] == b]
        ax.errorbar([x['kw']['rho'] for x in r], [mean(x['final'], 'gini') for x in r], yerr=[ci(x['final'], 'gini') for x in r],
                    color=c, ls=ls, marker=mk, ms=3.6, elinewidth=.8, label=r'$\beta=%d$' % b)
    ax.axvline(1, color=MUTED, lw=.7, ls=':'); ax.legend(loc='lower right')
    ax.set(xlabel=r'popularity bias $\rho$', ylabel='engagement inequality (Gini)', ylim=(0, 1.02))
    r = [x for x in T if x['kw']['beta'] == 3.0]; x = [v['kw']['rho'] for v in r]
    ax = axs[0, 1]; panel(ax, 'b')
    for k, c, ls, mk in (('diversity', GREEN, '--', '^'), ('cdiversity', BLUE, '-', 'o'), ('cd_between', RED, ':', 's')):
        ax.errorbar(x, [mean(v['final'], k) for v in r], yerr=[ci(v['final'], k) for v in r], color=c, ls=ls, marker=mk, ms=3.6, elinewidth=.8)
    ax.axvline(1, color=MUTED, lw=.7, ls=':')
    ax.text(1.6, .81, r'supply $H_s$', ha='right'); ax.text(1.6, .455, r'consumption $H_c$', ha='right')
    ax.text(1.6, .165, r'part of $H_c$ between styles', ha='right')
    ax.set(xlabel=r'popularity bias $\rho$', ylabel='normalized entropy', ylim=(0, 1))
    ax = axs[1, 0]; panel(ax, 'c')
    for k, c, ls, mk, lab in (('see_main', BLUE, '-', 'o', 'mainstream'), ('see_nicheA', RED, '--', 's', 'niche A'), ('see_nicheB', GREEN, ':', '^', 'niche B')):
        ax.plot(x, [mean(v['final'], k) for v in r], color=c, ls=ls, marker=mk, ms=3.6, label=lab)
    ax.set_yscale('log'); ax.set_yticks([1, 10, 100], ['1', '10', '100']); ax.minorticks_off()
    ax.axvline(1, color=MUTED, lw=.7, ls=':'); ax.legend(loc='upper right')
    ax.set(xlabel=r'popularity bias $\rho$', ylabel='effective number of creators\nreaching the audience', ylim=(.9, 300))
    ax = axs[1, 1]; panel(ax, 'd')
    nr = len(P['rhos']); nb = len(P['betas'])
    Z = np.array([[(.188 * mean(P['rows'][i * nr + j]['final'], 'wel_nicheA') + .090 * mean(P['rows'][i * nr + j]['final'], 'wel_nicheB')) / .278
                   for j in range(nr)] for i in range(nb)])
    edges = lambda v: np.concatenate([[v[0] - (v[1] - v[0]) / 2], (v[1:] + v[:-1]) / 2, [v[-1] + (v[-1] - v[-2]) / 2]])
    rx, by = np.array(P['rhos']), np.array(P['betas'])
    ey = np.arange(nb + 1)
    im = ax.pcolormesh(np.maximum(edges(rx), 0), ey, Z, cmap=SEQ, vmin=0, vmax=1, edgecolors='face', linewidth=.2)
    ax.set_yticks(np.arange(nb) + .5, ['%g' % b for b in by]); ax.axvline(1, color=RED, lw=1, ls=':')
    ax.spines[['top', 'right']].set_visible(True)
    ax.set(xlabel=r'popularity bias $\rho$', ylabel=r'personalization $\beta$', xlim=(0, 4))
    cb = fig.colorbar(im, ax=ax, fraction=.05, pad=.02); cb.set_label('match of the niche audiences'); cb.outline.set_linewidth(.6)
    save(fig, 4)

# ------------------------------------------------------------------ Fig. 5


def location(d, boot=1000):
    """rho at which mean inequality passes one half, with a bootstrap interval over seeds."""
    M = np.array([r['final']['gini'] for r in d['rows']]); n = M.shape[1]; g = np.random.default_rng(0)
    f = lambda Z: cross(d['rhos'], Z.mean(1), .5, down=False)
    return (f(M), *np.nanpercentile([f(M[:, g.integers(0, n, n)]) for _ in range(boot)], [2.5, 97.5]))


def fig5():
    T, U, A = load('threshold'), load('audience'), load('analytics')
    base = location(next(d for d in T if d['param'] == 'base'))
    fig, axs = plt.subplots(2, 2, figsize=(W, 120 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.06, h_pad=.06, wspace=.06, hspace=.06)
    for ax, let, par, b0, lab in ((axs[0, 0], 'a', 'lam', .2, r'popularity updating rate $\lambda$'),
                                  (axs[0, 1], 'b', 'eps', .02, r'exploration share $\varepsilon$'),
                                  (axs[1, 0], 'c', 'N', 200, r'number of creators $N$')):
        panel(ax, let)
        pts = sorted([(b0, *base)] + [(d['kw'][par], *location(d)) for d in T if d['param'] == par])
        p = np.array(pts)
        if par == 'eps':
            e = [v['eps'] for v in A['exploration']]
            up = [v['equal_sharing_unstable_from'][0] for v in A['exploration']]; lo = [v['concentrated_state_from'][0] for v in A['exploration']]
            ax.fill_between(e, lo, up, color='#e6e6e6', lw=0); ax.annotate('equal sharing and\nconcentration both stable', xy=(.232, 1.205), xytext=(.105, 1.262), ha='center', va='center',
                        arrowprops=dict(arrowstyle='-', color=MUTED, lw=.7, shrinkA=1, shrinkB=0))
        ax.axhline(1, color=MUTED, lw=.7, ls=':')
        ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], color=BLUE, marker='o', ms=4.5, elinewidth=.9, capsize=2)
        ax.set(xlabel=lab, ylabel=r'transition $\rho_c$', ylim=(.97, 1.33) if par == 'eps' else (.97, 1.16))
        if par != 'eps':
            ax.set_xscale('log'); ax.set_xticks(p[:, 0], ['%g' % v for v in p[:, 0]]); ax.minorticks_off()
    ax = axs[1, 1]; panel(ax, 'd')
    for d, c, ls, mk, lab in zip(U, (INK, BLUE, GREEN, RED), ('-', '--', '-.', ':'), ('o', 's', '^', 'D'), ('expected engagement', '10,000 impressions', '2,000 impressions', '500 impressions')):
        ax.plot(d['rhos'], [mean(r['final'], 'neff') for r in d['rows']], color=c, ls=ls, marker=mk, ms=3.8, label=lab)
    ax.set_yscale('log'); ax.set_yticks([1, 10, 100], ['1', '10', '100']); ax.minorticks_off(); ax.axvline(1, ymin=.45, color=MUTED, lw=.7, ls=':')
    ax.set(xlabel=r'popularity bias $\rho$', ylabel='effective number of creators', ylim=(.35, 320)); ax.legend(loc='lower left', borderaxespad=.1)
    save(fig, 5)

# ------------------------------------------------------------------ Fig. 6


def fig6():
    R = load('ramps')
    get = lambda pi, pc: next(c for c in R if c['cell'] == dict(geometry='isolated', sigma_m=0.015, p_innov=pi, p_entry_copy=pc))
    fig, axs = plt.subplots(1, 2, figsize=(W, 66 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.06, h_pad=.04, wspace=.06)
    for ax, let, k, lab in ((axs[0], 'a', 'sup_nicheA', 'share of creators in the niche'), (axs[1], 'b', 'cdiversity', r'consumption diversity $H_c$')):
        panel(ax, let)
        for (pi, pc), c, mk in (((0.05, 0.7), BLUE, 'o'), ((0.0, 1.0), RED, 's')):
            runs = get(pi, pc)['runs']
            for leg, ls, fc in (('up', '-', c), ('dn', '--', 'white')):
                x = [p['rho'] for p in runs[0]['path'] if p['leg'] == leg]
                M = np.array([[p[k] for p in r['path'] if p['leg'] == leg] for r in runs])
                ax.errorbar(x, M.mean(0), yerr=1.96 * M.std(0, ddof=1) / np.sqrt(len(runs)), color=c, ls=ls, marker=mk, mfc=fc, ms=4, elinewidth=.8)
        ax.set(xlabel=r'popularity bias $\rho$', ylabel=lab, ylim=(-.012, .34) if let == 'a' else (0, .72))
    axs[1].legend(handles=[Line2D([], [], color=BLUE, marker='o', ms=4, label='innovation and random entry'), Line2D([], [], color=RED, marker='s', ms=4, label='imitation only'),
                           Line2D([], [], color=MUTED, label=r'$\rho$ rising'), Line2D([], [], color=MUTED, ls='--', label=r'$\rho$ falling')], loc='lower left', borderaxespad=.1)
    save(fig, 6)

# ------------------------------------------------------------------ Fig. 7

LEVERS = (('exploration', BLUE, 'o', '-', r'raise exploration $\varepsilon$ to 0.30'), ('divreg', GREEN, 's', '--', r'raise regularization $\gamma$ to 1.5'),
          ('derank', RED, '^', '-', r'lower popularity bias $\rho$ to 0'))


def fig7():
    P = load('policy')
    fig, axs = plt.subplots(1, 3, figsize=(W, 74 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.05, h_pad=.04, wspace=.05)
    for ax, let in zip(axs, 'abc'):
        panel(ax, let, dx=-.24)
    for fam, c, mk, ls, lab in LEVERS:
        r = P[fam]; s = np.linspace(0, 1, len(r))
        axs[0].plot([mean(v['final'], 'cdiversity') for v in r], [mean(v['final'], 'welfare') for v in r], color=c, marker=mk, ls=ls, ms=4, label=lab)
        axs[1].plot(s, [mean(v['final'], 'viable') for v in r], color=c, marker=mk, ls=ls, ms=4)
        axs[2].plot(s, [(.188 * mean(v['final'], 'wel_nicheA') + .090 * mean(v['final'], 'wel_nicheB')) / .278 for v in r], color=c, marker=mk, ls=ls, ms=4)
    q0 = P['derank'][0]['final']
    axs[0].plot(mean(q0, 'cdiversity'), mean(q0, 'welfare'), '*', color=INK, ms=11, zorder=5, label='collapsed market')
    axs[0].set(xlabel=r'consumption diversity $H_c$', ylabel=r'audience welfare $W$', xlim=(.34, .68), ylim=(.74, .885))
    axs[1].set(xlabel='strength of the lever', ylabel='share of viable creators', ylim=(-.03, 1.04))
    axs[2].set(xlabel='strength of the lever', ylabel='match of the niche audiences', ylim=(.58, .95))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncols=2, columnspacing=2.2)
    save(fig, 7)

# ------------------------------------------------------------------ Fig. 8


def fig8():
    I, S = load('incentives'), load('switch')
    fig, axs = plt.subplots(1, 2, figsize=(W, 72 / 25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.06, h_pad=.04, wspace=.06)
    ax = axs[0]; panel(ax, 'a')
    for v, c, mk, ls, lab in ((0.0, MUTED, 'o', ':', 'equal quality'), (0.5, BLUE, 's', '-', r'$v \sim U[0.5, 1]$'), (0.9, RED, '^', '--', r'$v \sim U[0.1, 1]$')):
        r = [x for x in I if x['kw']['v_spread'] == v]; w0 = mean(r[0]['final'], 'welfare')
        ax.errorbar([x['kw']['rho'] for x in r], [100 * (mean(x['final'], 'welfare') / w0 - 1) for x in r],
                    yerr=[100 * ci(x['final'], 'welfare') / w0 for x in r], color=c, marker=mk, ls=ls, ms=4, elinewidth=.8, label=lab)
    ax.axvline(1, color=MUTED, lw=.7, ls=':'); ax.axhline(0, color=MUTED, lw=.6)
    ax.set(xlabel=r'popularity bias $\rho$', ylabel=r'long-run engagement relative to $\rho=0$ (%)', ylim=(-14, 6), yticks=[-10, -5, 0, 5], xticks=[0, .5, 1, 1.5]); ax.legend(loc='lower left')
    ax = axs[1]; panel(ax, 'b')
    ref = np.array(next(d for d in S if d['v_spread'] == .5 and d['rho_new'] == .8)['mean'])
    cut = np.unique(np.round(np.geomspace(1, 800, 26)).astype(int)); mid = np.sqrt(np.maximum(cut[:-1], 1) * cut[1:])
    binned = lambda y: np.array([y[a - 1:b].mean() for a, b in zip(cut[:-1], cut[1:])])
    for r1, c, ls, mk in ((1.0, MUTED, '-', 'o'), (1.2, GREEN, '-.', '^'), (1.4, BLUE, '-', 's'), (1.8, RED, '--', 'D')):
        y = np.array(next(d for d in S if d['v_spread'] == .5 and d['rho_new'] == r1)['mean'])
        ax.plot(mid, 100 * (binned(y) / binned(ref) - 1), color=c, ls=ls, marker=mk, ms=3.4, label=r'$\rho=%.1f$' % r1)
    ax.axhline(0, color=MUTED, lw=.6); ax.set_xscale('log'); ax.set_xticks([1, 10, 100, 800], ['1', '10', '100', '800']); ax.minorticks_off()
    ax.set(xlabel='periods since the change', ylabel=r'engagement relative to keeping $\rho=0.8$ (%)', ylim=(-14, 6), yticks=[-10, -5, 0, 5]); ax.legend(loc='lower left')
    save(fig, 8)


if __name__ == '__main__':
    for n in ''.join(sys.argv[1:]) or '12345678':
        globals()['fig' + n]()
