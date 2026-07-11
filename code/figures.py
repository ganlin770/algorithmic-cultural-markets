"""Publication figures for the manuscript. Reads ../results/, writes ../figures/."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from model import audience_density, DEFAULT_MODES

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, '..', 'results'), os.path.join(HERE, '..', 'figures')
os.makedirs(FIG, exist_ok=True)

# Paul Tol colorblind-safe palette
C = dict(blue='#4477AA', cyan='#66CCEE', green='#228833', yellow='#CCBB44',
         red='#EE6677', purple='#AA3377', grey='#BBBBBB')
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'legend.fontsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'figure.dpi': 300, 'savefig.dpi': 300, 'axes.spines.top': False,
                     'axes.spines.right': False})

def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG}/{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('saved', name)

# ---------------------------------------------------------------- Fig 1: schematic
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis('off')

    # audience density (right)
    g = np.linspace(0, 1, 300)
    f = audience_density(g, DEFAULT_MODES); f = f / f.max() * 1.3
    ax.fill_betweenx(g * 4 + .5, 8.6, 8.6 + f, color=C['blue'], alpha=.35, lw=0)
    ax.plot(8.6 + f, g * 4 + .5, color=C['blue'], lw=1.2)
    ax.text(9.35, 4.78, 'audience taste\ndensity $f(y)$', ha='center', fontsize=8, color=C['blue'])
    for w, mu, s in DEFAULT_MODES:
        ax.annotate('', xy=(8.55, mu * 4 + .5), xytext=(8.2, mu * 4 + .5),
                    arrowprops=dict(arrowstyle='-', color=C['grey'], lw=.8))

    # creators (left)
    rng = np.random.default_rng(3)
    ys = np.sort(rng.uniform(.05, .95, 22))
    ax.scatter(np.full(22, 1.0), ys * 4 + .5, s=14, color=C['red'], zorder=3, marker='s')
    ax.text(0.9, 4.78, 'creators $x_i$', ha='center', fontsize=8, color=C['red'])
    ax.annotate('style adaptation:\nimitation + innovation + churn', xy=(1.0, 0.18),
                ha='center', fontsize=7, color=C['red'])

    # platform box (center)
    ax.add_patch(plt.Rectangle((3.6, 1.1), 2.8, 2.8, fc='none', ec='k', lw=1.2))
    ax.text(5.0, 3.35, 'platform allocation', ha='center', fontsize=8.5, weight='bold')
    ax.text(5.0, 2.42, r'$P(i\,|\,y)\ \propto\ q(x_i,y)^{\beta}\, s_i^{\rho}$',
            ha='center', fontsize=9)
    ax.text(5.0, 1.80, r'$+\ \varepsilon$ exploration', ha='center', fontsize=8)
    ax.text(5.0, 1.38, r'popularity $s_i$: engagement EMA', ha='center', fontsize=7, color='.35')

    # arrows
    ax.annotate('', xy=(3.55, 2.5), xytext=(1.45, 2.5),
                arrowprops=dict(arrowstyle='->', lw=1.1))
    ax.text(2.5, 2.68, 'content', ha='center', fontsize=7.5)
    ax.annotate('', xy=(8.35, 2.5), xytext=(6.45, 2.5),
                arrowprops=dict(arrowstyle='->', lw=1.1))
    ax.text(7.4, 2.68, 'exposure', ha='center', fontsize=7.5)
    ax.annotate('', xy=(1.45, 0.72), xytext=(8.35, 0.72),
                arrowprops=dict(arrowstyle='->', lw=1.1, color=C['green'],
                                connectionstyle='arc3,rad=0.06'))
    ax.text(5.0, 0.30, 'engagement payoffs $\\pi_i$', ha='center', fontsize=7.5, color=C['green'])
    save(fig, 'fig1_schematic')

# ------------------------------------------------------- Fig 2: three regimes (E1)
def fig2():
    E = json.load(open(f'{RES}/E1_regimes.json'))
    names = [('none', r'$\rho=0$ (personalization)'),
             ('moderate', r'$\rho=1.0$ (moderate bias)'),
             ('heavy', r'$\rho=1.8$ (heavy bias)')]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True, sharey=True)
    for c, (key, title) in enumerate(names):
        ex = E[key]['example']
        for r, fk in enumerate(('frames', 'cframes')):
            A = np.array(ex[fk]).T   # (bins, time)
            ax = axes[r, c]
            im = ax.imshow(A, aspect='auto', origin='lower', cmap='magma',
                           extent=[0, ex['t'][-1], 0, 1], vmin=0, vmax=0.25)
            for w, mu, s in DEFAULT_MODES:
                ax.axhline(mu, color='w', ls=':', lw=.7, alpha=.8)
            if r == 0:
                ax.set_title(title, fontsize=8.2)
        axes[1, c].set_xlabel('period $t$')
    axes[0, 0].set_ylabel('style $x$\n(supply)')
    axes[1, 0].set_ylabel('style $x$\n(consumption)')
    cb = fig.colorbar(im, ax=axes, fraction=.02, pad=.01)
    cb.set_label('share', fontsize=7.5)
    save(fig, 'fig2_regimes')

# --------------------------------------------- Fig 3: phase diagram + transition (E2, E6)
def fig3():
    Z = np.load(f'{RES}/E2_phase.npz')
    E6 = json.load(open(f'{RES}/E6_transition.json'))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))

    for ax, key, title, cmap in ((axes[0], 'cdiversity', 'consumption diversity $H_c$', 'viridis'),
                                 (axes[1], 'welfare', 'audience welfare $W$', 'cividis')):
        im = ax.pcolormesh(Z['rhos'], Z['betas'], Z[key], cmap=cmap, shading='auto')
        ax.set_xlabel(r'popularity bias $\rho$'); ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=.045)
    axes[0].set_ylabel(r'personalization $\beta$')

    ax = axes[2]
    for bkey, col in (('beta2.5', C['red']), ('beta3.0', C['purple']), ('beta4.0', C['blue'])):
        rows = E6[bkey]
        r = [x['rho'] for x in rows]; m = np.array([x['mean'] for x in rows])
        sd = np.array([x['sd'] for x in rows]) / np.sqrt(20) * 1.96
        ax.plot(r, m, color=col, lw=1.4, label=r'$\beta=%s$' % bkey[4:])
        ax.fill_between(r, m - sd, m + sd, color=col, alpha=.2, lw=0)
    ax.set_xlabel(r'popularity bias $\rho$'); ax.set_ylabel('consumption diversity $H_c$')
    ax.set_title('transition (mean ± 95% CI)')
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, 'fig3_phase')

# ------------------------------------- Fig 4: bifurcation + hysteresis/extinction (E3, E7)
def fig4():
    B = json.load(open(f'{RES}/E3a_bifurcation.json'))
    A = json.load(open(f'{RES}/E7_analytics.json'))
    R = json.load(open(f'{RES}/E3b_ramps.json'))
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.15))

    # (a) bifurcation k=4 + closed form k=1
    ax = axes[0]
    pts = np.array([(r, p, s) for r, p, s in B['k4']])
    st, un = pts[pts[:, 2] == 1], pts[pts[:, 2] == 0]
    ax.scatter(st[:, 0], st[:, 1], s=1.2, color=C['blue'], label='stable ($k=4$)')
    ax.scatter(un[:, 0], un[:, 1], s=1.2, color=C['red'], label='unstable ($k=4$)')
    k1 = np.array(A['pstar_k1'])
    ax.plot(k1[:, 0], k1[:, 1], color=C['green'], lw=1.3, label='$p^*$ ($k=1$)')
    ax.axhline(0.6, color='.6', ls=':', lw=.8)
    ax.text(.42, .555, '$a_M$', fontsize=7, color='.4')
    ax.set_xlabel(r'$\rho$'); ax.set_ylabel('mainstream supply share $p^*$')
    ax.legend(frameon=False, fontsize=6.2, loc='lower left')
    ax.set_title('(a) reduced model')

    # (b) bistable region
    ax = axes[1]
    rc = [(k, v) for k, v in A['rho_c'] if v]
    ks = [k for k, v in rc]; vs = [v for k, v in rc]
    ax.plot(ks, vs, 'o-', color=C['purple'], ms=3, lw=1.2)
    ax.fill_between(ks, vs, 1, color=C['purple'], alpha=.15)
    ax.text(6, .8, 'bistable\n(path-dependent)', fontsize=7, ha='center')
    ax.text(6, .18, 'unique equilibrium', fontsize=7, ha='center')
    ax.set_xlabel('ranking sharpness $k$'); ax.set_ylabel(r'$\rho_c$')
    ax.set_ylim(0, 1); ax.set_title('(b) onset of bistability')

    # (c) ABM ramps: consumption diversity
    ax = axes[2]
    for name, col in (('innovation_on', C['green']), ('innovation_off', C['red'])):
        for leg, ls in (('up', '-'), ('dn', '--')):
            rows = [x for x in R[name] if x['leg'] == leg]
            rows = sorted(rows, key=lambda x: x['rho'])
            ax.plot([x['rho'] for x in rows], [x['cdiversity'] for x in rows],
                    ls, color=col, lw=1.2)
    ax.set_xlabel(r'$\rho$ (ramp up $\rightarrow$ / down $\leftarrow$)')
    ax.set_ylabel('$H_c$'); ax.set_title('(c) ABM ramp')
    ax.legend(handles=[Line2D([], [], color=C['green'], label='innovation on'),
                       Line2D([], [], color=C['red'], label='innovation off'),
                       Line2D([], [], color='k', ls='-', label='ramp up'),
                       Line2D([], [], color='k', ls='--', label='ramp down')],
              frameon=False, fontsize=6.2)

    # (d) niche coverage — extinction
    ax = axes[3]
    for name, col in (('innovation_on', C['green']), ('innovation_off', C['red'])):
        for leg, ls in (('up', '-'), ('dn', '--')):
            rows = sorted([x for x in R[name] if x['leg'] == leg], key=lambda x: x['rho'])
            ax.plot([x['rho'] for x in rows], [x['cov_niche'] for x in rows],
                    ls, color=col, lw=1.2)
    ax.set_xlabel(r'$\rho$'); ax.set_ylabel('niche creator share')
    ax.set_title('(d) niche extinction')
    fig.tight_layout()
    save(fig, 'fig4_lockin')

# --------------------------------------------------------- Fig 5: policy levers (E4)
def fig5():
    P = json.load(open(f'{RES}/E4b_intervention.json'))
    P['derank'] = list(reversed(P['derank']))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    fam_style = {'exploration': (C['blue'], 'o', r'exploration $\varepsilon$'),
                 'divreg': (C['green'], 's', r'diversity reg. $\gamma$'),
                 'derank': (C['red'], '^', r'de-bias $\rho\downarrow$')}
    ax = axes[0]
    for fam, rows in P.items():
        col, mk, lab = fam_style[fam]
        ax.plot([r['cdiversity'] for r in rows], [r['welfare'] for r in rows],
                mk + '-', color=col, ms=3.5, lw=1.1, label=lab)
        ax.annotate('', xy=(rows[-1]['cdiversity'], rows[-1]['welfare']),
                    xytext=(rows[-2]['cdiversity'], rows[-2]['welfare']),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.2))
    ax.plot(P['exploration'][0]['cdiversity'], P['exploration'][0]['welfare'],
            '*', color='k', ms=11, zorder=5, label='status quo')
    ax.set_xlabel('consumption diversity $H_c$'); ax.set_ylabel('audience welfare $W$')
    ax.set_title('(a) diversity–welfare plane'); ax.legend(frameon=False, fontsize=6.5)

    ax = axes[1]
    for fam, rows in P.items():
        col, mk, lab = fam_style[fam]
        lever = [list(r['kw'].values())[-1] if fam != 'derank' else r['kw']['rho'] for r in rows]
        lever = np.linspace(0, 1, len(rows))  # normalized lever strength
        ax.plot(lever, [r['viable'] for r in rows], mk + '-', color=col, ms=3.5, lw=1.1, label=lab)
    ax.set_xlabel('lever strength (normalized)'); ax.set_ylabel('viable creator share')
    ax.set_title('(b) creator viability'); ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, 'fig5_policy')

if __name__ == '__main__':
    import sys
    which = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5']
    for w in which:
        globals()[w]()
