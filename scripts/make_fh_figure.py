"""Fermi-Hubbard capability figure and table, styled after the paper's quops_comparison figure and tab:quops-results.

    .venv/bin/python scripts/make_fh_figure.py [--in results/fh_curves_worst.json] [--out figures/fh_comparison]

The figure has two panels, 2D grid and all-to-all, with one shared legend on top listing the five approaches under
the paper's names and colours (capability_plateau@b556dfd). Line weight encodes the algorithm: thick for Trotter,
thin for qubitization. Direct execution is always listed in the legend. It is drawn only where an instance passes.
For FH none does: the smallest lattice already exceeds the direct lower bound. The legend entry then says so.

Writes <out>.pdf/.png and <out>_table.tex. The table has one row per hardware class and algorithm, with the
columns of tab:quops-results: direct plateau (an upper bound, from the direct lower bound), STAR crossover / plateau / N at plateau, FT crossover / m at 1e6.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

N_MAX = 1e6

plt.rcParams.update({'pdf.fonttype': 42, 'axes.linewidth': 0.7, 'xtick.major.width': 0.7,
                     'ytick.major.width': 0.7, 'grid.linewidth': 0.7, 'grid.alpha': 0.18})

# Names, colours and line styles of the paper's quops_comparison figure.
DIRECT, SURFACE, STAR, PINNACLE = '#2878b5', '#c95424', '#8143a1', '#087858'
SERIES = {'direct': ('Direct', DIRECT, '-'), 'surface': ('Surface-code FT', SURFACE, '-'),
          'star_surface': ('STAR-surface', STAR, '--'), 'star_pinnacle': ('STAR-Pinnacle', STAR, ':'),
          'pinnacle': ('Pinnacle FT', PINNACLE, '-.')}
ALGS = {'trotter': ('Trotter (Strang)', 1.9, 1.0), 'qubitization': ('Qubitization', 0.9, 0.85)}
# (title, fault-tolerant model, STAR model); direct is in every panel.
PANELS = (('2D grid', 'surface', 'star_surface'), ('All-to-all', 'pinnacle', 'star_pinnacle'))


def step(rows):
    """Capability staircase vertices, ending at N_MAX (as in make_quops_comparison.step)."""
    best_at = {}
    for r in rows:
        if r['qubits'] <= N_MAX:
            best_at[r['qubits']] = max(best_at.get(r['qubits'], 0), r['m'])
    xs, ys, best = [], [], 0
    for q in sorted(best_at):
        if best_at[q] > best:
            if best:
                xs.append(q); ys.append(best)
            xs.append(q); ys.append(best_at[q]); best = best_at[q]
    if best:
        xs.append(N_MAX); ys.append(best)
    return np.array(xs, float), np.array(ys, float)


def capability(rows, N):
    return max([r['m'] for r in rows if r['qubits'] <= N], default=0)


def rows_of(data, model, alg):
    return data['curves'].get(model, {}).get(alg, {}).get('rows', [])


def direct_label(data):
    lattices = sorted({tuple(l) for v in data.get('direct', {}).values() for l in v.get('not_excluded', [])})
    if not lattices:
        return 'Direct (none)'
    return 'Direct (' + ', '.join(f'{a}×{b}' for a, b in lattices) + ' not excluded)'


def plot(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.15), sharex=True, sharey=True)
    for ax, (title, ft, star) in zip(axes, PANELS):
        for model in (ft, star):
            _, color, style = SERIES[model]
            for alg, (_, lw, alpha) in ALGS.items():
                x, y = step(rows_of(data, model, alg))
                if len(x):
                    ax.plot(x, y, color=color, ls=style, lw=lw, alpha=alpha)
        ax.set(xscale='log', yscale='log', xlim=(1, 10**6.0172), ylim=(8, 1.2e3))
        ax.set_title(title, loc='left', fontsize=10, pad=4)
        ax.set_xticks([1, 1e2, 1e4, 1e6])
        ax.grid(True, which='major')
        ax.minorticks_off()
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.supxlabel('Physical qubits $N$', fontsize=10, y=0.02)
    fig.supylabel('FH capability $m=L_1L_2$', fontsize=10, x=0.025)
    approach = [Line2D([], [], color=c, ls=s, lw=1.9) for _, c, s in SERIES.values()]
    solved = lambda k: any(rows_of(data, k, alg) for alg in ALGS)
    labels = [direct_label(data) if k == 'direct' else v[0] + ('' if solved(k) else ' (none)')
              for k, v in SERIES.items()]
    fig.legend(approach, labels, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=len(SERIES),
               frameon=False, fontsize=8.5, handlelength=1.8, columnspacing=1.2)
    algs = [Line2D([], [], color='0.25', lw=lw, alpha=a) for _, lw, a in ALGS.values()]
    axes[0].legend(algs, [v[0] for v in ALGS.values()], loc='lower left', frameon=False, fontsize=8,
                   handlelength=1.8)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.84, bottom=0.15, wspace=0.10)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200)
    plt.close(fig)


def crossover(curves, me, grid):
    """Smallest N in the grid at which `me` strictly outperforms every other curve (as in tab:quops-results)."""
    for N in grid:
        if all(capability(curves[me], N) > capability(curves[o], N) for o in curves if o != me):
            return int(N)
    return None


def table(data, out):
    grid = sorted({r['qubits'] for m in data['curves'].values() for a in m.values() for r in a['rows']
                   if r['qubits'] <= N_MAX})
    fmt = lambda v: '--' if not v else f'{int(v):,}'.replace(',', '{,}')
    lines = [r'\begin{tabular}{@{}llrrrrrr@{}}', r'\toprule',
             r' & & \multicolumn{1}{c}{Direct} & \multicolumn{3}{c}{STAR} & \multicolumn{2}{c}{Full fault tolerance} \\',
             r'\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(l){7-8}',
             r'Hardware & Algorithm & Plateau $m$ & Crossover $N$ & Plateau $m$ & $N$ at plateau & Crossover $N$ & '
             r'$m$ at $N=10^6$ \\', r'\midrule']
    for title, ft, star in PANELS:
        for alg, (alabel, _, _) in ALGS.items():
            c = {'direct': [], ft: rows_of(data, ft, alg), star: rows_of(data, star, alg)}
            plateau = capability(c[star], N_MAX)
            at_plateau = min((r['qubits'] for r in c[star] if r['m'] == plateau), default=None) if plateau else None
            direct_m = data.get('direct', {}).get(alg, {}).get('max_m_not_excluded', 0)   # lower bound only
            direct = rf'$\leq {direct_m}$' if direct_m else 'none'
            lines.append(f"{title} & {alabel} & {direct} & {fmt(crossover(c, star, grid))} & "
                         f"{fmt(plateau)} & {fmt(at_plateau)} & {fmt(crossover(c, ft, grid))} & "
                         f"{fmt(capability(c[ft], N_MAX))} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    Path(f'{out}_table.tex').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', default=str(ROOT/'results/fh_curves_worst.json'))
    ap.add_argument('--out', default=str(ROOT/'figures/fh_comparison'))
    a = ap.parse_args()
    data = json.loads(Path(a.inp).read_text())
    Path(a.out).parent.mkdir(exist_ok=True)
    plot(data, a.out)
    table(data, a.out)


if __name__ == '__main__':
    main()
