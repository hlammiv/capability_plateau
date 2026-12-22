"""Where do direct execution and STAR start solving Fermi-Hubbard instances? Scan the problem parameters.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/fh_scan_parameters.py --workers 12 [--L 4 4]

For each (t_max factor, eps, fault model) and algorithm, report the fewest physical qubits for the smallest lattice
under every approach (None: no design; direct is a lower-bound check, so 'not excluded' is not 'solved').
Writes results/fh_scan.json.
"""
import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capability.config import HARDWARE

from fh_capability.capability import TrotterParams
from fh_capability.costs import direct, pinnacle, star_pinnacle, star_surface, surface
from fh_capability.qubitization import qubitization_workload
from fh_capability.workload import trotter_workload

MODELS = {'surface': ('H1', surface.min_qubits), 'star_surface': ('H1', star_surface.min_qubits),
          'pinnacle': ('H2', pinnacle.min_qubits), 'star_pinnacle': ('H2', star_pinnacle.min_qubits)}


def run(args):
    p, alg, model, L, eps_poly = args
    inst = p.instance(*L)
    wl = trotter_workload(inst, p.tau_J/p.J, p.eps_trotter) if alg == 'trotter' else qubitization_workload(inst, eps_poly)
    if model == 'direct':
        r = direct.evaluate(wl, HARDWARE['H2'], p.budget())
        return args, dict(not_excluded=r['passes'], worst_bias_fraction_lb=r['worst']['bias_fraction_lb'],
                          wall_weeks_lb=r['wall_seconds_lb']/604800)
    hw, fn = MODELS[model]
    r = fn(wl, HARDWARE[hw], budget=p.budget())
    return args, (None if r is None else dict(qubits=r['qubits'], copies=r['copies'],
                                              worst_p_fail=r['worst_p_fail'], total_shots=r['total_shots']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--L', type=int, nargs=2, default=(4, 4))
    ap.add_argument('--t-max-factors', type=float, nargs='*', default=(1.0, 0.5, 0.25, 0.1))
    ap.add_argument('--eps', type=float, nargs='*', default=(0.1, 0.2))
    ap.add_argument('--fault-models', nargs='*', default=('quops', 'worst', 'depolarizing', 'rescaled'))
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--eps-trotter', type=float, default=0.02)
    ap.add_argument('--eps-poly', type=float, default=1e-3)
    ap.add_argument('--out', default=str(ROOT/'results/fh_scan.json'))
    a = ap.parse_args()
    jobs = []
    for f, e, fm in itertools.product(a.t_max_factors, a.eps, a.fault_models):
        p = TrotterParams(a.tau, a.eps_trotter, t_max_factor=f, eps=e, fault_model=fm)
        for alg in ('trotter', 'qubitization'):
            for model in ['direct'] + list(MODELS):
                jobs.append((p, alg, model, tuple(a.L), a.eps_poly))
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for (p, alg, model, L, _), r in ex.map(run, jobs):
            out.append(dict(params=asdict(p), algorithm=alg, approach=model, L=L, result=r))
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    # compact printout: one line per (params, algorithm)
    key = lambda o: (o['params']['t_max_factor'], o['params']['eps'], o['params']['fault_model'], o['algorithm'])
    rows = {}
    for o in out:
        rows.setdefault(key(o), {})[o['approach']] = o['result']
    print(f"{'t_max':>5} {'eps':>4} {'fault':>12} {'alg':>12} | direct(LB) | " +
          ' | '.join(f'{m:>13}' for m in MODELS))
    for k in sorted(rows, key=lambda k: (-k[0], k[1], k[2], k[3])):
        d = rows[k]['direct']
        cells = [f"{'open' if d['not_excluded'] else 'excluded':>10}"]
        cells += [f"{(int(rows[k][m]['qubits']) if rows[k][m] else '--'):>13}" for m in MODELS]
        print(f"{k[0]:>5} {k[1]:>4} {k[2]:>12} {k[3]:>12} | " + ' | '.join(cells))


if __name__ == '__main__':
    main()
