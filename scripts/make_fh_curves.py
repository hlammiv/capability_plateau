"""Fermi-Hubbard capability sweeps for every approach and algorithm; writes results/fh_curves_<fault model>.json.

    OMP_NUM_THREADS=1 .venv/bin/python scripts/make_fh_curves.py --workers 8 [--tau 0.1 --eps-trotter 0.02 ...]

Free parameters (recorded in the output): Trotter step tau (units of 1/J), assumed Trotter error eps_trotter,
GQSP truncation error eps_poly, couplings J and U. Run single-threaded per process; parallelism is across jobs.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from capability.config import HARDWARE, N_MAX

from fh_capability.capability import TrotterParams, sweep
from fh_capability.costs import direct, pinnacle, star_pinnacle, star_surface, surface
from fh_capability.qubitization import qubitization_workload
from fh_capability.workload import trotter_workload

MODELS = {'surface': ('H1', surface.min_qubits), 'star_surface': ('H1', star_surface.min_qubits),
          'pinnacle': ('H2', pinnacle.min_qubits), 'star_pinnacle': ('H2', star_pinnacle.min_qubits)}
KEEP = ('qubits', 'qubits_per_copy', 'copies', 'distance', 'factory', 'factories', 'T_per_rotation', 'eps_syn',
        'groups', 'stations', 'surface_distance', 'code_n', 'blocks', 'total_shots', 'worst_p_fail',
        'max_circuit_seconds', 'L1', 'L2', 'm')


def workload_fn(algorithm, p, eps_poly):
    if algorithm == 'trotter':
        return lambda inst: trotter_workload(inst, p.tau_J/p.J, p.eps_trotter)
    return lambda inst: qubitization_workload(inst, eps_poly)


def job(model, algorithm, p, eps_poly):
    t = time.time()
    hw_key, fn = MODELS[model]
    hw = HARDWARE[hw_key]
    budget = p.budget()
    rows = sweep(lambda wl: fn(wl, hw, budget=budget), p, N_MAX, workload_fn(algorithm, p, eps_poly))
    return model, algorithm, hw_key, [{k: r[k] for k in KEEP if k in r} for r in rows], time.time() - t


DIRECT_LATTICES = ((4, 4), (4, 5), (5, 5), (5, 6), (6, 6))   # loss grows with m, so stop at the first failure


def direct_check(p, eps_poly):
    """Direct-execution lower bound (gate and depth bounds): the lattices it cannot rule out, smallest first."""
    out = {}
    for algorithm in ('trotter', 'qubitization'):
        open_ = []
        for L1, L2 in DIRECT_LATTICES:
            wl = workload_fn(algorithm, p, eps_poly)(p.instance(L1, L2))
            r = direct.evaluate(wl, HARDWARE['H1'], p.budget())
            if not r['passes']:
                break
            open_.append([L1, L2])
        out[algorithm] = dict(passes=bool(open_), not_excluded=open_,
                              max_m_not_excluded=max((a*b for a, b in open_), default=0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, default=0.1, help='Trotter step in units of 1/J')
    ap.add_argument('--eps-trotter', type=float, default=0.02)
    ap.add_argument('--eps-poly', type=float, default=1e-3)
    ap.add_argument('--J', type=float, default=1.0)
    ap.add_argument('--U', type=float, default=4.0)
    ap.add_argument('--t-max-factor', type=float, default=1.0)
    ap.add_argument('--eps', type=float, default=0.1)
    ap.add_argument('--fault-model', default='worst', choices=('quops', 'worst', 'depolarizing', 'rescaled'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--models', nargs='*', default=list(MODELS))
    ap.add_argument('--algorithms', nargs='*', default=['trotter', 'qubitization'])
    ap.add_argument('--out', help='default: results/fh_curves_<fault model>.json')
    a = ap.parse_args()
    p = TrotterParams(a.tau, a.eps_trotter, a.J, a.U, a.t_max_factor, a.eps, a.fault_model)
    result = dict(params=dict(asdict(p), eps_poly=a.eps_poly, N_MAX=N_MAX), direct=direct_check(p, a.eps_poly),
                  curves={})
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, m, alg, p, a.eps_poly) for m in a.models for alg in a.algorithms]
        for f in as_completed(futs):
            model, alg, hw, rows, secs = f.result()
            result['curves'].setdefault(model, {})[alg] = dict(hardware=hw, rows=rows, seconds=secs)
            print(f"{model:14s} {alg:13s} {len(rows):4d} lattices, max m {max([r['m'] for r in rows], default=0)}, "
                  f"{secs:.0f}s", flush=True)
    out = Path(a.out or ROOT/f'results/fh_curves_{a.fault_model}.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=float))
    print('wrote', out)


if __name__ == '__main__':
    main()
