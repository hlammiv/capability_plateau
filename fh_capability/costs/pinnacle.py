"""Pinnacle fault tolerance for an arbitrary Workload (paper Sec. 3, Pinnacle; repo pinnacle.py).

Reused from the repo: GB block table (pinnacle.CODES), block failure fit (pinnacle.p_block), supply menu with
adapters (pinnacle.supply_arrays / supply_periods, BASELINE winners filter), synthesis menu. Per circuit:
  T_run = max[N_T D, ceil(N_T / F) t_supply] + (N_M + 1) D       (code cycles; D = max(d_t, reaction, slot))
  loss  = eta beta (T_run / d_t) Lambda(P_PB) + N_T [Lambda(P_supply) + Lambda(P_port)]
exactly as pinnacle.min_qubits, with N_M = workload.n_measure. Physical qubits per copy:
  beta n_pb + F N_supply + N_port.
Cycle time: config.GB_CYCLE_SECONDS (1.2 us), as in scripts/make_pinnacle_curves.py.
"""
from dataclasses import replace
from math import ceil, log1p

import numpy as np

from capability import pinnacle as P
from capability.config import BASELINE, GB_CYCLE_SECONDS
from capability.surface import EPS, NT

from .. import accuracy
from ..workload import Workload
from .common import nonclifford_states, select, summary

PINNACLE_CH = replace(BASELINE, cycle_seconds=GB_CYCLE_SECONDS)


def min_qubits(wl: Workload, hw, ch=PINNACLE_CH, pc=P.BASELINE, criterion='fh', budget=accuracy.Budget(),
               max_factories=256):
    if P.support_reason(hw):
        return None
    sa = P.supply_arrays(pc)
    supply_cycles = P.supply_periods(sa, pc, ch)[:, None, None]          # (S, 1, 1)
    has_rot = any(c.rotations for c in wl.circuits)
    nts = NT[None, :, None] if has_rot else NT[None, :1, None]          # (1, T, 1)
    eps = EPS[None, :nts.shape[1], None] if has_rot else np.zeros((1, 1, 1))
    best = None
    for code in P.CODES:
        if code.d not in pc.codes:
            continue
        beta = ceil(wl.n_logical/code.k)
        per_cycle = pc.eta*beta*(-log1p(-P.p_block(code, hw)))/code.dt
        D = np.maximum(max(code.dt, pc.reaction), sa['slot'])[:, None, None]
        F_sat = int(min(max_factories, np.max(np.ceil(supply_cycles/D))))
        F = np.arange(1, F_sat + 1)[None, None, :]                       # (1, 1, F)
        tail = (wl.n_measure + 1)*D
        per = []
        for c in wl.circuits:
            n_t = nonclifford_states(c, nts).astype(float)
            cycles = np.maximum(n_t*D, np.ceil(n_t/F)*supply_cycles) + tail
            per.append(dict(cycles=cycles, loss=per_cycle*cycles + n_t*sa['loss'][:, None, None],
                            i_syn=ch.synthesis_scale*c.rotations*eps**2))
        per_copy = beta*code.qubits + F*sa['qubits'][:, None, None] + sa['port'][:, None, None]
        pick = select(wl, per, per_copy, ch.cycle_seconds, budget, criterion, ch.threshold)
        if pick is None:
            continue
        (i, j, k), copies, circuits = pick
        row = summary(copies, float(np.broadcast_to(per_copy, (len(sa['S']), nts.shape[1], F_sat))[i, j, k]),
                      circuits)
        if best is None or row['qubits'] < best['qubits']:
            s = sa['S'][i]
            best = dict(row, approach='pinnacle', workload=wl.name, distance=code.d, code_n=code.n, code_k=code.k,
                        blocks=beta, factory=s.name, family=s.family, factories=int(F[0, 0, k]),
                        T_per_rotation=int(nts[0, j, 0]), eps_syn=float(eps[0, j, 0]), slot=float(D[i, 0, 0]))
    return best
