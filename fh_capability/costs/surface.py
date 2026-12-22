"""Surface-code sequential PBC for an arbitrary Workload (paper Sec. 3, surface code; repo surface_pbc.py).

Everything physical is the repo's: p_SC law (surface.p_sc), counted fast layout (layouts.fast_layout),
finite-buffer cold-start factory schedule (surface_pbc.batch_schedule, measurement_times, patch_resources),
factory menu (factories.menu), and gridsynth T-count menu (surface.NT, surface.EPS). Only the loop over
circuits, the accuracy criterion, and the copy sizing are ours (costs/common.py).

Criteria: 'fh' (accuracy.py budget, shots, copies) or 'quops' (repo QUOPS rule; regression only).
"""
from math import ceil

import numpy as np

from capability import surface
from capability.config import BASELINE, PBC
from capability.factories import menu
from capability.layouts import fast_layout
from capability.surface_pbc import batch_schedule, measurement_times, patch_resources

from .. import accuracy
from ..workload import Workload
from .common import nonclifford_states, select, summary


def data_tiles(n_logical):
    return fast_layout(n_logical + n_logical % 2).area


def min_qubits(wl: Workload, hw, ch=BASELINE, criterion='fh', budget=accuracy.Budget(), architecture=PBC,
               distances=range(3, 101, 2), factories=None):
    """Fewest physical qubits (all copies) over distance, factory type and count, and synthesis tolerance."""
    area = data_tiles(wl.n_logical)
    has_rot = any(c.rotations for c in wl.circuits)
    nts = surface.NT[:, None] if has_rot else surface.NT[:1, None]
    eps = surface.EPS[:len(nts), None] if has_rot else np.zeros((1, 1))
    best = None
    for f in (factories or menu(ch.factories)):
        for d in distances:
            if best is not None and area*2*d*d >= best['qubits']:
                break
            service, _ = measurement_times(wl.n_logical, d, ch, architecture)
            F = np.arange(1, max(1, ceil(f.cycles_per_output/service)) + 1)[None, :]
            tiles = area + F*f.states_per_batch
            per = []
            for c in wl.circuits:
                states = nonclifford_states(c, nts)
                cycles = batch_schedule(states, F, f.states_per_batch, f.batch_cycles, service, wl.n_measure*d)
                per_copy, patches = patch_resources(tiles, cycles, d, hw, ch, F*f.qubits)
                per.append(dict(cycles=cycles, loss=patches + states*(-np.log1p(-f.error)),
                                i_syn=ch.synthesis_scale*c.rotations*eps**2))
            pick = select(wl, per, per_copy, ch.cycle_seconds, budget, criterion, ch.threshold)
            if pick is None:
                continue
            (i, j), copies, circuits = pick
            row = summary(copies, float(np.broadcast_to(per_copy, (len(nts), F.shape[1]))[i, j]), circuits)
            if best is None or row['qubits'] < best['qubits']:
                best = dict(row, approach='surface', workload=wl.name, distance=d, factory=f.name,
                            factories=int(F[0, j]), T_per_rotation=int(nts[i, 0]), eps_syn=float(eps[i, 0]))
    return best
