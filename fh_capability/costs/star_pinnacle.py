"""STAR on Pinnacle GB blocks (all-to-all) for an arbitrary Workload (paper Sec. 3, STAR-Pinnacle; repo all_to_all.py).

Mirrors all_to_all.pinnacle_design line by line, with the uniform-angle means replaced by angle-chain expectations
(see star_surface.py): one serial in-place surface-code station, joint surgery max(d+2, d_s) GB cycles, consumption
max(joint + one surface cycle, reaction), GB measurement/memory fits with the two-sector factor, station exposure
at the surface-code fit, and the Eq.-(4) bridge footprint. Additions for FH: N_M final measurement slots.
"""
from dataclasses import replace
from functools import lru_cache
from math import ceil, log1p

import numpy as np

from capability.all_to_all import A2A_BASELINE, GB_CODES, gb_rates, support_reason
from capability.config import BASELINE, STAR_BASELINE
from capability.star_states import state_profile, transversal_correction_resources
from capability.surface import p_sc

from .. import accuracy
from ..workload import Workload
from .common import select, summary
from .star_surface import _block_theta, chain_for


@lru_cache(maxsize=65536)
def _round(angles, fit_distance, groups, hw, ch, sc, tmr_trial, original_trial):
    hw_grid = replace(hw, connectivity='grid')
    phi = np.asarray(angles)
    p = state_profile(phi, groups, fit_distance, hw_grid, ch, sc)
    aux_att, aux_states, _ = transversal_correction_resources(phi, groups, hw_grid, sc)
    c = p.correction_probability
    trial = np.where(p.fallback, original_trial, tmr_trial)
    return (float(np.mean(1 + c*aux_states)), float(np.mean(trial/p.acceptance + c*aux_att*tmr_trial)),
            float(np.mean(-np.log1p(-p.error))) + float(np.mean(1 + 2*c))*p.preparation_floor_loss,
            p.preparation_distance)


@lru_cache(maxsize=65536)
def per_rotation(theta, fit_distance, groups, hw, ch, sc, tmr_trial, original_trial):
    """Expected (states, prep surface cycles, injection+prep loss, prep distance) per completed rotation."""
    states = prep = loss = 0.
    for j, angles in enumerate(chain_for(theta).rounds):
        s, pr, l, dp = _round(angles, fit_distance, groups, hw, ch, sc, tmr_trial, original_trial)
        w = 2.**(-j)
        states, prep, loss = states + w*s, prep + w*pr, loss + w*l
    return states, prep, loss, dp


def min_qubits(wl: Workload, hw, ch=BASELINE, sc=STAR_BASELINE, ac=A2A_BASELINE, criterion='fh',
               budget=accuracy.Budget()):
    if support_reason(hw):
        return None
    if any(c.toffolis or c.t_gates for c in wl.circuits):
        from ..qubitization import as_rotations
        wl = as_rotations(wl)          # T and Toffoli-T as pi/4 angle-state rotations
    gb_in_sc = ac.surface_cycle_seconds/ac.gb_cycle_seconds
    best = None
    for groups in sc.groups:
        dp_nom = sc.rotation_weight*groups
        for dh in sorted(set(ac.surface_distances)):
            if not dp_nom <= dh <= sc.max_distance:
                continue
            fit_distance = dh if dh % 2 else dh - 1
            tmr_trial = sc.preparation_cycles + (sc.growth_steps*dh if dh > dp_nom else 0)
            original_trial = sc.preparation_cycles + sc.growth_steps*fit_distance
            lam_station = -log1p(-p_sc(fit_distance, hw, ch))
            # Injection loss alone is a lower bound on every circuit's loss: skip this station early.
            rot_loss = np.array([sum(b.count*b.multiplicity*per_rotation(_block_theta(b), fit_distance, groups, hw,
                                                                         ch, sc, tmr_trial, original_trial)[2]
                                     for b in c.blocks) for c in wl.circuits])
            if criterion == 'fh' and not np.all(np.isfinite(
                    accuracy.shots_array(-np.expm1(-rot_loss), 0., wl.algorithm_error, budget))):
                continue
            if criterion == 'quops' and rot_loss[0] > ch.threshold:
                continue
            for code in GB_CODES:
                n, k, d, ng, nb = code
                blocks = ceil(wl.n_logical/k)
                dt = d + 2
                slot = max(dt, ac.reaction_cycles)
                joint = max(dt, dh)
                consume = max(joint + gb_in_sc, ac.reaction_cycles)
                pm, pq = gb_rates(code, hw, ac)
                per = []
                for c in wl.circuits:
                    states = prep = rloss = 0.
                    for b in c.blocks:
                        s, pr, l, _ = per_rotation(_block_theta(b), fit_distance, groups, hw, ch, sc,
                                                   tmr_trial, original_trial)
                        r = b.count*b.multiplicity
                        states, prep, rloss = states + r*s, prep + r*pr, rloss + r*l
                    cycles = slot + prep*gb_in_sc + states*consume + wl.n_measure*slot
                    measured = dt + states*joint + wl.n_measure*slot
                    idle = max(0., cycles - measured)
                    loss = (states*(-log1p(-ac.interface_error))
                            + ac.pinnacle_basis_factor*blocks*(measured/dt)*(-log1p(-pq))
                            + ac.pinnacle_basis_factor*blocks*(idle/dt)*(-log1p(-pm))
                            + cycles/gb_in_sc*lam_station + rloss)
                    per.append(dict(cycles=np.array([cycles]), loss=np.array([loss]), i_syn=np.zeros(1)))
                area = blocks*(2*n + 4*ng) + (4*blocks - 1)*nb + (2*dh - 1) + (2*dh - 1)**2
                pick = select(wl, per, np.array([float(area)]), ac.gb_cycle_seconds, budget, criterion,
                              ch.threshold)
                if pick is None:
                    continue
                _, copies, circuits = pick
                row = summary(copies, float(area), circuits)
                if best is None or row['qubits'] < best['qubits']:
                    best = dict(row, approach='star_pinnacle', workload=wl.name, distance=d, code_n=n, code_k=k,
                                blocks=blocks, groups=groups, surface_distance=dh)
    return best
