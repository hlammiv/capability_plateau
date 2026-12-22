"""Design selection shared by every encoded cost model.

A cost model evaluates a grid of designs (any array shape) and hands over, per circuit, broadcastable arrays of
cycles, stochastic log-loss and synthesis infidelity, plus the per-copy footprint. `select` applies the accuracy
criterion, sizes the copies, and returns the cheapest design with its per-circuit breakdown.
"""
from math import log

import numpy as np

from capability.config import WEEK_SECONDS

from .. import accuracy
from ..runtime import min_copies


def _shots_array(p_fail, i_syn, eps_alg, budget):
    return accuracy.shots_array(p_fail, i_syn, eps_alg, budget)


def select(wl, per, per_copy, cycle_seconds, budget=accuracy.Budget(), criterion='fh', threshold=0.5,
           candidates=64):
    """per: list over circuits of dict(cycles, loss, i_syn) arrays broadcastable to per_copy's shape.

    Returns (index, copies, circuits) of the cheapest passing design, or None.
    """
    shape = np.shape(per_copy)
    for x in per:
        shape = np.broadcast_shapes(shape, *(np.shape(x[k]) for k in ('cycles', 'loss', 'i_syn')))
    per_copy = np.broadcast_to(per_copy, shape)
    if criterion == 'quops':
        x = per[0]
        ok = (x['loss'] + x['i_syn'] <= threshold) & (x['cycles']*cycle_seconds <= WEEK_SECONDS)
        q = np.where(np.broadcast_to(ok, shape), per_copy, np.inf)
    else:
        work = np.zeros(shape)
        ok = np.ones(shape, bool)
        for x in per:
            seconds = x['cycles']*cycle_seconds
            shots = _shots_array(-np.expm1(-x['loss']), x['i_syn'], wl.algorithm_error, budget)
            ok &= np.isfinite(shots) & (seconds <= WEEK_SECONDS)
            work = work + np.where(np.isfinite(shots), shots, 0)*seconds
        q = np.where(ok, np.maximum(1, np.ceil(work/WEEK_SECONDS))*per_copy, np.inf)
    order = np.argsort(q, axis=None, kind='stable')
    best = None
    for flat in order[:candidates]:
        idx = np.unravel_index(flat, shape)
        if not np.isfinite(q[idx]) or (best is not None and q[idx] >= best[0]):
            break
        circuits = []
        for c, x in zip(wl.circuits, per):
            g = lambda k: float(np.broadcast_to(x[k], shape)[idx])
            loss, i_syn = g('loss'), g('i_syn')
            p_fail = -np.expm1(-loss)
            shots = 1 if criterion == 'quops' else accuracy.shots_required(p_fail, i_syn, wl.algorithm_error, budget)
            circuits.append(dict(label=c.label, seconds=g('cycles')*cycle_seconds, loss=loss, p_fail=p_fail,
                                 i_syn=i_syn, shots=shots))
        copies = 1 if criterion == 'quops' else min_copies([c['seconds'] for c in circuits],
                                                           [c['shots'] for c in circuits])
        if copies is None:
            continue
        total = copies*float(per_copy[idx])
        if best is None or total < best[0]:
            best = (total, idx, copies, circuits)
    if best is None:
        return None
    total, idx, copies, circuits = best
    return idx, copies, circuits


def summary(copies, per_copy, circuits):
    return dict(qubits=copies*per_copy, qubits_per_copy=per_copy, copies=copies,
                total_shots=sum(c['shots'] for c in circuits), worst_p_fail=max(c['p_fail'] for c in circuits),
                max_circuit_seconds=max(c['seconds'] for c in circuits), circuits=circuits)


def nonclifford_states(c, nt, t_per_toffoli=4):
    """T states consumed by one circuit at nt T gates per synthesized rotation."""
    return c.rotations*nt + c.t_gates + t_per_toffoli*c.toffolis
