"""STAR on surface-code data patches (2D grid) for an arbitrary Workload (paper Sec. 3, STAR; repo star.py).

Reused from the repo: the counted angle-state model (star_states.state_profile, transversal_correction_resources),
fold/convention helpers, PBC data block and readout times (surface_pbc), p_SC (surface.p_sc), and STAR_BASELINE.

What changes for fixed angles. The repo integrates over uniformly random angles and uses the invariance of that
distribution under the RUS doubling. A Trotter rotation of angle theta instead visits the deterministic chain
phi_j = fold(2^j phi_0), reached with probability 2^-j. Every per-rotation expectation is therefore
    E[f] = sum_j 2^-j f(phi_j)               (total weight 2 = mean main attempts),
and the batch preparation time uses the round-resolved acceptance a_j:
    rounds(b) = sum_j sum_g [1 - (1 - 2^-j (1 - a_j)^g)^b].
With uniform angles at every round this is exactly the repo's batch_preparation_rounds, which the regression test
checks. Within a layer every rotation has the same |theta| (one Trotter group), so a batch shares one chain.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import ceil

import numpy as np

from capability import surface
from capability.config import BASELINE, PBC, STAR_BASELINE
from capability.layouts import fast_layout
from capability.star_states import (fold_angle, repository_angle, state_profile, transversal_correction_resources,
                                    uniform_angles)
from capability.surface_pbc import measurement_times

from .. import accuracy
from ..workload import Workload
from .common import select, summary

ROUNDS = 40          # RUS rounds kept; the omitted weight is 2^(1-ROUNDS)


@dataclass(frozen=True)
class AngleChain:
    """Per RUS round j, an array of folded angles (one per lane draw) with round weight 2^-j."""
    rounds: tuple        # tuple of np.ndarray-convertible tuples


@lru_cache(maxsize=4096)
def chain_for(theta):
    """theta=None: uniform QUOPS angles at every round (the repo's model)."""
    if theta is None:
        u = tuple(uniform_angles(STAR_BASELINE.angle_points))
        return AngleChain((u,)*ROUNDS)
    phi = float(repository_angle(theta))
    out = []
    for _ in range(ROUNDS):
        out.append((phi,))
        phi = float(fold_angle(2*phi))
        if abs(phi) < 1e-14:        # exact Clifford: the chain ends without another resource state
            break
    return AngleChain(tuple(out))


@dataclass(frozen=True)
class RotationModel:
    """Expected per-rotation quantities for one angle chain at fixed (d, k)."""
    loss: float                # injection + preparation floor, per completed rotation
    lane_cycles: float         # one isolated lane (lower bound on per-rotation time)
    trial: float
    consume: float
    attempts: float            # expected main attempts (2 unless the chain hits a Clifford angle)
    corr: float                # expected correction runtime per completed rotation
    acc: tuple                 # per round acceptance arrays
    prep_distance: int


@lru_cache(maxsize=65536)
def round_terms(angles, d, k, hw, ch, sc, consume):
    """Per-attempt means at one RUS round with lane angles `angles` (a tuple)."""
    phi = np.asarray(angles)
    trial = sc.preparation_cycles + sc.growth_steps*d
    prof = state_profile(phi, k, d, hw, ch, sc)
    att, states, _ = transversal_correction_resources(phi, k, hw, sc)
    c = prof.correction_probability
    corr_time = trial*np.asarray(att) + consume*np.asarray(states)
    return dict(inj=float(np.mean(-np.log1p(-prof.error))),
                floor=float(np.mean(1 + 2*c))*prof.preparation_floor_loss,
                lane=trial*float(np.mean(1/prof.acceptance)) + consume,
                corr=float(np.mean(c*corr_time)),
                acc=tuple(np.asarray(prof.acceptance, float)), dp=prof.preparation_distance)


@lru_cache(maxsize=65536)
def rotation_model(theta, d, k, hw, ch, sc, consume):
    trial = sc.preparation_cycles + sc.growth_steps*d
    inj = floor = lane = corr = attempts = 0.
    acc = []
    for j, angles in enumerate(chain_for(theta).rounds):
        t = round_terms(angles, d, k, hw, ch, sc, consume)
        w = 2.**(-j)
        inj, floor, lane, corr, attempts = (inj + w*t['inj'], floor + w*t['floor'], lane + w*t['lane'],
                                            corr + w*t['corr'], attempts + w)
        acc.append(t['acc'])
    return RotationModel(inj + floor, lane + corr, trial, consume, attempts, corr, tuple(acc), t['dp'])


@lru_cache(maxsize=65536)
def batch_times(theta, d, k, hw, ch, sc, consume, max_batch, tol=1e-9):
    """Expected cycles of a synchronized batch of b = 0..max_batch rotations sharing one angle chain."""
    rm = rotation_model(theta, d, k, hw, ch, sc, consume)
    b = np.arange(max_batch + 1)
    prep = np.zeros(max_batch + 1)
    for j, a in enumerate(rm.acc):
        r, tail = _retry_profile(a, max_batch, tol)
        if r is None:                                               # serial upper bound for this round
            prep += b*2.**(-j)*tail
            continue
        x = 2.**(-j)*r                                              # P(a lane still needs trial g+1 at round j)
        prep += np.sum(1 - (1 - x[:, None])**b[None, :], axis=0)
        prep += b*2.**(-j)*tail                                     # geometric tail beyond gmax, per lane
    prep += b*2.**(1 - len(rm.acc))*float(np.mean(1/np.asarray(rm.acc[-1])))   # omitted RUS rounds
    return rm.trial*prep + rm.consume*rm.attempts*b + b*rm.corr


GMAX_LIMIT = 100_000      # beyond this the repo switches to the analytic serial-preparation bound


@lru_cache(maxsize=65536)
def _retry_profile(a, max_batch, tol):
    """r_g = E_angle[(1-a)^g] for g < gmax, and the per-lane tail mean((1-a)^gmax / a).

    Returns (None, mean(1/a)) when gmax exceeds GMAX_LIMIT; the caller then charges the serial upper bound
    (every lane prepared on its own), as star.batch_preparation_rounds does."""
    a = np.asarray(a)
    amin = float(a.min())
    gmax = 1 if amin == 1 else max(1, ceil(np.log(tol*amin/(4*max(1, max_batch)))/np.log1p(-amin)))
    if gmax > GMAX_LIMIT:
        return None, float(np.mean(1/a))
    log_reject = np.log1p(-a)
    r = np.empty(gmax)
    for start in range(0, gmax, 2048):
        g = np.arange(start, min(start + 2048, gmax))[:, None]
        r[start:start + len(g)] = np.exp(g*log_reject[None, :]).mean(axis=1)
    return r, float(np.mean((1 - a)**gmax/a))


def layer_cycles(theta, count, stations, d, k, hw, ch, sc, consume):
    batches, rem = divmod(count, stations)
    t = batch_times(theta, d, k, hw, ch, sc, consume, stations)
    return batches*t[stations] + t[rem]


def _block_theta(block):
    if block.angles is None:
        return None
    if len(block.angles) != 1:
        raise ValueError('STAR layers must carry a single |theta|; split mixed layers')
    return float(block.angles[0][0])


def station_menu(max_count):
    s = sorted({int(round(x)) for x in np.geomspace(1, max(1, max_count), 40)} | {1, 2, 3, 4})
    return [x for x in s if x <= max(1, max_count)]


def min_qubits(wl: Workload, hw, ch=BASELINE, sc=STAR_BASELINE, criterion='fh', budget=accuracy.Budget(),
               stations=None):
    if hw.connectivity != 'grid':
        return None
    if any(c.toffolis or c.t_gates for c in wl.circuits):
        from ..qubitization import as_rotations
        wl = as_rotations(wl)          # T and Toffoli-T as pi/4 angle-state rotations
    n = wl.n_logical + wl.n_logical % 2
    data = fast_layout(n).area
    max_count = max(b.count for c in wl.circuits for b in c.blocks)
    S = np.array(stations or station_menu(max_count))
    best = None
    for k in sc.groups:
        prep_area = (2*sc.rotation_weight*k - 1)**2
        for d in range(3, sc.max_distance + 1, 2):
            if best is not None and (data + 1)*2*d*d + prep_area >= best['qubits']:
                break
            service, _ = measurement_times(n, d, ch, sc.surface_architecture or PBC)
            readout = wl.n_measure*d
            lam = -np.log1p(-surface.p_sc(d, hw, ch))
            tiles = data + S
            # Injection loss alone (no data, no time) is a lower bound on each circuit's loss: skip (k, d) early.
            rot_loss = []
            for c in wl.circuits:
                loss = 0.
                for b in c.blocks:
                    rm = rotation_model(_block_theta(b), d, k, hw, ch, sc, service)
                    dp = rm.prep_distance
                    loss += b.count*b.multiplicity*rm.loss
                rot_loss.append(loss)
            if criterion == 'fh' and not np.all(np.isfinite(
                    accuracy.shots_array(-np.expm1(-np.array(rot_loss)), 0., wl.algorithm_error, budget))):
                continue
            if criterion == 'quops' and rot_loss[0] > ch.threshold:
                continue
            per = []
            for c, loss in zip(wl.circuits, rot_loss):
                cyc = np.full(len(S), float(readout))
                for b in c.blocks:
                    th = _block_theta(b)
                    cyc += b.multiplicity*np.array([layer_cycles(th, b.count, int(s), d, k, hw, ch, sc, service)
                                                    for s in S])
                per.append(dict(cycles=cyc, loss=loss + tiles*cyc*lam, i_syn=np.zeros(1)))
            per_copy = 2*d*d*tiles + S*(2*dp - 1)**2
            pick = select(wl, per, per_copy, ch.cycle_seconds, budget, criterion, ch.threshold)
            if pick is None:
                continue
            (i,), copies, circuits = pick
            row = summary(copies, float(per_copy[i]), circuits)
            if best is None or row['qubits'] < best['qubits']:
                best = dict(row, approach='star_surface', workload=wl.name, distance=d, groups=k,
                            stations=int(S[i]), preparation_distance=dp)
    return best
