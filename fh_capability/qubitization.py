"""Qubitization + generalized QSP for exp(-iHt_k), one circuit per measurement time.

Walk operator W = R PREPARE^dag SELECT PREPARE (block encoding of H/lambda) for the JW Hamiltonian of trotter.py.
exp(-i H t) = sum_k (-i)^k J_k(lambda t) T_k(H/lambda); generalized QSP implements the degree-R truncation with R
walk steps (Berry, Motlagh, Pantaleoni, Wiebe, arXiv:2401.10321, "doubling the efficiency"), where R is the
smallest degree with truncation error 2 sum_{k>R} |J_k(lambda t)| <= eps_poly. Each step also applies one
arbitrary-angle GQSP phase rotation on the signal qubit.

Per walk step (Babbush et al. 2018, arXiv:1805.03662, Sec. V and Fig. 19, planar Hubbard):
  SELECT   10 N + O(log N) T gates, N = 2m spin orbitals                       [cited]
  PREPARE  three-coefficient state + spread over (p_x, p_y, sigma) and the neighbour offset; O(log(N/eps)).
           Open boundaries add comparisons that exclude the wrap-around bonds.  [assumed constants below]
  ancillas 3 log N + O(1)                                                      [cited; O(1) assumed below]
lambda comes from our own open-boundary decomposition (trotter.lcu_one_norm); the paper's periodic
lambda = 2 N t + N u / 2 also counts the single-Z terms, which we drop (they commute with H).
"""
from dataclasses import dataclass
from math import ceil, log2, pi

import numpy as np
from scipy.special import jv

from .problem import FHInstance
from .provenance import Assumed, Cited
from .trotter import lcu_one_norm
from .workload import Circuit, LayerBlock, Workload

SELECT_T_PER_N = Cited(10, "arXiv:1805.03662 Fig. 19", "SELECT T count 10N + O(log N)")
SELECT_T_LOG = Assumed(8, "O(log N) term of SELECT: unary-iteration control, taken as 8 log2 N T")
PREPARE_ROTATIONS = Assumed(3, "arbitrary rotations to load the three coefficients (U, V, T) per PREPARE")
PREPARE_T_LOG = Assumed(16, "T per PREPARE for spreading over sites and open-boundary comparisons: 16 log2 N")
ANCILLA_LOG = Cited(3, "arXiv:1805.03662 Sec. V C", "3 log N + O(1) ancillas for PREPARE and SELECT")
ANCILLA_CONST = Assumed(4, "O(1) ancillas: U and V flags, the walk control, and the GQSP signal qubit")
EPS_POLY = Assumed(1e-3, "GQSP truncation error per circuit (operator norm); a free budget share")


def truncation_degree(x, eps):
    """Smallest R with 2 sum_{k>R} |J_k(x)| <= eps (Jacobi-Anger tail of exp(-i x cos theta))."""
    if x == 0:
        return 0
    kmax = int(x + 20*x**(1/3) + 60 + 4*np.log(1/eps))
    k = np.arange(kmax + 1)
    tail = 2*np.cumsum(np.abs(jv(k, x))[::-1])[::-1]              # tail[k] = 2 sum_{j>=k} |J_j|
    ok = np.nonzero(tail <= eps)[0]
    return int(ok[0] - 1) if len(ok) else kmax


@dataclass(frozen=True)
class WalkCost:
    n_system: int
    ancillas: int
    t_per_step: int
    rotations_per_step: int


def walk_cost(inst: FHInstance):
    N = 2*inst.m
    lg = ceil(log2(N))
    t_sel = SELECT_T_PER_N.value*N + SELECT_T_LOG.value*lg
    t_prep = PREPARE_T_LOG.value*lg
    return WalkCost(N, ANCILLA_LOG.value*lg + ANCILLA_CONST.value, int(t_sel + 2*t_prep),
                    2*PREPARE_ROTATIONS.value + 1)


def qubitization_workload(inst: FHInstance, eps_poly=EPS_POLY.value, times=None):
    """One GQSP circuit per t_k. algorithm_error = 2 eps_poly bounds |d<O>| for the width-2 estimator
    (operator-norm error eps gives state error <= eps and |d<O>| <= w eps)."""
    lam = lcu_one_norm(inst)
    wc = walk_cost(inst)
    circuits = []
    for t in (times or inst.times):
        R = truncation_degree(lam*t, eps_poly)
        # rotations: R GQSP phases + one extra, and the PREPARE coefficient rotations; angles generic (uniform)
        rot = LayerBlock(1, R*wc.rotations_per_step + 1, None, 1)
        circuits.append(Circuit(f"t={t:.4g}", (rot,), t_gates=R*wc.t_per_step, time=t))
    return Workload(f"FH-Qubitization {inst.L1}x{inst.L2}", wc.n_system + wc.ancillas, wc.n_system,
                    tuple(circuits), 2*eps_poly,
                    meta=dict(instance=inst, algorithm='qubitization_gqsp', lam=lam, eps_poly=eps_poly,
                              walk_cost=wc))


def as_rotations(wl: Workload):
    """For STAR: express every T gate as a pi/4 rotation (one per layer, sequential), keep other rotations."""
    out = []
    for c in wl.circuits:
        blocks = c.blocks
        t = c.t_gates + 4*c.toffolis
        if t:
            blocks = blocks + (LayerBlock(1, t, ((pi/4, 1),), 1),)
        out.append(Circuit(c.label, blocks, time=c.time))
    return Workload(wl.name, wl.n_logical, wl.n_measure, tuple(out), wl.algorithm_error, wl.meta)
