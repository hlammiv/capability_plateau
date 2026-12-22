"""Direct (unencoded) execution of Fermi-Hubbard circuits: a rigorous lower bound on fault locations.

Any direct implementation of an FH circuit on 2m modes, for any fermion-to-qubit encoding with at least one
qubit per mode, has at least
    2m preparations + 2m measurements                         (every mode is read out for M_s and n_d)
  + for each Pauli rotation of weight >= 2: one Rz and at least 2 CNOTs (an entangling rotation needs two)
  + one Rz per explicit T gate and 13 locations per Toffoli (qubitization)
fault locations, before idles, basis changes, routing, or encoding overhead.

For Trotter workloads a second, depth-based bound also applies. Every qubit is a fault location in every layer
(gate or idle, as the paper counts them). Each Trotter term is compiled on its own, as in the paper's direct model.
A mode touched in sequence by K non-commuting hopping/on-site layers then needs >= 2 CNOT layers per touch,
because a non-Clifford two-mode rotation needs two CNOTs. With preparation and measurement,
depth D >= 2 K_max + 2, and the locations are at least 2m D. This holds for any encoding with at least one
qubit per mode. The bound used is the larger of the two, and each shot takes at least D layers.

Under the uniform model each location fails with probability p, so P_fail >= 1 - (1 - p)^LB. If the bias bound w_O * P_fail alone exceeds
the budget, no encoding or router can rescue the instance, and the full compilers are unnecessary.

The paper's direct model also forbids error mitigation and postselection (Sec. 3.2).
"""
from math import expm1, log1p

from .. import accuracy
from ..workload import Workload


def trotter_depth_bound(wl: Workload, circuit):
    """(locations >= n_qubits * D, D) from the per-mode touch count of the Strang sequence; None if not Trotter."""
    inst, order, tau_max = (wl.meta.get(k) for k in ('instance', 'order', 'tau_max'))
    if wl.meta.get('algorithm') != 'trotter2' or circuit.time is None or inst is None:
        return None
    from ..trotter import strang_circuit
    sites = {'U': set(inst.sites())}
    for a, b, d, par in inst.bonds():
        sites.setdefault((d, par), set()).update((a, b))
    touches = dict.fromkeys(inst.sites(), 0)
    for group, _ in strang_circuit(inst, circuit.time, tau_max, order).sequence():
        for s in sites.get(group, ()):
            touches[s] += 1
    depth = 2*max(touches.values()) + 2
    return wl.n_logical*depth, depth


def gate_lower_bound(wl: Workload, circuit):
    prep_meas = 2*wl.n_logical
    rot = circuit.rotations*3                 # Rz + >= 2 CNOT per entangling rotation (all FH rotations are)
    tof = circuit.toffolis*(6 + 7)            # >= 6 CNOT + 7 T-type Rz per Toffoli
    t = circuit.t_gates                       # each explicit T is one native Rz location
    return prep_meas + rot + tof + t


def location_lower_bound(wl: Workload, circuit):
    """(locations, depth): the larger of the gate and depth bounds; depth defaults to locations / n_qubits."""
    gates = gate_lower_bound(wl, circuit)
    depth_bound = trotter_depth_bound(wl, circuit)
    if depth_bound is None:
        return gates, -(-gates//wl.n_logical)
    locs, depth = depth_bound
    return max(gates, locs), max(depth, -(-gates//wl.n_logical))


def evaluate(wl: Workload, hw, budget=accuracy.Budget(), n_max=1e6, t_op=100e-9):
    """Necessary conditions for direct execution of every circuit (passes=False rules the instance out).

    Bias: the location lower bound gives P_fail >= 1 - (1-p)^LB, checked against the budget for the chosen fault
    model. Time: each shot takes at least max(D, ceil(LB / n_qubits)) native steps; with the most copies that fit in
    n_max qubits (no routing ancillas), all shots must fit in a week.
    """
    from capability.config import WEEK_SECONDS
    rows = []
    copies = max(1, int(n_max//wl.n_logical))
    work = 0.
    for c in wl.circuits:
        lb, depth = location_lower_bound(wl, c)
        p_fail = -expm1(lb*log1p(-hw.p))
        frac = accuracy.max_bias_fraction(p_fail, 0., wl.algorithm_error, budget)
        shots = accuracy.shots_required(p_fail, 0., wl.algorithm_error, budget)
        seconds = depth*t_op
        work += shots*seconds
        rows.append(dict(circuit=c.label, locations_lb=lb, p_fail_lb=p_fail, bias_fraction_lb=frac,
                         shots_lb=shots, seconds_lb=seconds))
    wall_lb = work/copies
    passes = all(r['bias_fraction_lb'] < 1 for r in rows) and wall_lb <= WEEK_SECONDS
    return dict(approach='direct', passes=passes, wall_seconds_lb=wall_lb, copies_max=copies,
                worst=max(rows, key=lambda r: r['bias_fraction_lb']), circuits=rows)
