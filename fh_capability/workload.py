"""The adapter contract between algorithms (Trotter, qubitization, QUOPS) and the cost models.

A Workload is a set of distinct logical circuits on the same register. Each circuit is described only by
what the cost models charge for: arbitrary-angle rotations (with their angles and commuting-layer
structure), Toffolis, explicit T gates, and the final Pauli measurements. Shot counts are not part of the
workload; accuracy.py derives them from each design's failure probability.
"""
from dataclasses import dataclass, field

from .problem import FHInstance
from .trotter import auto_order, strang_circuit


@dataclass(frozen=True)
class LayerBlock:
    """`multiplicity` identical layers of `count` mutually commuting rotations.

    angles: ((|theta|, n), ...) summing to `count`, or None for angles uniform on [0, 2 pi) (QUOPS).
    weight: Pauli weight of the rotations, where it matters (STAR, direct); None if mixed or unknown.
    """
    count: int
    multiplicity: int
    angles: tuple | None
    weight: int | None = None


@dataclass(frozen=True)
class Circuit:
    label: str
    blocks: tuple = ()           # rotation layers
    toffolis: int = 0            # Toffoli / AND gates (qubitization)
    toffoli_depth: int = 0       # sequential Toffoli layers
    t_gates: int = 0             # explicit T gates
    time: float | None = None    # simulated time, for FH circuits

    @property
    def rotations(self):
        return sum(b.count*b.multiplicity for b in self.blocks)

    @property
    def rotation_layers(self):
        return sum(b.multiplicity for b in self.blocks if b.count)

    def angle_histogram(self):
        hist = {}
        for b in self.blocks:
            if b.angles is None:
                hist['uniform'] = hist.get('uniform', 0) + b.count*b.multiplicity
                continue
            for theta, n in b.angles:
                hist[theta] = hist.get(theta, 0) + n*b.multiplicity
        return hist


@dataclass(frozen=True)
class Workload:
    name: str
    n_logical: int               # algorithm qubits (incl. algorithm ancillas, excl. factories / routing)
    n_measure: int               # final transformed Pauli measurements per circuit
    circuits: tuple
    algorithm_error: float = 0.  # Trotter or polynomial error on each observable, absolute
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def max_rotations(self):
        return max(c.rotations for c in self.circuits)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #

def trotter_workload(inst: FHInstance, tau_max, eps_trotter, order=None, times=None):
    """One Strang circuit per measurement time t_k, with n_k = ceil(t_k / tau_max) steps.

    eps_trotter: the Trotter error assigned to every observable at every t_k (free parameter for now, chosen
    together with tau_max by the caller).
    """
    order = list(order or auto_order(inst))
    circuits = []
    for t in (times or inst.times):
        sc = strang_circuit(inst, t, tau_max, order)
        blocks = tuple(LayerBlock(l.count, k, l.angles, 2 if l.group == 'U' else None) for l, k in sc.blocks)
        circuits.append(Circuit(f"t={t:.4g}", blocks, time=t))
    return Workload(f"FH-Trotter {inst.L1}x{inst.L2}", 2*inst.m, 2*inst.m, tuple(circuits), eps_trotter,
                    meta=dict(instance=inst, tau_max=tau_max, order=order, algorithm='trotter2'))


def quops_workload(w, ensemble):
    """QUOPS circuit as a workload (for regression against the paper's QUOPS numbers)."""
    from capability.quops import layer_counts
    n_rot, _ = layer_counts(w, ensemble)
    return Workload(f"QUOPS {ensemble} w={w}", w, 0,
                    (Circuit('quops', (LayerBlock(w, n_rot, None, 1),)),),
                    meta=dict(w=w, ensemble=ensemble, algorithm='quops'))
