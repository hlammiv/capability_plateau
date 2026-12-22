"""Second-order (Strang) Trotterization of the Fermi-Hubbard Hamiltonian under Jordan-Wigner.

Terms (rotation convention R_P(theta) = exp(-i theta P / 2), as in the paper):
  hopping bond <ij>, spin s, modes p < q in JW order:
      -J (c+_p c_q + h.c.) = -J/2 (X_p Z..Z X_q + Y_p Z..Z Y_q)        -> two rotations, theta = -J * tau
  on-site U n_up n_dn = U/4 (1 - Z_up - Z_dn + Z_up Z_dn)            -> one ZZ rotation, theta = U tau / 2
The constant and the single-Z terms are dropped. All modes carry the same -U/4 Z coefficient, so their sum is
-U/4 (2m - 2 N_f) and commutes with H; on the fixed-particle-number sector of the problem it is a global phase.

Groups: 'U' (all on-site ZZ), and four hopping classes ('h', 0), ('h', 1), ('v', 0), ('v', 1). Bonds within a
class are disjoint, so all rotations within a group commute. A Strang step over the ordered groups
g_1, ..., g_K is
    g_1(tau/2) g_2(tau/2) ... g_{K-1}(tau/2) g_K(tau) g_{K-1}(tau/2) ... g_1(tau/2),
and consecutive steps merge the adjacent g_1 half-steps, so n steps have n + 1 g_1 layers (n - 1 at full angle,
two at half angle), n g_K layers, and 2n layers of each middle group.
"""
from dataclasses import dataclass, field

import numpy as np

from .problem import FHInstance

GROUPS = ('U', ('h', 0), ('h', 1), ('v', 0), ('v', 1))


# --------------------------------------------------------------------------- #
# Jordan-Wigner mode ordering
# --------------------------------------------------------------------------- #

def snake_index(inst: FHInstance, r, c):
    """Boustrophedon order: even rows left to right, odd rows right to left."""
    return r*inst.L2 + (c if r % 2 == 0 else inst.L2 - 1 - c)


def mode(inst: FHInstance, site, spin, ordering='interleaved'):
    """JW qubit index of (site, spin). 'interleaved': 2*snake + spin. 'blocked': spin*m + snake."""
    s = snake_index(inst, *site)
    if ordering == 'interleaved':
        return 2*s + spin
    if ordering == 'blocked':
        return spin*inst.m + s
    raise ValueError(ordering)


# --------------------------------------------------------------------------- #
# Pauli terms
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PauliTerm:
    coef: float
    ops: tuple          # sorted ((qubit, 'X'|'Y'|'Z'), ...)
    group: object

    @property
    def weight(self):
        return len(self.ops)


def hopping_paulis(p, q):
    """The two Pauli strings of c+_p c_q + c+_q c_p (p != q) with coefficient 1/2 each."""
    p, q = min(p, q), max(p, q)
    zs = tuple((k, 'Z') for k in range(p + 1, q))
    return [((p, 'X'),) + zs + ((q, 'X'),), ((p, 'Y'),) + zs + ((q, 'Y'),)]


def group_of_bond(direction, parity):
    return (direction, parity)


def pauli_terms(inst: FHInstance, ordering='interleaved'):
    """Explicit JW Pauli decomposition (constant and single-Z terms dropped; see module docstring)."""
    terms = []
    for a, b, direction, parity in inst.bonds():
        for spin in (0, 1):
            for ops in hopping_paulis(mode(inst, a, spin, ordering), mode(inst, b, spin, ordering)):
                terms.append(PauliTerm(-inst.J/2, ops, (direction, parity)))
    for site in inst.sites():
        u, d = sorted((mode(inst, site, 0, ordering), mode(inst, site, 1, ordering)))
        terms.append(PauliTerm(inst.U/4, ((u, 'Z'), (d, 'Z')), 'U'))
    return terms


def group_sizes(inst: FHInstance):
    """Rotations per group (closed form, no term enumeration)."""
    L1, L2 = inst.L1, inst.L2
    h = [L1*((L2 - 1 + 1)//2), L1*((L2 - 1)//2)]     # bonds (r,c)-(r,c+1) with c even / odd
    v = [L2*((L1 - 1 + 1)//2), L2*((L1 - 1)//2)]
    return {'U': inst.m, ('h', 0): 4*h[0], ('h', 1): 4*h[1], ('v', 0): 4*v[0], ('v', 1): 4*v[1]}


def lcu_one_norm(inst: FHInstance):
    """Sum of |coefficients| of the retained Pauli terms (used by qubitization)."""
    return 4*inst.n_bonds*abs(inst.J)/2 + inst.m*abs(inst.U)/4


# --------------------------------------------------------------------------- #
# Strang schedule
# --------------------------------------------------------------------------- #

def auto_order(inst: FHInstance):
    """Put the two largest groups at the outer (merged) and central positions; they appear once per step."""
    sizes = group_sizes(inst)
    ranked = sorted(GROUPS, key=lambda g: (-sizes[g], str(g)))
    outer, center = ranked[0], ranked[1]
    middle = [g for g in GROUPS if g not in (outer, center)]
    return [outer] + middle + [center]


@dataclass(frozen=True)
class RotationLayer:
    """`count` commuting rotations of one group; every rotation in the group has |theta| = angle."""
    group: object
    count: int
    angles: tuple        # distinct |theta| values present in the layer with their multiplicities ((theta, n), ...)


def group_angle(inst: FHInstance, group, tau):
    return abs(inst.U)*tau/2 if group == 'U' else abs(inst.J)*tau


@dataclass
class StrangCircuit:
    """n_steps merged Strang steps of size tau. Layers are stored as (layer, multiplicity) pairs."""
    inst: FHInstance
    tau: float
    n_steps: int
    order: list
    blocks: list = field(default_factory=list)

    def __post_init__(self):
        sizes = group_sizes(self.inst)
        g1, gK, middle = self.order[0], self.order[-1], self.order[1:-1]
        n = self.n_steps

        def layer(g, scale):
            return RotationLayer(g, sizes[g], ((group_angle(self.inst, g, scale*self.tau), sizes[g]),))

        blocks = [(layer(g1, .5), 2)]
        if n > 1:
            blocks.append((layer(g1, 1.), n - 1))
        blocks += [(layer(g, .5), 2*n) for g in middle]
        blocks.append((layer(gK, 1.), n))
        self.blocks = [(l, k) for l, k in blocks if l.count > 0 and k > 0]

    @property
    def rotations(self):
        return sum(l.count*k for l, k in self.blocks)

    @property
    def layers(self):
        return sum(k for l, k in self.blocks if l.count > 0)

    def angle_histogram(self):
        """{|theta|: number of rotations} over the whole circuit."""
        hist = {}
        for l, k in self.blocks:
            for theta, c in l.angles:
                hist[theta] = hist.get(theta, 0) + c*k
        return hist

    def sequence(self):
        """Explicit ordered list of (group, tau_fraction) layers. Only for small n (tests, compilers)."""
        g1, gK, middle = self.order[0], self.order[-1], self.order[1:-1]
        seq = [(g1, .5)]
        for step in range(self.n_steps):
            seq += [(g, .5) for g in middle] + [(gK, 1.)] + [(g, .5) for g in reversed(middle)]
            seq.append((g1, .5 if step == self.n_steps - 1 else 1.))
        return seq


def rotations_per_step(inst: FHInstance, order=None):
    """Asymptotic rotations per merged Strang step: R_1 + R_K + 2 * sum(middle)."""
    order = order or auto_order(inst)
    s = group_sizes(inst)
    return s[order[0]] + s[order[-1]] + 2*sum(s[g] for g in order[1:-1])


def strang_circuit(inst: FHInstance, t, tau_max, order=None):
    """Circuit for exp(-iHt) with n = ceil(t/tau_max) steps of tau = t/n <= tau_max."""
    n = max(1, int(np.ceil(t/tau_max - 1e-12)))
    return StrangCircuit(inst, t/n, n, list(order or auto_order(inst)))


def trotter_error(inst: FHInstance, tau, t):
    """Hook for the Trotter-error model. The step size is a free parameter for now, so the caller supplies the
    Trotter error as a budget share (accuracy.Budget.eps_trotter)."""
    raise NotImplementedError("Trotter error model not chosen yet; pass eps_trotter explicitly")
