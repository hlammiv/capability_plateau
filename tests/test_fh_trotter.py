import numpy as np
import pytest
from scipy.sparse import identity, kron, csr_matrix
from scipy.sparse.linalg import expm_multiply

from fh_capability.problem import FHInstance, instances_for_size
from fh_capability.statevector import apply_rotation, basis_state, pauli_sum_matrix
from fh_capability.trotter import (GROUPS, auto_order, group_angle, group_sizes, lcu_one_norm, mode,
                                   pauli_terms, rotations_per_step, strang_circuit)


# ---------------------------------------------------------------- independent fermionic construction
def annihilators(n):
    """c_q = Z_0 ... Z_{q-1} (X_q + i Y_q)/2 built from 2x2 Kronecker products, qubit q = bit q."""
    I2 = csr_matrix(np.eye(2))
    Z = csr_matrix(np.diag([1., -1.]))
    lower = csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))     # |0><1|: removes a fermion
    cs = []
    for q in range(n):
        op = None
        for k in range(n - 1, -1, -1):                               # kron order: qubit n-1 is most significant
            f = Z if k < q else (lower if k == q else I2)
            op = f if op is None else kron(op, f, format='csr')
        cs.append(op)
    return cs


def fermionic_hamiltonian(inst, ordering):
    n = 2*inst.m
    c = annihilators(n)
    H = csr_matrix((1 << n, 1 << n), dtype=complex)
    for a, b, *_ in inst.bonds():
        for s in (0, 1):
            p, q = mode(inst, a, s, ordering), mode(inst, b, s, ordering)
            H = H - inst.J*(c[p].getH() @ c[q] + c[q].getH() @ c[p])
    for site in inst.sites():
        u, d = mode(inst, site, 0, ordering), mode(inst, site, 1, ordering)
        H = H + inst.U*(c[u].getH() @ c[u]) @ (c[d].getH() @ c[d])
    return H


@pytest.mark.parametrize('shape', [(1, 3), (2, 2)])
@pytest.mark.parametrize('ordering', ['interleaved', 'blocked'])
def test_jw_pauli_decomposition_matches_fermions(shape, ordering):
    inst = FHInstance(*shape, J=0.7, U=2.3)
    n = 2*inst.m
    Hf = fermionic_hamiltonian(inst, ordering).toarray()
    Hp = pauli_sum_matrix(pauli_terms(inst, ordering), n).toarray()
    # dropped: constant U m/4 and -U/4 sum_q Z_q
    zsum = np.diag([sum(1 - 2*((b >> q) & 1) for q in range(n)) for b in range(1 << n)])
    assert np.allclose(Hf, Hp + inst.U*inst.m/4*np.eye(1 << n) - inst.U/4*zsum)


def test_groups_commute_and_counts():
    inst = FHInstance(4, 5)
    terms = pauli_terms(inst)
    sizes = group_sizes(inst)
    for g in GROUPS:
        assert sum(t.group == g for t in terms) == sizes[g]
    assert sum(sizes.values()) == inst.m + 4*inst.n_bonds
    assert np.isclose(lcu_one_norm(inst), sum(abs(t.coef) for t in terms))


def test_strang_counts_closed_form():
    inst = FHInstance(4, 6)
    order = auto_order(inst)
    s = group_sizes(inst)
    for n in (1, 2, 7):
        circ = strang_circuit(inst, t=n*0.1, tau_max=0.1, order=order)
        assert circ.n_steps == n
        assert circ.rotations == n*rotations_per_step(inst, order) + s[order[0]]
        assert circ.rotations == sum(s[g] for g, _ in circ.sequence())
        assert sum(circ.angle_histogram().values()) == circ.rotations


def strang_state(inst, circ, psi, terms):
    by_group = {g: [t for t in terms if t.group == g] for g in GROUPS}
    idx = np.arange(psi.size, dtype=np.int64)
    for g, frac in circ.sequence():
        for t in by_group[g]:
            psi = apply_rotation(t.ops, 2*t.coef*frac*circ.tau, psi, idx)
    return psi


def test_strang_is_second_order():
    inst = FHInstance(2, 3, J=1.0, U=4.0)
    terms = pauli_terms(inst)
    n = 2*inst.m
    occ = [mode(inst, site, spin) for site, spin in inst.initial_occupation()]
    psi0 = basis_state(n, occ)
    H = pauli_sum_matrix(terms, n)
    t = 0.6
    exact = expm_multiply(-1j*t*H, psi0)
    errs = []
    for steps in (4, 8, 16):
        circ = strang_circuit(inst, t, t/steps)
        errs.append(np.linalg.norm(strang_state(inst, circ, psi0, terms) - exact))
    ratios = [errs[i]/errs[i + 1] for i in range(2)]
    assert all(3.6 < r < 4.4 for r in ratios), (errs, ratios)


def test_angles():
    inst = FHInstance(4, 4, J=1.0, U=4.0)
    assert group_angle(inst, 'U', 0.1) == pytest.approx(0.2)
    assert group_angle(inst, ('h', 0), 0.1) == pytest.approx(0.1)


def test_problem_defaults():
    inst = FHInstance(4, 6)
    assert inst.hole == (1, 2)
    assert len(inst.times) == 30                       # t_max = 6/2 = 3, dt = 0.1
    assert len(inst.initial_occupation()) == inst.m - 1
    assert all(i.m >= 30 and min(i.L1, i.L2) >= 4 for i in instances_for_size(30))
