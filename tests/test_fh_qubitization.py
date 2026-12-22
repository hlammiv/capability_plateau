import numpy as np
import pytest
from scipy.special import jv

from fh_capability.problem import FHInstance
from fh_capability.qubitization import (qubitization_workload, truncation_degree, walk_cost, as_rotations)
from fh_capability.statevector import pauli_sum_matrix
from fh_capability.trotter import lcu_one_norm, pauli_terms


def test_lcu_block_encoding_2x2():
    """(<prep| x I) SELECT (|prep> x I) = H / lambda for the JW terms of a 2x2 lattice."""
    inst = FHInstance(2, 2, J=1.0, U=4.0)
    terms = pauli_terms(inst)
    n = 2*inst.m
    lam = lcu_one_norm(inst)
    amps = np.sqrt([abs(t.coef)/lam for t in terms])
    mats = [np.sign(t.coef)*pauli_sum_matrix([type(t)(1.0, t.ops, t.group)], n).toarray() for t in terms]
    dim = 1 << n
    select = np.zeros((len(terms)*dim, len(terms)*dim), complex)
    for i, M in enumerate(mats):
        select[i*dim:(i + 1)*dim, i*dim:(i + 1)*dim] = M
    prep = np.kron(amps[:, None], np.eye(dim))
    block = prep.T @ select @ prep
    H = pauli_sum_matrix(terms, n).toarray()
    assert np.allclose(block, H/lam)
    assert np.linalg.norm(H, 2) <= lam + 1e-9


@pytest.mark.parametrize('x,eps', [(5., 1e-3), (50., 1e-6), (400., 1e-3)])
def test_truncation_degree(x, eps):
    R = truncation_degree(x, eps)
    theta = np.linspace(0, np.pi, 801)
    k = np.arange(1, R + 1)
    approx = jv(0, x) + 2*np.sum(((-1j)**k)[:, None]*jv(k, x)[:, None]*np.cos(np.outer(k, theta)), axis=0)
    assert np.max(np.abs(approx - np.exp(-1j*x*np.cos(theta)))) <= eps
    assert R >= x/2                                      # degree grows at least linearly in lambda t


@pytest.mark.parametrize('L,implied', [(6, 9.3e7/1.28e5), (8, 2.9e8/2.27e5), (10, 7.1e8/3.55e5)])
def test_walk_step_vs_babbush_table(L, implied):
    """Babbush et al. Table IV / VI: T count / W queries = S + 2P per step (periodic lattice).
    Our open-boundary step carries larger assumed O(log N) terms, so it must not undercut theirs by more than
    rounding and should stay within 1.5x."""
    wc = walk_cost(FHInstance(L, L))
    assert 0.97*implied <= wc.t_per_step <= 1.5*implied


def test_workload_and_star_conversion():
    wl = qubitization_workload(FHInstance(4, 4))
    assert wl.n_logical == 32 + 3*5 + 4
    assert all(c.t_gates > 0 for c in wl.circuits)
    r = as_rotations(wl)
    assert all(c.t_gates == 0 and c.rotations == wl.circuits[i].rotations + wl.circuits[i].t_gates
               for i, c in enumerate(r.circuits))
