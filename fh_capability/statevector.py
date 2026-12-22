"""Minimal statevector tools for small-lattice checks. Qubit q is bit q of the basis index (little-endian)."""
import numpy as np


def masks(ops):
    x = z = 0
    ny = 0
    for q, p in ops:
        if p in 'XY':
            x |= 1 << q
        if p in 'ZY':
            z |= 1 << q
        ny += p == 'Y'
    return x, z, ny


def _parity(arr):
    arr = arr.copy()
    out = np.zeros(arr.shape, dtype=np.int64)
    while np.any(arr):
        out ^= arr & 1
        arr >>= 1
    return out


def apply_pauli(ops, psi, idx=None):
    """P psi with P = prod over ops; P = i^{nY} X^x Z^z."""
    n = psi.size
    idx = np.arange(n, dtype=np.int64) if idx is None else idx
    x, z, ny = masks(ops)
    sign = 1 - 2*_parity(idx & z)
    out = np.empty_like(psi)
    out[idx ^ x] = (1j**ny)*sign*psi
    return out


def apply_rotation(ops, theta, psi, idx=None):
    """exp(-i theta P / 2) psi."""
    return np.cos(theta/2)*psi - 1j*np.sin(theta/2)*apply_pauli(ops, psi, idx)


def basis_state(n_qubits, occupied):
    psi = np.zeros(1 << n_qubits, dtype=complex)
    psi[sum(1 << q for q in occupied)] = 1
    return psi


def pauli_sum_matrix(terms, n_qubits):
    """Sparse (CSR) matrix of sum coef * P."""
    from scipy.sparse import coo_matrix
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    rows, cols, vals = [], [], []
    for t in terms:
        x, z, ny = masks(t.ops)
        sign = 1 - 2*_parity(idx & z)
        rows.append(idx ^ x)
        cols.append(idx)
        vals.append(t.coef*(1j**ny)*sign)
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(dim, dim)).tocsr()
