"""Fermi-Hubbard capability C(N): the largest size m = L1 L2 solvable with at most N physical qubits.

P_m is solved by solving any instance with L1 L2 >= m (L1, L2 >= 4), so for each lattice we record the fewest
qubits over designs, and C(N) is the largest area among lattices whose cost is <= N. The Trotter step tau and the
Trotter error eps_trotter are free parameters passed straight through (no model links them yet).
"""
from dataclasses import dataclass

import numpy as np

from capability.config import N_MAX

from .problem import FHInstance
from .workload import trotter_workload


@dataclass(frozen=True)
class TrotterParams:
    tau_J: float = 0.1            # Trotter step in units of 1/J (free)
    eps_trotter: float = 0.02     # Trotter error per observable (free; supplied, not modelled)
    J: float = 1.0
    U: float = 4.0
    t_max_factor: float = 1.0     # t_max = factor * max(L1, L2) / (2J); the paper's default is 1
    eps: float = 0.1              # accuracy per observable
    fault_model: str = 'worst'    # accuracy.FAULT_MODELS; worst-case bias certifies the FH definition

    def instance(self, L1, L2):
        return FHInstance(L1, L2, J=self.J, U=self.U, eps=self.eps,
                          t_max=self.t_max_factor*max(L1, L2)/(2*self.J))

    def budget(self):
        from .accuracy import Budget
        return Budget(eps=self.eps, fault_model=self.fault_model)


def sweep(evaluate, params=TrotterParams(), n_max=N_MAX, workload_fn=None, L2_step=1, aspect_max=None):
    """For each L1 >= 4, grow L2 from L1 until the cost exceeds n_max (cost is nondecreasing in L2 at fixed L1);
    stop when the square L1 x L1 fails. evaluate(workload) -> design dict with 'qubits', or None."""
    workload_fn = workload_fn or (lambda inst: trotter_workload(inst, params.tau_J/params.J, params.eps_trotter))
    rows = []
    L1 = 4
    while True:
        L2 = L1
        while aspect_max is None or L2 <= aspect_max*L1:
            row = evaluate(workload_fn(params.instance(L1, L2)))
            if row is None or row['qubits'] > n_max:
                break
            rows.append(dict(row, L1=L1, L2=L2, m=L1*L2))
            L2 += L2_step
        if L2 == L1:
            return rows
        L1 += 1


def capability(rows, N):
    fit = [r['m'] for r in rows if r['qubits'] <= N]
    return max(fit) if fit else 0


def curve(rows, grid=None):
    grid = np.unique(np.round(np.geomspace(1, N_MAX, 601))) if grid is None else grid
    return grid, np.array([capability(rows, N) for N in grid])
