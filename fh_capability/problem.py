"""Fermi-Hubbard problem class (paper Sec. 2, 02-comparison-framework.tex, sec:fermi-hubbard-problem).

Open L1 x L2 lattice, L1, L2 >= 4, size m = L1 L2. H = -J sum_<ij>,s (c+_is c_js + h.c.) + U sum_i n_iu n_id.
Initial state: Neel (spin up on eta_i = +1) with a hole at the central site. Observables M_s(t_k), n_d(t_k) at
t_k = k dt, k = 1..floor(t_max/dt), t_max = max(L1, L2)/(2J), each to absolute error eps with 95% confidence.

Sites are 0-indexed here: site (r, c) with r < L1, c < L2. The paper's 1-indexed sign (-1)^(r+c) and central
hole (ceil(L1/2), ceil(L2/2)) map to (-1)^(r+c) and ((L1+1)//2 - 1, (L2+1)//2 - 1).
"""
from dataclasses import dataclass
from math import floor

from .provenance import Free, Paper

SRC = "02-comparison-framework.tex:sec:fermi-hubbard-problem"

DEFAULTS = dict(
    U_over_J=Paper(4.0, SRC, "fixed U/J = 4; kept free in this pipeline"),
    J_dt=Paper(0.1, SRC, "J dt = 0.1 (SG: choose dt and eps)"),
    eps=Paper(0.1, SRC, "absolute error on each observable at each t_k"),
    confidence=Paper(0.95, SRC, "each estimate at >= 95% confidence"),
    t_max_factor=Paper(0.5, SRC, "t_max = max(L1, L2)/(2J) (SG: final time can be modified)"),
)


@dataclass(frozen=True)
class FHInstance:
    L1: int
    L2: int
    J: float = 1.0
    U: float = 4.0
    dt: float | None = None          # measurement spacing; default J dt = 0.1
    eps: float = 0.1
    confidence: float = 0.95
    t_max: float | None = None       # default max(L1, L2)/(2J)

    def __post_init__(self):
        if self.L1 < 1 or self.L2 < 1:
            raise ValueError("lattice dimensions must be positive")

    # ---- lattice
    @property
    def m(self):
        return self.L1*self.L2

    def site(self, r, c):
        return r*self.L2 + c

    def sites(self):
        return [(r, c) for r in range(self.L1) for c in range(self.L2)]

    def eta(self, r, c):
        return 1 if (r + c) % 2 == 0 else -1

    @property
    def hole(self):
        return ((self.L1 + 1)//2 - 1, (self.L2 + 1)//2 - 1)

    def bonds(self):
        """Nearest-neighbour bonds as ((r, c), (r', c'), direction, parity).

        direction 'h' joins (r, c)-(r, c+1) with parity c % 2; 'v' joins (r, c)-(r+1, c) with parity r % 2.
        Bonds with the same (direction, parity) are disjoint, so the four classes give a proper bond colouring.
        """
        out = []
        for r in range(self.L1):
            for c in range(self.L2 - 1):
                out.append(((r, c), (r, c + 1), 'h', c % 2))
        for r in range(self.L1 - 1):
            for c in range(self.L2):
                out.append(((r, c), (r + 1, c), 'v', r % 2))
        return out

    @property
    def n_bonds(self):
        return self.L1*(self.L2 - 1) + self.L2*(self.L1 - 1)

    # ---- times
    @property
    def dt_meas(self):
        return self.dt if self.dt is not None else 0.1/self.J

    @property
    def t_final(self):
        return self.t_max if self.t_max is not None else max(self.L1, self.L2)/(2*self.J)

    @property
    def times(self):
        n = floor(self.t_final/self.dt_meas + 1e-9)
        return [k*self.dt_meas for k in range(1, n + 1)]

    # ---- initial state: occupied (site, spin) pairs; spin 0 = up, 1 = down
    def initial_occupation(self):
        occ = []
        for r, c in self.sites():
            if (r, c) == self.hole:
                continue
            occ.append(((r, c), 0 if self.eta(r, c) == 1 else 1))
        return occ


def instances_for_size(m_min, L_min=4, J=1.0, U=4.0, **kw):
    """Every L1 <= L2 lattice with L1, L2 >= L_min and the smallest area >= m_min for that L1.

    The problem P_m is solved by solving any instance with L1 L2 >= m, so the cheapest such instance counts.
    """
    out = []
    L1 = L_min
    while L1*L1 <= max(m_min, L_min*L_min) or L1 == L_min:
        L2 = max(L1, -(-m_min//L1))
        out.append(FHInstance(L1, L2, J=J, U=U, **kw))
        L1 += 1
        if L1 > L2:
            break
    return out
