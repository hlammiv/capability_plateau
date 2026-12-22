# Fermi-Hubbard capability

`fh_capability/` estimates Fermi-Hubbard (FH) capability, the counterpart of the QUOPS curves. It produces C(N), the
largest lattice m = L1 L2 whose observables can be estimated within one week on at most N physical qubits, together
with a crossover table in the format of `tab:quops-results`. It covers the five implementation approaches:

| Approach | Hardware | Model |
|---|---|---|
| Direct (unencoded) | H1, H2 | lower bounds only (`costs/direct.py`); they rule out every instance under the headline rule |
| Surface code, sequential PBC | H1 | `costs/surface.py`, wrapping `surface_pbc`, `layouts` and `factories` |
| Pinnacle | H2 | `costs/pinnacle.py`, mirroring `pinnacle.min_qubits` |
| STAR-surface | H1 | `costs/star_surface.py`, with fixed-angle RUS chains through `star_states` |
| STAR-Pinnacle | H2 | `costs/star_pinnacle.py`, mirroring `all_to_all.pinnacle_design` |

It prices two time-evolution algorithms:

- **Trotter:** second-order Strang splitting under snake Jordan–Wigner.
- **Qubitization:** GQSP, with SELECT/PREPARE costs from Babbush et al. 2018 (arXiv:1805.03662).

The package only consumes `capability/`, through a `Workload` contract of rotation layers with explicit angles,
T/Toffoli counts and readouts, and does not modify it. The tests check that each wrapper reproduces the QUOPS designs
of the module it wraps, including the 13,192-qubit surface-code and 1,168-qubit Pinnacle crossover designs.

## Problem

The problem is the one defined in the paper:

- an open L1 × L2 lattice with L1, L2 ≥ 4 and U/J = 4;
- the initial state is the Néel state with a hole at the central site;
- the observables are M_s and n_d at t_k = k Δt, with JΔt = 0.1, up to t_max = max(L)/2J;
- each must be estimated to ε = 0.1 at 95% confidence.

The single-Z terms of the on-site interaction commute with H at fixed particle number and are dropped. A merged Strang
step has R_outer + R_centre + 2 Σ R_middle rotations, and `auto_order` puts the two largest bond groups at the
outer and centre positions.

## Accuracy and fault models (`fh_capability/accuracy.py`)

Shots come from Hoeffding's bound, using the observable ranges (2 for M_s, 1 for n_d). How faulty shots enter the error
budget is a modelling choice:

- `worst` (default): a faulty shot can return anything in the observable's range, so the bias is at most range ×
  P_fail. Only this model certifies the FH definition, given that any fault counts as a failure.
- `rescaled`: ideal output-level mitigation, with shots × 1/(1 − P_fail)². Reported as a sensitivity, because the
  paper keeps mitigation out of scope.
- `quops`: the QUOPS 1/√e rule applied per circuit. That rule belongs to the QUOPS problem definition, not to FH.
- `depolarizing`: a faulty shot is uniformly random, so the bias is range/2 × P_fail.

## Direct execution (`fh_capability/costs/direct.py`)

The module computes no compiled schedule. It uses two lower bounds on fault locations and takes the larger.

- **Gate bound:** 2m preparations and 2m measurements; for each rotation, an Rz and two CNOTs; one location per T
  gate; 13 locations per Toffoli.
- **Depth bound (Trotter):** every qubit is a location in every layer. A mode touched in sequence by K non-commuting
  layers needs at least two CNOT layers per touch, so the locations are at least 2m (2K + 2).

Under `worst`, the bounds exclude every lattice. Under `rescaled` they exclude every lattice except 4×4 with
Trotter: its loss bound is 10.4, and it would need about 13 to fail. A standard Jordan–Wigner compile gives about 17.

## STAR

The paper's STAR model fails at p = 10⁻³ for every lattice under `worst` and `quops`. The longest 4×4 Trotter circuit
has 3,232 rotations and an injection loss of about 1.0. RUS correction rounds, which run at doubled angles, account
for 70–90% of the loss per rotation at |θ| ≲ 0.1. No choice of step size or angle brings it below the threshold.
Compare Akahoshi et al., arXiv:2408.14929, which compiles 2D Hubbard Trotter circuits for STAR at p = 10⁻⁴.

## Running

```bash
# about 2 min with 8 workers (STAR-surface under 'rescaled' about 20 min)
OMP_NUM_THREADS=1 .venv/bin/python scripts/make_fh_curves.py --fault-model worst --workers 8
OMP_NUM_THREADS=1 .venv/bin/python scripts/make_fh_curves.py --fault-model rescaled --workers 8
.venv/bin/python scripts/make_fh_figure.py --in results/fh_curves_worst.json --out figures/fh_comparison
.venv/bin/python scripts/make_fh_figure.py --in results/fh_curves_rescaled.json --out figures/fh_comparison_rescaled
.venv/bin/python -m pytest -q tests/test_fh_*.py
```

Free parameters (`make_fh_curves.py --help`):

| Flag | Meaning | Default |
|---|---|---|
| `--tau` | Trotter step τJ | 0.1 |
| `--eps-trotter` | Trotter error, assumed rather than modelled | 0.02 |
| `--eps-poly` | qubitization polynomial error | 1e-3 |
| `--J`, `--U` | couplings | 1, 4 |
| `--t-max-factor` | t_max multiplier | 1 |
| `--eps` | target accuracy | 0.1 |
| `--fault-model` | how faults enter the accuracy budget | worst |

Every result file records the parameters it was produced with. `scripts/fh_scan_parameters.py` evaluates the smallest
lattice across fault models, values of ε and t_max factors.

## Layout

```
fh_capability/
  problem.py        FHInstance: lattice, initial state, measurement times
  trotter.py        JW Pauli terms, bond groups, merged Strang circuits, angles
  qubitization.py   LCU norm, GQSP degree, walk-step costs, workload
  workload.py       Workload/Circuit contract; QUOPS workload for regression
  accuracy.py       error budget, fault models, shot counts
  runtime.py        parallel copies needed to fit one week
  capability.py     TrotterParams, lattice sweep, C(N)
  statevector.py    small checks used by the tests
  costs/            direct, surface, pinnacle, star_surface, star_pinnacle, common
  provenance.py     Paper / Cited / Assumed / Free tags
tests/test_fh_{trotter,qubitization,costs}.py
scripts/make_fh_curves.py, make_fh_figure.py, fh_scan_parameters.py
results/fh_curves_{worst,rescaled,quops}.json
figures/fh_comparison{,_rescaled}.{pdf,png} and _table.tex
```

## Open items

- Trotter error model: fit the observable error against τ on small lattices and let the optimiser choose τ. At L = 3,
  τ = 0.1 gives about 4e-3, well inside the 0.02 allowance.
- Optimise how ε is split between the Trotter/polynomial error and the shot noise.
- Stronger fault-tolerant baselines: Hamming-weight phasing for Trotter rotations, and newer qubitization constructions.
