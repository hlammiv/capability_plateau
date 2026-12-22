import pytest
import numpy as np

from capability import surface_pbc
from capability.config import BASELINE, HARDWARE, WEEK_SECONDS

from fh_capability import accuracy
from fh_capability.costs import direct, surface
from fh_capability.problem import FHInstance
from fh_capability.runtime import min_copies, wall_seconds
from fh_capability.workload import quops_workload, trotter_workload


@pytest.mark.parametrize('w,ensemble', [(12, 'deep'), (8, 'shallow'), (40, 'deep'), (200, 'shallow')])
def test_surface_wrapper_reproduces_repo_quops(w, ensemble):
    hw = HARDWARE['H1']
    ref = surface_pbc.min_qubits(w, ensemble, hw, BASELINE)
    ours = surface.min_qubits(quops_workload(w, ensemble), hw, BASELINE, criterion='quops')
    assert ours['qubits'] == ref['qubits']
    assert (ours['distance'], ours['factory'], ours['factories'], ours['T_per_rotation']) == \
        (ref['distance'], ref['factory'], ref['factories'], ref['T_per_rotation'])


def test_paper_surface_crossover_design():
    """Paper Sec. 4.1: one cultivation factory, d = 13, s = 12^3 at N = 13,192."""
    row = surface.min_qubits(quops_workload(12, 'deep'), HARDWARE['H1'], BASELINE, criterion='quops')
    assert (row['qubits'], row['distance'], row['factory'], row['factories']) == (13192, 13, 'cultivation', 1)


def test_shots_hoeffding():
    # width 2, eps_stat 0.1, 95%: 4 ln 40 / 0.02 = 737.8 -> 738
    assert accuracy.shots_for(2, 0.1) == 738
    assert accuracy.shots_required(0., 0., 0.) == 738
    worst = accuracy.Budget(fault_model='worst')
    assert accuracy.shots_required(0.06, 0., 0., worst) == float('inf')     # M_s bias 0.12 > 0.1
    rescaled = accuracy.Budget(fault_model='rescaled')
    assert accuracy.shots_required(0.06, 0., 0., rescaled) == 835          # 737.8 / 0.94^2, rounded up
    assert accuracy.Budget().fault_model == 'worst'                          # default
    # quops: pass iff -ln(1-P) + R eps^2 <= 1/2, no bias; P = 0.39 passes, 0.40 does not
    quops = accuracy.Budget(fault_model='quops')
    assert accuracy.shots_required(0.39, 0., 0., quops) == 738
    assert accuracy.shots_required(0.40, 0., 0., quops) == float('inf')
    assert accuracy.shots_required(0.2, 0.3, 0., quops) == float('inf')    # 0.223 + 0.3 > 0.5


def test_min_copies():
    secs, shots = [WEEK_SECONDS/100, WEEK_SECONDS/50], [150, 30]
    c = min_copies(secs, shots)
    assert wall_seconds(secs, shots, c) <= WEEK_SECONDS < wall_seconds(secs, shots, c - 1)
    assert min_copies([2*WEEK_SECONDS], [1]) is None


def test_direct_fails_from_prep_and_readout_alone():
    wl = trotter_workload(FHInstance(4, 4), 0.1, 0.)
    assert 2*wl.n_logical*2 == 128
    assert not direct.evaluate(wl, HARDWARE['H2'], accuracy.Budget(fault_model='worst'))['passes']


def test_fh_surface_design_meets_budget():
    wl = trotter_workload(FHInstance(4, 4), 0.1, 0.02)
    row = surface.min_qubits(wl, HARDWARE['H1'], BASELINE)
    for c in row['circuits']:
        assert c['seconds'] <= WEEK_SECONDS
        for w in accuracy.OBSERVABLE_WIDTHS.values():
            p_fail = -np.expm1(-c['loss'])                                 # worst-case bias (default)
            eps_stat = 0.1 - 0.02 - w*p_fail - w*np.sqrt(c['i_syn'])
            assert eps_stat > 0
            assert w*w*np.log(2/0.05)/(2*eps_stat**2) <= c['shots']       # unrounded Hoeffding
    assert wall_seconds([c['seconds'] for c in row['circuits']], [c['shots'] for c in row['circuits']],
                        row['copies']) <= WEEK_SECONDS


@pytest.mark.parametrize('w,ensemble', [(12, 'deep'), (12, 'shallow'), (60, 'deep'), (400, 'shallow')])
def test_pinnacle_wrapper_reproduces_repo_quops(w, ensemble):
    from capability import pinnacle as P
    from fh_capability.costs import pinnacle as fp
    hw = HARDWARE['H2']
    ref = P.min_qubits(w, ensemble, hw, fp.PINNACLE_CH)
    ours = fp.min_qubits(quops_workload(w, ensemble), hw, criterion='quops')
    assert ours['qubits'] == ref['qubits']
    assert (ours['distance'], ours['factory'], ours['factories'], ours['T_per_rotation']) == \
        (ref['distance'], ref['factory'], ref['factories'], ref['T_per_rotation'])


def test_paper_pinnacle_crossover_design():
    """Paper Sec. 4.1: one [[126,12,10]] block, fold-transversal cultivation via d_ad = 11, s = 12^3 at N = 1,168."""
    from fh_capability.costs import pinnacle as fp
    row = fp.min_qubits(quops_workload(12, 'deep'), HARDWARE['H2'], criterion='quops')
    assert (row['qubits'], row['code_n'], row['blocks']) == (1168, 126, 1)
    assert 'fold-transversal cultivation, adapter d_a=11' in row['factory']


@pytest.mark.parametrize('w,ensemble', [(34, 'shallow'), (10, 'deep'), (12, 'deep')])
def test_star_pinnacle_wrapper_reproduces_repo_quops(w, ensemble):
    """Includes the paper's STAR-Pinnacle plateau design: s = 34^2 at N = 3,011."""
    from capability import all_to_all
    from fh_capability.costs import star_pinnacle
    hw = HARDWARE['H2']
    ref = all_to_all.min_qubits(w, ensemble, hw)
    ours = star_pinnacle.min_qubits(quops_workload(w, ensemble), hw, criterion='quops')
    assert (ref is None) == (ours is None)
    if ref:
        assert (ours['qubits'], ours['distance'], ours['groups'], ours['surface_distance']) == \
            (ref['qubits'], ref['distance'], ref['groups'], ref['handoff_distance'])


@pytest.mark.slow
@pytest.mark.parametrize('w,ensemble', [(10, 'deep'), (12, 'deep')])
def test_star_surface_wrapper_reproduces_repo_quops(w, ensemble):
    from capability import star
    from capability.config import STAR_BASELINE
    from fh_capability.costs import star_surface
    hw = HARDWARE['H1']
    ref = star.min_qubits(w, ensemble, hw, BASELINE, STAR_BASELINE)
    ours = star_surface.min_qubits(quops_workload(w, ensemble), hw, criterion='quops', stations=list(range(1, w + 1)))
    assert (ref is None) == (ours is None)
    if ref:
        assert (ours['qubits'], ours['distance'], ours['groups'], ours['stations']) == \
            (ref['qubits'], ref['distance'], ref['groups'], ref['stations'])


def test_direct_depth_bound():
    # longest 4x4 circuit: 20 steps; a bulk site is touched 8 times per merged step (+1 for the extra outer half)
    wl = trotter_workload(FHInstance(4, 4), 0.1, 0.02)
    locs, depth = direct.location_lower_bound(wl, wl.circuits[-1])
    assert (locs, depth) == (10368, 324)
    assert direct.gate_lower_bound(wl, wl.circuits[-1]) == 9760
    # rescaled: the bound leaves 4x4 open but rules out 4x5 (shots grow as e^{2L}, L >= 16)
    rescaled = accuracy.Budget(fault_model='rescaled')
    assert direct.evaluate(wl, HARDWARE['H1'], rescaled)['passes']
    wl45 = trotter_workload(FHInstance(4, 5), 0.1, 0.02)
    assert not direct.evaluate(wl45, HARDWARE['H1'], rescaled)['passes']


def test_direct_counts_qubitization_t_gates():
    from fh_capability.qubitization import qubitization_workload
    wl = qubitization_workload(FHInstance(4, 4))
    c = wl.circuits[0]
    assert c.t_gates > 0
    assert direct.gate_lower_bound(wl, c) >= c.t_gates + 2*wl.n_logical
    assert not direct.evaluate(wl, HARDWARE['H1'], accuracy.Budget(fault_model='rescaled'))['passes']
