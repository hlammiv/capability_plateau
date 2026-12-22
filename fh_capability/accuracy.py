"""Accuracy criterion for the Fermi-Hubbard problem: an error budget per observable.

For each observable O (per-shot estimator range of width w_O) and each measurement time t_k,
    eps_alg + w_O * P_fail + w_O * sqrt(I_syn) + eps_stat,O <= eps,
where
  eps_alg   Trotter (or polynomial) error, supplied by the workload;
  P_fail    probability of at least one stochastic logical fault in the circuit: a faulty shot returns some
            value inside the estimator range, so the bias is at most w_O * P_fail;
  I_syn     synthesis infidelity, R eps_syn^2 (incoherent accumulation, paper Sec. 2 "Rotation synthesis";
            the same charge the QUOPS criterion uses). For a pure state, |d<O>| <= w_O * trace distance
            <= w_O * sqrt(1 - F);
  eps_stat  half-width of the confidence interval of the sample mean, which sets the shots.

Shots follow from Hoeffding's inequality by default (no variance assumption), or from the normal
approximation with the worst-case variance w^2/4 ('clt'). Both observables are read from the same Z-basis
shots, so a circuit needs the larger of the two shot counts.

Default (fault_model='worst', decision 2026-12-21): the paper's FH definition (eps at 95% confidence) with any
fault treated as a failure (Sec. 3, Eq. no-fault-probability). A faulty shot may return anything in the observable
range, so the only bias that certifies eps without assumptions is w * P_fail. 'rescaled' (ideal output-level
mitigation) is the headline sensitivity; 'quops' (the QUOPS 1/sqrt(e) rule) and 'depolarizing' are further ones.
"""
from dataclasses import dataclass
from math import log

import numpy as np

from scipy.stats import norm

from .provenance import Assumed

# Per-shot estimator ranges. M_s = (1/m) sum_i eta_i (n_iu - n_id) lies in [-1, 1]; n_d = (1/m) sum_i n_iu n_id
# lies in [0, 1].
OBSERVABLE_WIDTHS = {'M_s': 2.0, 'n_d': 1.0}

SHOT_BOUND = Assumed('hoeffding', "no variance assumption; 'clt' uses the worst-case variance w^2/4")


QUOPS_THRESHOLD = 0.5      # paper Eq. (quops-success): mean no-fault probability x exp(-R eps_syn^2) >= exp(-1/2)

FAULT_MODELS = {
    'quops': "the paper's QUOPS rule, applied to every circuit and every approach: loss + R eps_syn^2 <= 1/2; "
             "no output mitigation, no separate fault or synthesis bias; shots from eps - eps_alg",
    'worst': "a faulty shot returns any value in the estimator range: bias <= w P_fail",
    'depolarizing': "a faulty shot returns the maximally mixed value: bias <= (w/2) P_fail",
    'rescaled': "global depolarizing with known P_fail divided out: no bias, range (and shots) scaled by "
                "1/(1-P_fail)^2. This is error mitigation, which the paper's direct model excludes",
}


@dataclass(frozen=True)
class Budget:
    eps: float = 0.1
    confidence: float = 0.95
    shot_bound: str = 'hoeffding'
    widths: tuple = tuple(OBSERVABLE_WIDTHS.values())
    fault_model: str = 'worst'      # certifies the FH definition (decision 2026-12-21); others are sensitivities

    def __post_init__(self):
        if self.fault_model not in FAULT_MODELS:
            raise ValueError(self.fault_model)


def _fault_bias(w, p_fail, model):
    return {'worst': w, 'depolarizing': w/2, 'rescaled': 0., 'quops': 0.}[model]*p_fail


def eps_stat(w, p_fail, i_syn, eps_alg, budget):
    if budget.fault_model == 'quops':            # synthesis enters only through the QUOPS threshold
        return budget.eps - eps_alg + 0*np.asarray(p_fail, float)
    return budget.eps - eps_alg - _fault_bias(w, p_fail, budget.fault_model) - w*np.sqrt(np.maximum(i_syn, 0.))


def quops_loss(p_fail, i_syn):
    with np.errstate(divide='ignore'):
        return -np.log1p(-np.asarray(p_fail, float)) + np.asarray(i_syn, float)


def shots_array(p_fail, i_syn, eps_alg, budget):
    """Vectorized shots per circuit (inf where the bias terms alone exceed the budget)."""
    p_fail = np.asarray(p_fail, float)
    shots = np.zeros(np.broadcast(p_fail, i_syn).shape)
    ok = np.ones(shots.shape, bool)
    if budget.fault_model == 'quops':
        ok &= quops_loss(p_fail, i_syn) <= QUOPS_THRESHOLD
    alpha = 1 - budget.confidence
    for w in budget.widths:
        e = eps_stat(w, p_fail, i_syn, eps_alg, budget)
        ok &= e > 0
        e = np.maximum(e, 1e-150)
        with np.errstate(divide='ignore', over='ignore'):
            if budget.shot_bound == 'hoeffding':
                n = w*w*log(2/alpha)/(2*e*e)
            elif budget.shot_bound == 'clt':
                n = (norm.ppf(1 - alpha/2)*w/2/e)**2
            else:
                raise ValueError(budget.shot_bound)
        if budget.fault_model == 'rescaled':
            with np.errstate(divide='ignore', over='ignore'):
                n = n/np.maximum(1 - p_fail, 0.)**2
        shots = np.maximum(shots, np.ceil(np.minimum(n, 1e300)))
    return np.where(ok & np.isfinite(shots) & (shots < 1e300), shots, np.inf)


def shots_for(width, eps_stat_value, confidence=0.95, bound='hoeffding'):
    return float(shots_array(0., 0., 0., Budget(eps=eps_stat_value, confidence=confidence, shot_bound=bound,
                                                 widths=(width,))))


def shots_required(p_fail, i_syn, eps_alg, budget: Budget = Budget()):
    """Shots per circuit so that every observable meets the budget; inf if the bias terms alone exceed it."""
    s = float(shots_array(p_fail, i_syn, eps_alg, budget))
    return int(s) if np.isfinite(s) else float('inf')


def max_bias_fraction(p_fail, i_syn, eps_alg, budget: Budget = Budget()):
    """Largest fraction of eps consumed by the bias terms over the observables (feasible iff < 1).
    Under 'quops' this is the larger of eps_alg/eps and (loss + R eps^2)/threshold."""
    if budget.fault_model == 'quops':
        return max(eps_alg/budget.eps, float(quops_loss(p_fail, i_syn))/QUOPS_THRESHOLD)
    return max(float((budget.eps - eps_stat(w, p_fail, i_syn, eps_alg, budget))/budget.eps)
               for w in budget.widths)


def quops_passes(log_loss, i_syn, threshold=0.5):
    return log_loss + i_syn <= threshold
