"""Stable ordering of the SAME three/four-component MPRisk weighted sum.

NS is a penalty for a true rejection, not a fourth recognition-error event.
The algebraic split below only represents its expectation without subtracting
nearly-one probabilities. It neither introduces a new physical error nor changes
FA/FI/FR definitions. Numeric scores returned by precise_cost_score are ordinal;
never feed these batch-dependent ranks into a calibrator or fusion network.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from experiments.evirisk_precision import precise_cost_score


def penalty_partition(log_events, actions, log_ns):
    e = np.asarray(log_events, dtype=float)
    a = np.asarray(actions)
    ln = np.asarray(log_ns, dtype=float)
    if e.ndim != 2 or e.shape[1] != 4 or a.shape != (len(e),) or ln.shape != (len(e),):
        raise ValueError('Expected N x 4 event logs, N actions and N log nonspecificities')
    if np.any(np.isnan(e)) or np.any(e == np.inf) or np.any(np.isnan(ln)) or np.any(ln > 0):
        raise ValueError('Invalid event logs or nonspecificity outside [0, 1]')
    if np.max(abs(logsumexp(e, axis=1))) > 1e-7:
        raise ValueError('Event probabilities are not normalized')
    out = np.column_stack((e.copy(), np.full(len(e), -np.inf)))
    rejected = a == 0
    if np.any(np.isfinite(e[rejected, 1:3])) or np.any(np.isfinite(e[~rejected, 3])):
        raise ValueError('Error-event gates do not match fixed recognizer actions')
    # Split the correct-rejection mass into N and (1-N) fractions. Their costs
    # are lambda_NS and zero. The sum is still lambda_FR*(1-p0)+lambda_NS*p0*N.
    out[rejected, 4] = e[rejected, 0] + ln[rejected]
    with np.errstate(divide='ignore', under='ignore'):
        out[rejected, 0] = e[rejected, 0] + np.log(-np.expm1(ln[rejected]))
    return out


def native_risk_score(log_events, actions, log_ns, weights, return_audit=False):
    w = np.asarray(weights, dtype=float)
    if w.shape not in ((3,), (4,)):
        raise ValueError('MPRisk requires three or four weights')
    # Preserve the EXACT nested three-component scorer when lambda_NS=0.
    e = np.asarray(log_events, dtype=float)
    if len(w) == 3 or w[3] == 0:
        return precise_cost_score(e, w[:3], return_audit)
    return precise_cost_score(penalty_partition(e, actions, log_ns), w, return_audit)
