"""Configured MSP/entropy temperatures, fitted on validation selection only.

The source SimilarityBasedPrediction.setup calibrates the uncertainty-function
T by error AUROC using a ternary search.  The v14 suite skipped that operation
when replacing the native method with simple_features(..., T=1).  This adapter
restores the source objective/search, but retains the suite's explicit selection
indices and fixed actions. No test targets are accepted by the fitting API.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from experiments.mprisk_evidence.study import simple_features


def temperature_score(cosines, tau, temperature, method='MSP', batch=128):
    """Source augmented logits [cosines, tau], in bounded-memory batches."""
    c = np.asarray(cosines, dtype=float)
    if c.ndim != 2 or not len(c) or not c.shape[1]:
        raise ValueError('Expected a nonempty N by K cosine matrix')
    if method not in ('MSP', 'Entropy'):
        raise ValueError('Only MSP and Entropy have this temperature convention')
    if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(tau):
        raise ValueError('Temperature must be positive finite and tau finite')
    if batch < 1 or not np.all(np.isfinite(c)):
        raise ValueError('Nonfinite cosines or invalid batch size')
    output = []
    for lo in range(0, len(c), batch):
        z = np.column_stack((c[lo:lo+batch], np.full(min(batch, len(c)-lo), tau)))
        z /= temperature
        z -= logsumexp(z, axis=1, keepdims=True)
        with np.errstate(under='ignore'):
            p = np.exp(z)
            score = 1-p.max(axis=1) if method == 'MSP' else -(p*z).sum(axis=1)
        if not np.all(np.isfinite(score)):
            raise FloatingPointError('Nonfinite temperature-scaled score')
        output.append(score)
    return np.concatenate(output)


def fit_source_temperature(cosines, tau, actions, targets, method='MSP',
                           initial_temperature=1., lower=.001, upper=50.,
                           max_iter=500, tolerance=.001):
    """Same error-AUROC / ternary rule as the supplied native source.

    Unlike the native dataset loader, this function receives only the caller's
    permitted validation rows. It cannot fit on test, audit, or held-out labels.
    A one-class error target is explicitly unidentifiable, so its configured
    initial T is retained rather than reporting an arbitrary optimum.
    """
    c = np.asarray(cosines, dtype=float)
    a, y = np.asarray(actions), np.asarray(targets)
    if c.ndim != 2 or a.shape != (len(c),) or y.shape != a.shape or len(c) < 2:
        raise ValueError('Need aligned validation cosines, actions and targets')
    if not np.isfinite(lower+upper+tolerance) or not 0 < lower < upper or tolerance <= 0 or max_iter < 1:
        raise ValueError('Invalid temperature search bounds')
    temperature_score(c[:1], tau, initial_temperature, method)
    if not np.all(np.isfinite(c)) or np.any(a < 0) or np.any(y < 0):
        raise ValueError('Invalid selection arrays')
    errors = a != y
    report = dict(method=method, initial_temperature=float(initial_temperature),
                  objective='validation-select error AUROC',
                  algorithm='source ternary search', lower=float(lower), upper=float(upper),
                  tolerance=float(tolerance), max_iter=int(max_iter), n=int(len(a)),
                  n_errors=int(errors.sum()), n_correct=int((~errors).sum()),
                  uses_test_labels=False)
    if np.unique(errors).size < 2:
        return dict(report, temperature=float(initial_temperature), identifiable=False,
                    selection_auroc=None, iterations=0,
                    note='Only one error-indicator value on selection: retained configured T')
    def objective(t):
        return float(roc_auc_score(errors, temperature_score(c, tau, t, method)))
    left, right = float(lower), float(upper)
    steps = 0
    for _ in range(max_iter):
        if right-left < tolerance:
            break
        m1, m2 = left+(right-left)/3, right-(right-left)/3
        if objective(m1) < objective(m2):
            left = m1
        else:
            right = m2
        steps += 1
    t = (left+right)/2
    return dict(report, temperature=t, selection_auroc=objective(t),
                identifiable=True, iterations=steps,
                note='Source search reproduced; no guarantee of global optimality for stepped AUROC')


def configured_simple_features(core, validation_cosines, test_cosines,
                               validation_kappa, test_kappa, validation_tau, test_tau,
                               validation_actions, validation_targets, select_indices,
                               beta=.5, d=512):
    """Fit once per FPIR on select; transport T unchanged to audit/test.

    Ordinary Margin, SCF and AccScr remain unchanged. An absent Entropy source
    entry remains the pre-existing T=1 diagnostic. Raw T=1 controls are separate
    score names and are not candidate features for the suite's fusion models.
    """
    cv, ct = np.asarray(validation_cosines), np.asarray(test_cosines)
    av, yv = np.asarray(validation_actions), np.asarray(validation_targets)
    ix = np.asarray(select_indices, dtype=int)
    if ix.ndim != 1 or len(ix) < 2 or len(np.unique(ix)) != len(ix):
        raise ValueError('Need at least two unique selection rows')
    if np.any(ix < 0) or np.any(ix >= len(cv)) or av.shape != (len(cv),) or yv.shape != av.shape:
        raise ValueError('Selection rows or labels misaligned')
    bv = simple_features(cv, validation_kappa, validation_tau, beta=beta, d=d)
    bt = simple_features(ct, test_kappa, test_tau, beta=beta, d=d)
    specs = {} if core is None else {
        str(m['pretty_name']): m['recognition_method']
        for m in core['open_set_identification_methods']
    }
    report = dict(training_indices=ix.tolist(), fitting_split='validation-select',
                  temperature_transport='same fitted T on validation audit and test',
                  validation_tau=float(validation_tau), test_tau=float(test_tau), methods=[])
    for method in ('MSP', 'Entropy'):
        cfg = specs.get(method, {})
        uc = cfg.get('uncertainty_function', {})
        initial = float(uc.get('T', 1.))
        train = bool(cfg.get('calibration_set', False))
        if train:
            fit = fit_source_temperature(cv[ix], validation_tau, av[ix], yv[ix], method, initial)
        else:
            fit = dict(method=method, temperature=initial, initial_temperature=initial,
                       identifiable=False, objective='configured fixed temperature',
                       selection_auroc=None, n=len(ix), n_errors=int((av[ix] != yv[ix]).sum()),
                       uses_test_labels=False,
                       note='No configured temperature calibration for this method')
        fit['calibration_requested'] = train
        report['methods'].append(fit)
        t = fit['temperature']
        if t != 1.:
            bv[method+' T=1 control'] = bv[method].copy()
            bt[method+' T=1 control'] = bt[method].copy()
        bv[method] = temperature_score(cv, validation_tau, t, method)
        bt[method] = temperature_score(ct, test_tau, t, method)
    return bv, bt, report
