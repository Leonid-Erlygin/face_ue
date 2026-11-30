"""Split-local FPIR calibration for point GalUE and the M=0 native baselines.

Unknown membership sets a benchmark operating point, NOT PRR/model quality.
Golden section uses the repository routine. A deterministic boundary refinement
then removes ambiguity on its step-function plateaus. No known identity, error
label, PRR or recognition accuracy participates in concentration selection.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from utils.golden_section import golden_selection_search
from evaluation.open_set_methods.mprisk_evidence import class_log_weights


def fit_gallery_at_fpir(c, targets, far, beta, d, kind, *,
                        alignment_scores=None, kappa_low=1e-6, kappa_high=1e8):
    from experiments.mprisk_evidence.recheck import empirical_threshold, reference_log_ratio
    c = np.asarray(c, dtype=np.float64)
    y = np.asarray(targets)
    if c.ndim != 2 or not len(c) or c.shape[1] < 1 or y.shape != (len(c),):
        raise ValueError('Expected aligned N x K cosines and N targets')
    if np.any(~np.isfinite(c)) or np.any(abs(c) > 1 + 1e-7):
        raise ValueError('Nonfinite/out-of-range cosines in FPIR calibration')
    if not (0 < beta < 1 and 0 < kappa_low < kappa_high):
        raise ValueError('Invalid prior or concentration bracket')
    if int(d) != d or d < 2 or kind not in ('power', 'vMF'):
        raise ValueError('Invalid dimension or density')
    scores = c.max(axis=1)
    unknown = scores[y == 0]
    tau, report = empirical_threshold(unknown, far)
    aligned = scores if alignment_scores is None else np.asarray(alignment_scores, dtype=float).reshape(-1)
    if not len(aligned) or np.any(~np.isfinite(aligned)) or np.any(abs(aligned) > 1 + 1e-7):
        raise ValueError('Invalid label-free alignment scores')
    # Include fitting covariates as well; no excluded labels are consulted.
    aligned = np.concatenate((scores, aligned))
    below, above = aligned[aligned < tau], aligned[aligned >= tau]
    if len(below) and len(above):
        boundary = float(below.max() + (above.min() - below.max()) / 2)
    elif len(below):
        boundary = float(below.max() + 1e-9)
    else:
        boundary = float(above.min() - 1e-9)
    if not -1 + 1e-9 < boundary < 1 - 1e-9:
        raise ValueError('No representable interior posterior boundary; inspect tied/extreme scores')
    if not np.array_equal(aligned >= boundary, aligned >= tau):
        raise ValueError('No floating-point gap preserving the common recognizer decisions')
    offset = float(np.log((1 - beta) / (beta * c.shape[1])))
    def margin(k):
        return float(reference_log_ratio(boundary, k, d, kind) + offset)
    def fpir(k):
        return float(np.mean(reference_log_ratio(unknown, k, d, kind) + offset >= 0))
    # The margin is not globally monotone in kappa. Use the high-kappa root,
    # consistently with the old largest-root rule, not a PRR-selected branch.
    grid = np.geomspace(kappa_low, kappa_high, 512)
    values = np.array([margin(k) for k in grid])
    crossings = np.flatnonzero((values[:-1] >= 0) & (values[1:] <= 0))
    if not len(crossings):
        raise ValueError(f'FPIR={far:g}: no high-branch {kind} concentration in '
                         f'[{kappa_low:g}, {kappa_high:g}] for boundary={boundary:.9g}; '
                         'refusing to report an approximate model as FPIR-matched')
    j = int(crossings[-1]); lo, hi = float(grid[j]), float(grid[j + 1])
    trace = []
    def objective(k):
        achieved = fpir(k)
        trace.append(dict(kappa=float(k), achieved_fpir=achieved))
        return -abs(achieved - float(far))
    golden = float(golden_selection_search(hi, lo, 1e-6, 100, objective))
    # A whole plateau can have the requested count but a different boundary on
    # known probes. Refine to the middle of the common decision gap. This is a
    # numerical root solve, NOT optimization on test recognition errors.
    k = float(brentq(margin, lo, hi, xtol=1e-11, rtol=1e-14))
    native_accept = reference_log_ratio(aligned, k, d, kind) + offset >= 0
    mismatch = int(np.count_nonzero(native_accept != (aligned >= tau)))
    achieved = fpir(k)
    count = int(np.count_nonzero(reference_log_ratio(unknown, k, d, kind) + offset >= 0))
    if mismatch or count != report['actual_acceptances']:
        raise FloatingPointError('FPIR/posterior-boundary audit failed after concentration matching')
    report.update(gallery_kappa=k, density=kind, dimension=int(d), gallery_size=int(c.shape[1]),
        beta=float(beta), posterior_boundary=boundary, exact_kappa_root_found=True,
        matching_roots=[k], matching_log_margin=margin(k), matching_bracket=[kappa_low, kappa_high],
        root_selection='largest exact root on the high-concentration branch; independent of PRR',
        golden_kappa=golden, golden_achieved_fpir=fpir(golden), golden_trace=trace,
        search='repository golden-section FPIR objective + deterministic boundary root refinement',
        achieved_posterior_fpir=achieved, posterior_action_mismatches=mismatch,
        actions_source='shared empirical cosine threshold', probability_baseline_approximation=False,
        uses_known_identity_labels=False, uses_recognition_errors=False, uses_prr=False,
        alignment_uses_labels=False, refinement='interior score gap; all supplied actions preserved')
    return report


def point_predictions(c, gallery_kappa, beta, d, kind='vMF', temperature=1., batch=128):
    """Actual-dimension point posterior; positive T leaves its MAP decision unchanged."""
    from experiments.mprisk_evidence.recheck import reference_log_ratio
    c = np.asarray(c, dtype=float)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('GalUE temperature must be positive and finite')
    if c.ndim != 2 or not len(c) or batch < 1:
        raise ValueError('Expected nonempty N x K cosines and positive batch size')
    scores, actions, odds = [], [], []
    for lo in range(0, len(c), batch):
        z = class_log_weights(reference_log_ratio(c[lo:lo+batch], gallery_kappa, d, kind), beta) / temperature
        a = z.argmax(axis=1)
        chosen = z[np.arange(len(z)), a]
        wrong = z.copy(); wrong[np.arange(len(z)), a] = -np.inf
        log_odds = logsumexp(wrong, axis=1) - chosen
        # Stable form of 1-max posterior; the logit is also retained for audit.
        scores.append(np.exp(-np.logaddexp(0., -log_odds)))
        odds.append(log_odds); actions.append(a)
    return dict(uncertainty=np.concatenate(scores), actions=np.concatenate(actions),
                uncertainty_log_odds=np.concatenate(odds))


def galue_temperature(core, dataset):
    """Same priority as mprisk_core_experiments.build_method_instance, GalUE ONLY."""
    if core is None:
        return 1., 'synthetic fixture'
    if 'dataset_name_to_T_scale' in core and dataset in core.dataset_name_to_T_scale:
        value, source = core.dataset_name_to_T_scale[dataset], 'dataset_name_to_T_scale'
    else:
        from experiments.mprisk_evidence.data import native_method
        value, source = native_method(core, 'GalUE').get('predict_T'), 'GalUE.predict_T'
    if value is None or not np.isfinite(float(value)) or float(value) <= 0:
        raise ValueError('Missing/invalid GalUE temperature for ' + str(dataset))
    return float(value), source
