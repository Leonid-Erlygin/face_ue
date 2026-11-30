"""Regression tests for the 22-09 request; all arrays are synthetic fixtures."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
from scipy.special import logsumexp
from omegaconf import OmegaConf, open_dict

from evaluation.open_set_methods.mprisk_evidence import risk_from_log_weights, class_log_weights, log_nonspecificity
from experiments.evirisk_suite.operating_point import fit_gallery_at_fpir, point_predictions, galue_temperature
from experiments.evirisk_suite.native_precision import native_risk_score, penalty_partition
from experiments.mprisk_evidence.recheck import actions_at_threshold, reference_log_ratio
from experiments.mprisk_evidence.data import synthetic_pair, native_method, instantiate_config, run_legacy, split_validation
from experiments.mprisk_evidence.risk_model_selection import fit_native_component_weights
from experiments.mprisk_evidence.metrics import Metrics
from experiments.evirisk_suite.protocol import make_plan

ROOT = Path(__file__).resolve().parents[2]


def example(seed=14):
    rng = np.random.default_rng(seed)
    # Nondegenerate high-similarity observations; intentionally not benchmark data.
    c = rng.uniform(.15, .75, size=(120, 5))
    y = np.resize([0, 1, 2, 3, 4, 5], 120)
    return c, y


@pytest.mark.parametrize('kind', ['vMF', 'power'])
@pytest.mark.parametrize('d', [3, 128, 512, 768])
def test_actual_dimension_and_target_count(kind, d):
    c, y = example()
    if d == 3: c = .9 + .09*c  # a feasible MAP boundary for K=5 on S^2
    fit = fit_gallery_at_fpir(c, y, .2, .5, d, kind)
    for temperature in [1., 7., 20.]:
        p = point_predictions(c, fit['gallery_kappa'], .5, d, kind, temperature)
        np.testing.assert_array_equal(p['actions'], actions_at_threshold(c, fit['tau']))
        assert np.count_nonzero(p['actions'][y == 0]) == 4
        assert np.all((p['uncertainty'] >= 0) & (p['uncertainty'] <= 1))
    assert fit['posterior_action_mismatches'] == 0
    assert len(fit['golden_trace']) > 0
    assert fit['achieved_posterior_fpir'] == .2


def test_separate_validation_and_test_concentrations():
    c, y = example()
    test = c * .3 + .6
    v = fit_gallery_at_fpir(c, y, .1, .5, 512, 'vMF')
    t = fit_gallery_at_fpir(test, y, .1, .5, 512, 'vMF')
    assert not np.isclose(v['gallery_kappa'], t['gallery_kappa'])
    assert v['achieved_posterior_fpir'] == t['achieved_posterior_fpir'] == .1
    old = point_predictions(test, v['gallery_kappa'], .5, 512)
    assert np.mean(old['actions'][y == 0] > 0) != .1


def test_known_identity_labels_do_not_select_concentration():
    c, y = example()
    y2 = y.copy(); y2[y2 > 0] = 1
    assert fit_gallery_at_fpir(c, y, .1, .5, 512, 'power') == fit_gallery_at_fpir(c, y2, .1, .5, 512, 'power')


def test_new_fpir_really_changes_galue_not_only_error_labels():
    c, y = example()
    points = [fit_gallery_at_fpir(c, y, f, .5, 512, 'vMF') for f in [.1, .2, .5]]
    assert len(set(p['gallery_kappa'] for p in points)) == 3
    scores = [point_predictions(c, p['gallery_kappa'], .5, 512, temperature=7)['uncertainty'] for p in points]
    assert not np.array_equal(scores[0], scores[-1])


def test_tied_boundary_never_split_using_labels():
    c = np.repeat(np.array([.3, .4, .4, .5, .6])[:, None], 3, axis=1)
    y = np.zeros(5, dtype=int)
    f = fit_gallery_at_fpir(c, y, .6, .5, 128, 'power')
    assert f['actual_acceptances'] == 2 and f['unavoidable_tie_shortfall'] == 1
    assert f['achieved_posterior_fpir'] == .4


def test_label_free_alignment_preserves_excluded_validation_actions():
    c, y = example()
    sub = np.arange(0, len(c), 2)
    r = fit_gallery_at_fpir(c[sub], y[sub], .2, .5, 128, 'vMF', alignment_scores=c.max(1))
    p = point_predictions(c, r['gallery_kappa'], .5, 128)
    np.testing.assert_array_equal(p['actions'], actions_at_threshold(c, r['tau']))


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1., 1.1])
def test_invalid_fpir_rejected(bad):
    c, y = example()
    with pytest.raises(ValueError): fit_gallery_at_fpir(c, y, bad, .5, 128, 'power')


def test_no_unknowns_and_unreachable_brackets_fail_closed():
    c, y = example()
    with pytest.raises(ValueError): fit_gallery_at_fpir(c, np.ones(len(c)), .1, .5, 512, 'power')
    with pytest.raises(ValueError, match='no high-branch'):
        fit_gallery_at_fpir(c, y, .1, .5, 512, 'power', kappa_low=1e-6, kappa_high=1e-4)


def test_point_uncertainty_equals_declared_formula():
    c, y = example(); k = 80.; T = 7.
    z = class_log_weights(reference_log_ratio(c, k, 128, 'power'), .5) / T
    lp = z - logsumexp(z, axis=1, keepdims=True)
    out = point_predictions(c, k, .5, 128, 'power', T)
    np.testing.assert_allclose(out['uncertainty'], 1 - np.exp(lp).max(1), atol=1e-15)


def test_configured_temperature_is_used_for_galue_only():
    cfg = OmegaConf.load(ROOT/'configs/uncertainty_benchmark/mprisk_core_bio_complete.yaml')
    assert galue_temperature(cfg, 'IJBC')[0] == 7.
    assert galue_temperature(cfg, 'whale')[0] == 20.
    assert native_method(cfg, 'MPRisk raw').predict_T == 20
    assert native_method(cfg, 'HolUE').predict_T == 20


@pytest.mark.parametrize('weights', [[1, 1, 1], [1, .3, .4, 1], [0, 0, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1]])
def test_precise_mprisk_is_same_weighted_sum(weights):
    rng = np.random.default_rng(19)
    z = rng.normal(size=(80, 5)) * 3
    a = np.resize(np.arange(5), 80)
    q = risk_from_log_weights(z, a)
    ln = -rng.uniform(0, 50, 80)
    parts = np.column_stack((q['r_fa'], q['r_id'], q['r_fr'], (a == 0) * q['p0'] * np.exp(ln)))
    raw = parts[:, :len(weights)] @ weights
    precise = native_risk_score(q['log_event_probabilities'], a, ln, weights)
    # The order of strict, numerically separated pairs is identical.
    for i in range(len(a)):
        for j in range(i):
            if abs(raw[i] - raw[j]) > 1e-14:
                assert np.sign(raw[i] - raw[j]) == np.sign(precise[i] - precise[j])


def test_underflow_does_not_flatten_mprisk_rejection_ranking():
    z = np.array([[0., -800., -900.], [0., -900., -1000.], [0., -1000., -1100.]])
    a = np.zeros(3, dtype=int); q = risk_from_log_weights(z, a)
    assert np.all(q['r_fr'] == 0)  # reproducible bug trigger for raw float64 sums
    u = native_risk_score(q['log_event_probabilities'], a, np.full(3, -2000.), [1., 1., 1., 1.])
    assert u[0] > u[1] > u[2]


def test_ns_is_not_added_as_an_extra_error_probability():
    z = np.array([[0., 1., -2.], [1., 2., -1.]])
    a = np.array([0, 1]); q = risk_from_log_weights(z, a); ln = np.array([0., -2.])
    split = penalty_partition(q['log_event_probabilities'], a, ln)
    np.testing.assert_allclose(np.exp(split).sum(1), 1., atol=1e-15)
    assert np.isneginf(split[0, 0]) and np.isneginf(split[1, 4])
    # Three ordinary event masses are unchanged.
    np.testing.assert_array_equal(split[:, 1:4], q['log_event_probabilities'][:, 1:4])


def test_zero_ns_preserves_exact_core_scorer():
    c, _ = example(); q = risk_from_log_weights(c, np.resize(np.arange(5), len(c)))
    a = np.resize(np.arange(5), len(c)); ln = np.full(len(c), -1000.)
    np.testing.assert_array_equal(native_risk_score(q['log_event_probabilities'], a, ln, [1., 2., 3.]),
                                  native_risk_score(q['log_event_probabilities'], a, ln, [1., 2., 3., 0.]))


def test_nested_four_term_tuning_cannot_lose_exact_three_term_candidate():
    rng = np.random.default_rng(59); z = rng.normal(size=(120, 5))*4
    a = np.resize(np.arange(5), 120); y = rng.integers(0, 5, 120)
    p = risk_from_log_weights(z, a); e = p['log_event_probabilities']; ln = -rng.uniform(0, 50, 120)
    x = np.column_stack((p['r_fa'], p['r_id'], p['r_fr']))
    three = fit_native_component_weights(x, a, y, 4, 7, log_events=e, log_nonspecificity=ln)
    four = fit_native_component_weights(np.column_stack((x, (a == 0)*p['p0']*np.exp(ln))), a, y, 4, 7,
                                       include=[three['raw_weights']+[0]], log_events=e, log_nonspecificity=ln)
    assert four['validation_prr'] >= three['validation_prr'] - 1e-12


@pytest.mark.parametrize('kind', ['power', 'vMF'])
def test_real_native_m0_adapter_matches_fpirs_and_components(kind):
    v, _ = synthetic_pair(23, 180, d=3)
    core = OmegaConf.load(ROOT/'configs/uncertainty_benchmark/mprisk_core_bio_complete.yaml')
    for m in core.open_set_identification_methods:
        if m.pretty_name in ('MPRisk raw', 'HolUE'):
            m.recognition_method.gallery_prior = kind
            with open_dict(m.recognition_method):
                m.recognition_method.kappa_input_scale = .3
    c = v.mu @ v.gallery.T
    fit = fit_gallery_at_fpir(c, v.targets, .1, .5, v.d, kind)
    a = actions_at_threshold(c, fit['tau'])
    old = np.geterr()
    try:
        output = run_legacy(core, v, .1, gallery_kappa=fit['gallery_kappa'], actions_override=a, cosines=c)
    finally:
        np.seterr(**old)
    assert output['native_parity']['action_disagreements'] == 0
    assert output['native_parity']['max_p0_error'] < 1e-10
    np.testing.assert_allclose(output['log_nonspecificity'], log_nonspecificity(.3*v.kappa, v.d))
    assert output['temperature'] == 20
