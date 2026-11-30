"""Actual native adapters/calibrator on GENERATED native-format arrays.

IJBC is only a config key exercising source settings; NOT benchmark observations.
All outputs live in pytest tmp_path and must never be reported as IJB-C results.
"""
from pathlib import Path
import json, os, runpy, subprocess, sys
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from experiments.mprisk_evidence.data import synthetic_pair
from experiments.evirisk_suite.protocol import make_plan

ROOT = Path(__file__).resolve().parents[2]


def test_explicit_fpir_subset_is_in_frozen_plan(tmp_path):
    helpers = runpy.run_path(str(ROOT/'tests/mprisk_evidence/test_full_suite.py'))
    jobs = make_plan(helpers['args'](tmp_path, datasets=['IJBC', 'IJBB'], fpirs=[.1]))
    assert len(jobs) == 2
    assert all(j['fpirs'] == [.1] for j in jobs)


def test_full_cli_native_adapters_and_supplementary_on_generated_data(tmp_path):
    helpers = runpy.run_path(str(ROOT/'tests/mprisk_evidence/test_full_suite.py'))
    val, test = synthetic_pair(23, 180, d=3)
    vc = helpers['write_native_fixture'](tmp_path/'val', 'ms1m', val)
    tc = helpers['write_native_fixture'](tmp_path/'test', 'IJBC', test)
    cfg = OmegaConf.load(ROOT/'configs/uncertainty_benchmark/mprisk_core_bio_complete.yaml')
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    cfg.test_datasets = [tc]
    cfg.dataset_name_to_calibration_set.IJBC = vc
    for m in cfg.open_set_identification_methods:
        if m.pretty_name == 'HolUE':
            m.recognition_method.calibration_transform.epochs = 5
    source = tmp_path/'generated_fixture.yaml'; OmegaConf.save(cfg, source)
    out = tmp_path/'not_benchmark_results'
    command = [sys.executable, str(ROOT/'experiments/evirisk_full_suite.py'),
        '--bio-config', str(source), '--datasets', 'IJBC', '--fpirs', '.1', '.2',
        '--max-fit', '100', '--fit-iterations', '80', '--search-budget', '4',
        '--bootstrap', '2', '--validation-repeats', '1', '--supplementary', 'full',
        '--out', str(out)]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    (tmp_path/'generated_fixture_run.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, (run.stdout + run.stderr)[-15000:]
    assert json.loads((out/'manifest.json').read_text())['status'] == 'complete'
    op = pd.read_csv(out/'tables/operating_point_checks.csv')
    assert set(op.method) == {'GalUE', 'HolUE', 'MPRisk'}
    assert (op.action_mismatches == 0).all()
    assert len(op) == 12
    for (_, split), rows in op.groupby(['target_fpir', 'split']):
        assert len(rows) == 3 and rows.achieved_fpir.nunique() == 1
        assert (rows.actual_acceptances == rows.requested_acceptances).all()
    assert set(op.loc[op.method == 'GalUE', 'temperature']) == {7.}
    assert set(op.loc[op.method == 'MPRisk', 'temperature']) == {20.}
    parity = pd.read_csv(out/'tables/native_posterior_parity.csv')
    assert parity.max_p0_error.max() < 1e-10
    assert (parity.action_disagreements == 0).all()
    assert (parity.counterfactual_disagreements == 0).all()
    for far in [.1, .2]:
        case = out/'runs/seed_777/IJBC'/f'fpir_{far:g}'
        fit = json.loads((case/'GalUE_fit.json').read_text())
        assert fit['validation']['gallery_kappa'] != fit['test']['gallery_kappa']
        assert fit['test']['test_labels_used_for_fpir_only']
        mpfit = json.loads((case/'MPRisk_reference_fit.json').read_text())
        assert mpfit['four']['validation_prr'] >= mpfit['three']['validation_prr'] - 1e-12
        for name in ['validation', 'test']:
            with np.load(case/(name+'.npz'), allow_pickle=False) as data:
                np.testing.assert_array_equal(data['actions'], data['galue_actions'])
            assert (case/(name+'_mprisk_components.npz')).is_file()
    # Same frozen protocol may reuse completed jobs; old v13 may not.
    resumed = subprocess.run(command + ['--resume'], cwd=ROOT, env=env,
                             capture_output=True, text=True, timeout=60)
    assert resumed.returncode == 0, (resumed.stdout + resumed.stderr)[-5000:]
    assert '[resume] verified' in resumed.stdout
    assert len(pd.read_csv(out/'tables/operating_point_checks.csv')) == 12
