"""Replay the source MPRisk lambda-search recipe on saved v14 probabilities.

Usage from the repository root:
  python -m experiments.evirisk_suite.replay_mprisk_protocol \
      --results /path/to/evirisk_v14_ijb_check --out /path/to/separate_replay

No encoder, cosine matrix, GPU, or test-label-based selection is needed. This is
NOT an end-to-end reproduction of the original paper: it keeps the saved
split-FPIR posterior, data and actions. The full-validation control intentionally
uses fit+select+audit labels and must not be represented as having an independent
audit or the same validation access as the primary restricted-select comparison.
It never modifies the original archive or replaces a main-suite result.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from experiments.mprisk_evidence.metrics import Metrics, masks

FIELDS = ('r_fa', 'r_id', 'r_fr', 'r_ns')


def source_candidates(fpir, seed=777, budget=4096, low=-10., high=10., initial=None):
    """MPRiskPredictiveProb._build_lambda_candidates, in its original order."""
    if not 0 < fpir < 1 or budget < 0 or not np.isfinite(low+high) or low >= high:
        raise ValueError('Invalid source search settings')
    start = np.ones(4) if initial is None else np.asarray(initial, dtype=float)
    if start.shape != (4,) or not np.all(np.isfinite(start)) or np.any(start < 0):
        raise ValueError('Invalid initial source weights')
    out = [start.copy(), np.ones(4), *np.eye(4)]
    out.extend(np.asarray(w, dtype=float) for w in (
        [1,1,0,0], [0,0,1,1], [1,1,1,0], [1,1,0,1],
        [0,0,1,10], [1,1,1,10], [1,1,1,100]))
    rng = np.random.default_rng(seed+int(10000*float(fpir)))
    for _ in range(budget):
        w = np.exp(rng.uniform(low, high, 4))
        out.append(w/max(np.max(w), 1e-12))
    return out


def component_score(components, weights):
    x, w = np.asarray(components, dtype=float), np.asarray(weights, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or w.shape != (4,):
        raise ValueError('Expected N x 4 components and four weights')
    if np.any(~np.isfinite(x)) or np.any(x < 0) or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError('Invalid nonnegative component scores/weights')
    # Match native arithmetic, rather than changing to BLAS dot-product rounding.
    return w[0]*x[:,0]+w[1]*x[:,1]+w[2]*x[:,2]+w[3]*x[:,3]


def fit_source_recipe(components, actions, targets, fpir, *, seed=777, budget=4096,
                      low=-10., high=10., initial=None, fractions=20, max_fraction=.5):
    """Source search on permitted VALIDATION arrays only, with no test inputs."""
    x, a, y = np.asarray(components, float), np.asarray(actions), np.asarray(targets)
    if x.shape != (len(a), 4) or y.shape != a.shape or len(a) < 2:
        raise ValueError('Misaligned or insufficient validation arrays')
    if fractions < 2 or not 0 < max_fraction < 1:
        raise ValueError('Invalid source rejection-curve grid')
    component_score(x, np.ones(4))
    metric = Metrics(a, y, seed, fractions=fractions, tie_policy='legacy')
    metric.fracs = np.linspace(0, max_fraction, fractions)
    metric.keep = np.maximum(1, ((1-metric.fracs)*len(a)).astype(int))
    # Native lambda tuner draws oracle noise BEFORE its random baseline.
    rng = np.random.default_rng(seed)
    metric.oracle = (a != y).astype(float)+1e-9*rng.random(len(a))
    metric.random = rng.random(len(a))
    metric.oracle_area = metric.f1_area(metric.oracle)
    metric.random_area = metric.f1_area(metric.random)
    denom = metric.oracle_area-metric.random_area
    best = None
    for j, w in enumerate(source_candidates(fpir, seed, budget, low, high, initial)):
        area = metric.f1_area(component_score(x, w))
        objective = (area-metric.random_area)/denom if abs(denom) >= 1e-12 else area
        if np.isfinite(objective) and (best is None or objective > best[0]):
            best = (float(objective), w.copy(), j)
    if best is None:
        raise ValueError('No finite source-recipe validation objective')
    mm = masks(a, y)
    return dict(weights=best[1].tolist(), candidate_index=int(best[2]),
                validation_objective=best[0], objective='source validation F1-PRR' if abs(denom) >= 1e-12 else 'source F1-area fallback',
                seed=int(seed), random_budget=int(budget), total_candidates=budget+13,
                search_log_low=float(low), search_log_high=float(high),
                fractions=int(fractions), max_fraction=float(max_fraction),
                validation_tie_policy='legacy numpy argsort',
                n=int(len(a)), support={k:int(mm[k].sum()) for k in ('false_accept','misidentification','false_reject')},
                uses_test_labels=False)


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def search_settings(path):
    cfg = OmegaConf.load(path)
    spec = next((m['recognition_method'] for m in cfg['open_set_identification_methods']
                 if str(m['pretty_name']) == 'MPRisk'), None)
    if spec is None:
        raise ValueError('Source MPRisk configuration missing: '+str(path))
    return dict(seed=int(spec.get('lambda_tune_seed', 777)),
                budget=int(spec.get('lambda_search_steps', 2048)),
                low=float(spec.get('lambda_search_log_low', -8.)),
                high=float(spec.get('lambda_search_log_high', 8.)),
                fractions=int(spec.get('lambda_tune_fraction_num', 20)),
                max_fraction=float(spec.get('lambda_tune_fraction_max', .5)),
                initial=[float(spec.get('lambda_'+k, 1.)) for k in ('fa','id','fr','ns')])


def replay(results, out, datasets=None):
    root, dest = Path(results).resolve(), Path(out).resolve()
    if not (root/'manifest.json').is_file():
        raise ValueError('Expected an extracted full-suite result directory')
    if dest == root or root in dest.parents:
        raise ValueError('Replay output must be outside the original result directory')
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('Replay output is not empty; refuse to mix diagnostic runs')
    meta = json.loads((root/'manifest.json').read_text())
    requested = set(datasets or [])
    rows, fits, files = [], [], {}
    for case in sorted((root/'runs').glob('seed_*/*/fpir_*')):
        dataset = case.parent.name
        if requested and dataset not in requested:
            continue
        required = [case/'validation.npz', case/'test.npz',
                    case/'validation_mprisk_components.npz', case/'test_mprisk_components.npz',
                    case.parent/'resolved_config.yaml']
        if not all(p.is_file() for p in required):
            raise ValueError('Missing saved native arrays/config: '+str(case))
        for p in required:
            files[str(p.relative_to(root))] = sha256(p)
        with np.load(required[0], allow_pickle=False) as p, np.load(required[1], allow_pickle=False) as t, \
             np.load(required[2], allow_pickle=False) as v, np.load(required[3], allow_pickle=False) as n:
            for saved, native in ((p,v),(t,n)):
                for key in ('actions','targets','template_ids'):
                    if not np.array_equal(saved[key], native[key]):
                        raise ValueError('Native/general array mismatch: '+str(case)+' '+key)
            roles = p['role']
            if not set(np.unique(roles)) <= {'fit','select','audit'}:
                raise ValueError('Validation array contains unexpected role')
            xv, xt = np.column_stack([v[k] for k in FIELDS]), np.column_stack([n[k] for k in FIELDS])
            av, yv, at, yt = v['actions'], v['targets'], n['actions'], n['targets']
            settings = search_settings(required[4])
            fpir = float(case.name.removeprefix('fpir_'))
            run_seed = int(case.parent.parent.name.removeprefix('seed_'))
            metrics_test = Metrics(at, yt, run_seed, tie_policy=meta['args'].get('tie_policy','seeded-permutation'))
            # Both fits finish before any test scores are computed.
            candidates = []
            for scope in ('select_only', 'full_validation'):
                ix = np.flatnonzero(roles == 'select') if scope == 'select_only' else np.arange(len(av))
                fit = fit_source_recipe(xv[ix], av[ix], yv[ix], fpir, **settings)
                fit.update(dataset=dataset, fpir=fpir, run_seed=run_seed, scope=scope,
                           includes_audit_labels=(scope == 'full_validation'), training_indices=ix.tolist(),
                           original_probability_arrays_reused=True,
                           note='Source lambda-search recipe on saved split-FPIR components; not an end-to-end source-run reproduction')
                candidates.append((scope, fit['weights'], fit));fits.append(fit)
            candidates += [('unit_3',[1,1,1,0],None),('unit_4',[1,1,1,1],None),('FA_only',[1,0,0,0],None)]
            for name, weights, fitted in candidates:
                stats = metrics_test.evaluate(component_score(xt, weights))
                rows.append(dict(dataset=dataset, run_seed=run_seed, target_fpir=fpir, variant=name,
                                 weights=json.dumps(weights), validation_n=fitted['n'] if fitted else 0,
                                 validation_FR=fitted['support']['false_reject'] if fitted else None,
                                 candidate_index=fitted['candidate_index'] if fitted else None,
                                 includes_audit_labels=name=='full_validation', diagnostic_only=True, **stats))
    if not rows:
        raise ValueError('No matching saved MPRisk cases')
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'mprisk_source_recipe_replay.csv', index=False)
    (dest/'fits.json').write_text(json.dumps(fits, indent=2)+'\n')
    report = dict(input_protocol=meta.get('protocol'), input_file_sha256=files,
                  script_sha256=sha256(__file__), original_results_modified=False,
                  encoders_or_probabilities_recomputed=False, test_labels_used_for_fitting=False,
                  full_validation_control_has_independent_audit=False,
                  warning='Full-validation controls use more validation labels than main-suite selection. Keep them separate; do not silently replace the primary restricted-select baseline.')
    (dest/'replay_manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--datasets', nargs='+')
    a = p.parse_args()
    table = replay(a.results, a.out, a.datasets)
    print(table[['dataset','target_fpir','variant','prr_f1','validation_FR','weights']].to_string(index=False))


if __name__ == '__main__':
    main()
