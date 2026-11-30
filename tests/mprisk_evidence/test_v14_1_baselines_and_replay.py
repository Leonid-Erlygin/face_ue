import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluation.open_set_methods.uncertainty_functions import MaximumSoftmaxProbability, Entropy
from experiments.evirisk_suite.simple_baselines import (
    temperature_score, fit_source_temperature, configured_simple_features)
from experiments.evirisk_suite.replay_mprisk_protocol import (
    source_candidates, component_score, fit_source_recipe)

ROOT = Path(__file__).resolve().parents[2]


def source_method(path, cls, name):
    tree=ast.parse((ROOT/path).read_text())
    cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    fun=next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name==name)
    fun.decorator_list=[]
    ns=dict(np=np,Tuple=Tuple,roc_auc_score=roc_auc_score,average_precision_score=average_precision_score)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fun],type_ignores=[])),str(path),'exec'),ns)
    return ns[name]


def data():
    rng=np.random.default_rng(23)
    c=rng.uniform(-.25,.8,(90,6));tau=.5
    a=np.where(c.max(1)>tau,c.argmax(1)+1,0)
    y=a.copy();y[::3]=0;y[1::7]=3
    return c,tau,a,y


@pytest.mark.parametrize('method,klass',[('MSP',MaximumSoftmaxProbability),('Entropy',Entropy)])
@pytest.mark.parametrize('temperature',[.005,.07,1.,20.])
def test_source_scores(method,klass,temperature):
    c,t,a,y=data()
    np.testing.assert_allclose(temperature_score(c,t,temperature,method),klass(temperature)(c,None,t),rtol=1e-12,atol=1e-13)


@pytest.mark.parametrize('method,klass',[('MSP',MaximumSoftmaxProbability),('Entropy',Entropy)])
def test_temperature_search_matches_actual_native_function(method,klass):
    c,t,a,y=data()
    f=source_method('evaluation/open_set_methods/score_function_based.py','SimilarityBasedPrediction','calibrate_msp_temperature')
    env=SimpleNamespace(uncertainty_function=klass(1.))
    native,info=f(env,c,c.max(1),t,y,np.arange(1,c.shape[1]+1),T_min=.001,T_max=50.,max_iter=500,tol=.001,metric='auc')
    answer=fit_source_temperature(c,t,a,y,method)
    assert answer['temperature']==native
    assert answer['selection_auroc']==pytest.approx(info['final_metric'],abs=1e-14)


def test_native_candidate_recipe_exact():
    f=source_method('evaluation/open_set_methods/class_prob_models.py','MPRiskPredictiveProb','_build_lambda_candidates')
    env=SimpleNamespace(lambda_tune_seed=31,far=.1,lambda_search_steps=20,lambda_search_log_low=-10.,lambda_search_log_high=10.,_current_lambdas=lambda:np.array([2.,3.,4.,5.]))
    actual=f(env);copy=source_candidates(.1,31,20,-10,10,[2,3,4,5])
    assert len(actual)==len(copy)
    for a,b in zip(actual,copy):np.testing.assert_array_equal(a,b)


def test_zero_support_does_not_claim_temperature_identifiable():
    c,t,a,y=data()
    fit=fit_source_temperature(c,t,a,a,initial_temperature=2.5)
    assert not fit['identifiable'] and fit['temperature']==2.5


def test_configured_scope_no_test_label_access():
    c,t,a,y=data();ix=np.arange(40)
    core={'open_set_identification_methods':[{'pretty_name':'MSP','recognition_method':{'calibration_set':True,'uncertainty_function':{'T':1.}}}]}
    original=c.copy()
    bv,bt,r=configured_simple_features(core,c,c[:15],np.ones(90),np.ones(15),t,t,a,y,ix,d=6)
    r2=configured_simple_features(core,c,-c[:15],np.ones(90),np.ones(15),t,t,a,y,ix,d=6)[2]
    assert r['methods']==r2['methods']
    assert r['training_indices']==ix.tolist()
    exact=fit_source_temperature(c[ix],t,a[ix],y[ix])
    assert r['methods'][0]['temperature']==exact['temperature']
    assert r['methods'][1]['temperature']==1.
    np.testing.assert_array_equal(c,original)
    assert 'MSP T=1 control' in bv


def test_disabled_calibration_preserves_configured_temperature():
    c,t,a,y=data()
    core={'open_set_identification_methods':[{'pretty_name':'MSP','recognition_method':{'calibration_set':None,'uncertainty_function':{'T':3.}}}]}
    bv,bt,r=configured_simple_features(core,c,c[:15],np.ones(90),np.ones(15),t,t,a,y,np.arange(40),d=6)
    assert r['methods'][0]['temperature']==3.
    np.testing.assert_allclose(bv['MSP'],temperature_score(c,t,3.))


@pytest.mark.parametrize('temperature',[0.,-1.,np.nan,np.inf])
def test_invalid_temperatures_rejected(temperature):
    c,t,a,y=data()
    with pytest.raises(ValueError):temperature_score(c,t,temperature)


def test_fixed_source_fit_never_receives_test_arrays():
    # Fully separated false accepts; no false rejection labels in this select set.
    a=np.array([1,1,0,0,1,1]);y=np.array([1,0,0,0,1,0])
    x=np.array([[.001,.002,0,0],[.1,.01,0,0],[0,0,.6,0],[0,0,.7,0],[.002,.003,0,0],[.12,.015,0,0]])
    out=fit_source_recipe(x,a,y,.1,budget=30)
    assert out['uses_test_labels'] is False
    assert out['support']=={'false_accept':2,'misidentification':0,'false_reject':0}
    assert out['candidate_index']>=0
    np.testing.assert_array_equal(component_score(x,[1,0,0,0]),x[:,0])


def test_bad_component_input_rejected():
    with pytest.raises(ValueError):component_score([[np.nan,0,0,0]],[1,1,1,1])


def replay_fixture(tmp_path):
    import json
    root=tmp_path/'saved';case=root/'runs/seed_777/IJBC/fpir_0.1';case.mkdir(parents=True)
    (root/'manifest.json').write_text(json.dumps({'protocol':'fixture','args':{'tie_policy':'seeded-permutation'}}))
    (case.parent/'resolved_config.yaml').write_text('''open_set_identification_methods:
- pretty_name: MPRisk
  recognition_method:
    lambda_search_steps: 3
    lambda_tune_seed: 777
''')
    a=np.array([1,1,0,0,1,1,1,0]);y=np.array([1,0,0,0,1,0,1,1])
    x=np.array([[.001,.002,0,0],[.1,.01,0,0],[0,0,.6,0],[0,0,.7,0],
                [.002,.003,0,0],[.12,.015,0,0],[.003,.002,0,0],[0,0,.9,0]])
    ids=np.arange(len(a)).astype(str)
    for split in ('validation','test'):
        roles=np.array(['select']*6+['fit','audit']) if split=='validation' else np.array(['test']*8)
        np.savez(case/(split+'.npz'),actions=a,targets=y,template_ids=ids,role=roles)
        np.savez(case/(split+'_mprisk_components.npz'),actions=a,targets=y,template_ids=ids,
                 r_fa=x[:,0],r_id=x[:,1],r_fr=x[:,2],r_ns=x[:,3])
    return root,case


def test_replay_cli_outputs_and_test_label_independence(tmp_path):
    import json
    from experiments.evirisk_suite.replay_mprisk_protocol import replay
    root,case=replay_fixture(tmp_path)
    table=replay(root,tmp_path/'out1')
    assert len(table)==5 and 'target_fpir' in table and 'fpir' in table
    first=json.loads((tmp_path/'out1/fits.json').read_text())
    assert first[0]['support']['false_reject']==0
    assert first[1]['support']['false_reject']==1
    for f in ('test.npz','test_mprisk_components.npz'):
        with np.load(case/f,allow_pickle=False) as z:content={k:z[k] for k in z.files}
        content['targets']=np.array([0,1,1,0,0,1,0,1])
        np.savez(case/f,**content)
    replay(root,tmp_path/'out2')
    second=json.loads((tmp_path/'out2/fits.json').read_text())
    assert first==second
    assert not (root/'fits.json').exists()


def test_replay_refuses_to_modify_input_run(tmp_path):
    from experiments.evirisk_suite.replay_mprisk_protocol import replay
    root,case=replay_fixture(tmp_path)
    with pytest.raises(ValueError,match='outside'):replay(root,root/'replay')
