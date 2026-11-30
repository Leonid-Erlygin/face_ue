#!/usr/bin/env python3
"""Full-suite dataset worker: the corrected Whale selection rule on every dataset.

Run from the repository root. Real outputs use all probes by default. Raw input
images/audio are never read; native SCF representations and IJB-format metadata
are required. Synthetic mode tests the pipeline, not Whale performance.
"""
from __future__ import annotations
import argparse,datetime,json,sys,traceback,platform,shutil,time
from pathlib import Path
from dataclasses import asdict,replace
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr
from evaluation.open_set_methods.mprisk_evidence import Parameters,PartitionTable,evaluate,fit_parameters,cost_log_odds
from experiments.mprisk_evidence.data import load_native,similarities,split_validation,synthetic_pair,digest_array,native_method,run_legacy
from experiments.mprisk_evidence.metrics import Metrics,masks,auc,bootstrap,fit_risk_weights,fit_linear,apply_linear
from experiments.mprisk_evidence.recheck import empirical_threshold,actions_at_threshold,fit_reference
from experiments.mprisk_evidence.artifacts import Tables,write_json,archive,Tee,sha256
from experiments.evirisk_precision import precise_cost_score,fit_precise_weights
from experiments.mprisk_evidence.study import simple_features
from experiments.mprisk_evidence.risk_model_selection import (
    select_evidence_model, reuse_probability_fit, fit_native_component_weights)


from experiments.evirisk_whale_diagnostics import model_fit, error_counts, geometry, record
from experiments.evirisk_suite import supplementary, PROTOCOL_VERSION
from experiments.evirisk_suite.operating_point import point_predictions, galue_temperature
from experiments.evirisk_suite.native_precision import native_risk_score


def galue_uncertainty(point_eval):
    """GalUE uncertainty: one minus the largest point-posterior probability.

    The point evaluator uses vMF class densities and the uniform unknown
    component.  This is the uncertainty reported by GalUE; it is deliberately
    distinct from the fixed-action risk used by EviRisk.
    """
    p0=np.asarray(point_eval['p0'],dtype=np.float64)
    top=np.asarray(point_eval['top_probabilities'],dtype=np.float64)
    if top.ndim!=2 or top.shape[0]!=len(p0) or top.shape[1]<1:
        raise ValueError('Point posterior must contain at least one known class')
    score=1.0-np.maximum(p0,top[:,0])
    if np.any(~np.isfinite(score)) or np.any((score< -1e-12)|(score>1+1e-12)):
        raise FloatingPointError('Invalid GalUE uncertainty')
    return np.clip(score,0.0,1.0)


def run(args,out,tables,state):
    if args.synthetic:
        val,test=synthetic_pair(args.seed,args.synthetic_n);core=None
    else:
        from omegaconf import OmegaConf
        core=OmegaConf.create(args.resolved_core);core.exp_dir=str(out/'native_logs')
        # Keep the same prior for evidence, point and native baselines.
        for method in core.open_set_identification_methods:
            if 'beta' in method.recognition_method:
                method.recognition_method.beta=float(args.beta)
        testcfg=next((x for x in core.test_datasets if str(x.dataset_name)==args.dataset),None)
        if testcfg is None:raise ValueError('Config contains no dataset '+args.dataset)
        valcfg=core.dataset_name_to_calibration_set[args.dataset]
        OmegaConf.save(core,out/'resolved_config.yaml',resolve=True)
        # Read source metadata, not potentially stale backup.npz caches.
        val=load_native(valcfg,fresh_metadata=True);test=load_native(testcfg,fresh_metadata=True)
    if not args.synthetic:
        from experiments.evirisk_suite.input_audit import audit_inputs
        for label,cfg,data in [('validation',valcfg,val),('test',testcfg,test)]:
            audit=audit_inputs(cfg,data,out/'input_checks'/(label+'.json'),args.seed)
            state['warnings'].extend(label+': '+w for w in audit['warnings'])
    state['dataset']=args.dataset
    state['protocol']=PROTOCOL_VERSION
    if val.d!=test.d:raise ValueError('Validation/test embedding dimensions differ')
    val.source['audit_split']='validation';test.source['audit_split']='test'
    write_json(out/'data_manifest.json',dict(validation=val.metadata(),test=test.metadata(),
               raw_row_order_verification='See input_checks: exports with row identifiers are checked against metadata; exports without identifiers remain conditional on the source pipeline.',
               fresh_metadata=not args.synthetic))
    parts,unit=split_validation(val,args.seed);write_json(out/'validation_split.json',dict(unit=unit,**parts))
    cv,backend=similarities(val,out/'_cache'/'validation_cosines.npy',args.device)
    ct,_=similarities(test,out/'_cache'/'test_cosines.npy',args.device)
    geometry(tables,val,cv,parts);geometry(tables,test,ct)
    table=PartitionTable(val.d);write_json(out/'partition_numerics.json',table.manifest())
    reused_from=None
    if args.reuse_probability_fit:
        pars_nll,fit,point,pfit,reused_from=reuse_probability_fit(args.reuse_probability_fit,val,test,parts,args)
        print('[probability fit] reused checked converged candidates from '+reused_from,flush=True)
    else:
        pars_nll,fit=model_fit(cv,val,parts,args,table);point,pfit=model_fit(cv,val,parts,args,table,True)
    write_json(out/'probability_model_fit.json',dict(parameters=asdict(pars_nll),fit=fit,point_parameters=asdict(point),point_fit=pfit,
        parameters_role='NLL incumbent/candidate generation only; final parameters are in fpir_*/selected_probability_model.json',
        reused_from=reused_from,probability_selection=args.probability_selection))
    for model,rep in [('NLL candidate-generation incumbent',fit),('Point-vMF NLL control',pfit)]:
        if rep.get('selected_at_boundary'):state['warnings'].append(model+': selected likelihood fit is at a configured boundary')
        for row in rep.get('coordinate_slices',[]):tables.add('validation_parameter_slices',row,model=model)
    median=float(np.median(val.kappa[parts['fit']]))
    state.update(backend=backend,main_method='EviRisk',point_method='GalUE',
                 probability_selection=args.probability_selection,probability_fit_reused_from=reused_from,
                 recognition_protocol='empirical FPIR on test unknowns for benchmark only; no deployment calibration guarantee',
                 score_tuning='historical logit' if args.legacy_weight_tuning else 'validation PRR; label-free precise weighted-loss ordering at inference')
    gal_T,gal_T_source=galue_temperature(core,args.dataset)
    gal_density=getattr(args,'galue_density','vMF')
    for far in args.fpirs:
        print(f'[Full suite] FPIR={far:g}',flush=True)
        case=out/f'fpir_{far:g}';case.mkdir(exist_ok=True);context=dict(dataset=args.dataset,target_fpir=far,seed=args.seed,beta=args.beta)
        tv,rv=empirical_threshold(np.asarray(cv).max(1)[parts['fit']][val.targets[parts['fit']]==0],far)
        tt,rt=empirical_threshold(np.asarray(ct).max(1)[test.targets==0],far)
        av=actions_at_threshold(cv,tv);at=actions_at_threshold(ct,tt)
        # Point-posterior concentration is an operating-point parameter, NOT
        # the likelihood-fit parameter of the independent evidence-risk model.
        op_cache={}
        def operating_point(kind,label):
            key=(kind,label)
            if key not in op_cache:
                c,data,ids=(cv,val,parts['fit']) if label=='validation' else (ct,test,np.arange(test.n))
                op_cache[key]=fit_reference(c[ids],data.targets[ids],far,args.beta,data.d,kind,
                                           alignment_scores=np.asarray(c).max(1))
                op_cache[key].update(fit_split='validation-fit' if label=='validation' else 'test',
                                     fit_indices=ids.tolist(),test_labels_used_for_fpir_only=label=='test')
            return op_cache[key]
        gval=operating_point(gal_density,'validation');gtest=operating_point(gal_density,'test')
        gpv=point_predictions(cv,gval['gallery_kappa'],args.beta,val.d,gal_density,gal_T)
        gpt=point_predictions(ct,gtest['gallery_kappa'],args.beta,test.d,gal_density,gal_T)
        for label,gp,a,op in [('validation',gpv,av,gval),('test',gpt,at,gtest)]:
            if not np.array_equal(gp['actions'],a):
                raise AssertionError('GalUE MAP decisions differ from the common recognizer: '+label)
            tables.add('operating_point_checks',dict(method='GalUE',split=label,
                fit_split=op['fit_split'],gallery_kappa=op['gallery_kappa'],temperature=gal_T,
                density=gal_density,achieved_fpir=op['achieved_posterior_fpir'],
                unknown_count=op['unknown_count'],requested_acceptances=op['requested_acceptances'],
                actual_acceptances=op['actual_acceptances'],action_mismatches=0),**context)
        write_json(case/'GalUE_fit.json',dict(validation=gval,test=gtest,temperature=gal_T,
            temperature_source=gal_T_source,density=gal_density,score='1 - max posterior probability',
            training='separate validation-fit/test FPIR matching, not NLL; weights/temperature never selected on test PRR'))
        hashes={'validation':digest_array(av),'test':digest_array(at)}
        write_json(case/'reference_decisions.json',dict(validation=rv,test=rt,action_hashes=hashes,test_threshold_uses_test_unknown_labels=True))
        for label,data,a,ix in [('fit',val,av,parts['fit']),('select',val,av,parts['select']),('audit',val,av,parts['audit']),('test',test,at,np.arange(test.n))]:
            counts=error_counts(a[ix],data.targets[ix]);tables.add('support',dict(split=label,n=len(ix),**counts),**context)
            if label in ['select','audit']:
                for e in ['false_accept','false_reject','misidentification']:
                    if counts[e]<10:state['warnings'].append(f'FPIR={far:g} {label}: {e} count={counts[e]}')
        ix=parts['select'];fitter=fit_risk_weights if args.legacy_weight_tuning else fit_precise_weights
        if args.probability_selection=='validation-prr':
            pars,wfit,selection=select_evidence_model(cv,val.kappa,val.d,val.targets,av,ix,
                fit,args.beta,table,args.search_budget,args.seed,args.legacy_weight_tuning)
        else:
            pars=pars_nll
            pv_fit=evaluate(cv[ix],val.kappa[ix],val.d,pars,av[ix],val.targets[ix],table)
            wfit=fitter(pv_fit['log_event_probabilities'],av[ix],val.targets[ix],args.search_budget,args.seed)
            selection=dict(objective='validation multiclass NLL (historical model selection)',
                selected_index=fit['selected_index'],selected_parameters=asdict(pars),weight_fit=wfit,
                selection_indices=ix.tolist(),candidates=[],uses_test_outcomes=False)
        # Persist the final specification BEFORE evaluating its test predictions.
        write_json(case/'evidence_selection.json',selection)
        write_json(case/'selected_probability_model.json',dict(parameters=asdict(pars),
            candidate_index=selection['selected_index'],selection_rule=args.probability_selection))
        for candidate in selection['candidates']:
            tables.add('probability_selection',dict(candidate_index=candidate['candidate_index'],
                probe_scale=candidate['parameters']['probe_scale'],gallery_kappa=candidate['parameters']['gallery_kappa'],
                class_select_nll=candidate['class_select_nll'],unit_validation_prr=candidate['unit_validation_prr'],
                weighted_validation_prr=candidate['weighted_validation_prr'],
                selected=candidate['candidate_index']==selection['selected_index']),**context)
        prediction_start=time.perf_counter()
        pv=evaluate(cv,val.kappa,val.d,pars,av,val.targets,table)
        pt=evaluate(ct,test.kappa,test.d,pars,at,test.targets,table)
        inference_seconds=time.perf_counter()-prediction_start
        tables.add('runtime',dict(seconds=inference_seconds,ms_per_probe=1000*inference_seconds/(val.n+test.n),
            probes=val.n+test.n,d=val.d,K_validation=len(val.gallery),K_test=len(test.gallery),
            scope='selected evidence inference only; excludes encoder, cosine calculation and training'),**context)
        # The evidence posterior SCORES supplied decisions; it does not define
        # their FPIR. Its likelihood/PRR-fitted density parameters remain validation-only.
        for label,p,data,a in [('validation',pv,val,av),('test',pt,test,at)]:
            unknown=data.targets==0
            tables.add('evidence_posterior_action_diagnostic',dict(split=label,
                reference_fpir=float(np.mean(a[unknown]>0)),
                counterfactual_map_fpir=float(np.mean(p['counterfactual_action'][unknown]>0)),
                map_reference_disagreements=int(np.count_nonzero(p['counterfactual_action']!=a)),
                gallery_kappa=pars.gallery_kappa,diagnostic_only=True,
                role='risk density parameter, not the recognizer operating point'),**context)
        ppointv=evaluate(cv,val.kappa,val.d,point,av,val.targets,table)
        ppointt=evaluate(ct,test.kappa,test.d,point,at,test.targets,table)
        ev,et=pv['log_event_probabilities'],pt['log_event_probabilities']
        write_json(case/'weights.json',dict(EviRisk=wfit,training_indices=ix))
        sv,va=precise_cost_score(ev,wfit['raw_weights'],True);st,ta=precise_cost_score(et,wfit['raw_weights'],True)
        write_json(case/'rank_precision.json',dict(validation=va,test=ta))
        scoresv={'EviRisk':sv,'EviRisk-1':pv['score_log_odds'],
                  'EviRisk float64-logit diagnostic':cost_log_odds(ev,wfit['raw_weights']),
                  'GalUE':gpv['uncertainty'],
                  'Point-vMF validation-NLL control':galue_uncertainty(ppointv),
                  'SCF':-val.kappa,'AccScr':-np.abs(np.asarray(cv).max(1)-tv)}
        scorest={'EviRisk':st,'EviRisk-1':pt['score_log_odds'],
                  'EviRisk float64-logit diagnostic':cost_log_odds(et,wfit['raw_weights']),
                  'GalUE':gpt['uncertainty'],
                  'Point-vMF validation-NLL control':galue_uncertainty(ppointt),
                  'SCF':-test.kappa,'AccScr':-np.abs(np.asarray(ct).max(1)-tt)}
        # One diagnostic isolates the missing-temperature bug. Another retains
        # the source-density GalUE baseline without silently changing the main
        # dissertation's vMF specification. Neither is selected by test quality.
        if gal_T!=1.:
            scoresv['GalUE T=1 control']=point_predictions(cv,gval['gallery_kappa'],args.beta,val.d,gal_density,1.)['uncertainty']
            scorest['GalUE T=1 control']=point_predictions(ct,gtest['gallery_kappa'],args.beta,test.d,gal_density,1.)['uncertainty']
        if core is not None:
            source_density=str(native_method(core,'GalUE').class_model)
            if source_density!=gal_density:
                source_ops={label:operating_point(source_density,label) for label in ['validation','test']}
                for label,c,data,scores in [('validation',cv,val,scoresv),('test',ct,test,scorest)]:
                    pred=point_predictions(c,source_ops[label]['gallery_kappa'],args.beta,data.d,source_density,gal_T)
                    scores['GalUE source-density control']=pred['uncertainty']
                write_json(case/'GalUE_source_density_control.json',dict(density=source_density,
                    temperature=gal_T,validation=source_ops['validation'],test=source_ops['test'],diagnostic_only=True))
        # Keep the previous lowest-NLL model as an explicit, equally retuned control.
        if args.probability_selection=='validation-prr':
            oldrow=next(r for r in selection['candidates'] if r['selected_by_nll'])
            oldw=oldrow['weight_fit']['raw_weights']
            oldv=evaluate(cv,val.kappa,val.d,pars_nll,av,val.targets,table)
            oldt=evaluate(ct,test.kappa,test.d,pars_nll,at,test.targets,table)
            scoresv['EviRisk NLL-selected control']=precise_cost_score(oldv['log_event_probabilities'],oldw)
            scorest['EviRisk NLL-selected control']=precise_cost_score(oldt['log_event_probabilities'],oldw)
            scoresv['EviRisk NLL-selected unit control']=oldv['score_log_odds']
            scorest['EviRisk NLL-selected unit control']=oldt['score_log_odds']
        # Reuse the exact augmented-score convention of the supplied study.
        from experiments.evirisk_suite.simple_baselines import configured_simple_features
        bv,bt,temperature_fit=configured_simple_features(
            core,cv,ct,val.kappa,test.kappa,tv,tt,av,val.targets,ix,beta=args.beta,d=val.d)
        write_json(case/'simple_baseline_fit.json',temperature_fit)
        for row in temperature_fit['methods']:
            tables.add('simple_baseline_temperature',row,fitting_split='validation-select',**context)
        for key in ['MSP','Entropy','Margin']:
            scoresv[key]=bv[key];scorest[key]=bt[key]
        for key in ['MSP T=1 control','Entropy T=1 control']:
            if key in bv:
                scoresv[key]=bv[key];scorest[key]=bt[key]
        cols=['SCF','AccScr','MSP','Margin']
        xv=np.column_stack([bv[k] for k in cols]);xt=np.column_stack([bt[k] for k in cols])
        linear=fit_linear(xv[ix],av[ix],val.targets[ix],args.search_budget,args.seed)
        write_json(case/'Lin4_fit.json',dict(columns=cols,fit=linear,training_indices=ix))
        scoresv['Lin-4']=apply_linear(xv,linear);scorest['Lin-4']=apply_linear(xt,linear)
        # These are diagnostics at FIXED fitted model/score parameters, not fair
        # retrained competitors and not automatically selected by test quality.
        for label,data,c,a,p in [('validation',val,cv,av,pv),('test',test,ct,at,pt)]:
            check_ix=np.sort(np.random.default_rng(args.seed).choice(data.n,min(64,data.n),replace=False))
            exact=evaluate(c[check_ix],data.kappa[check_ix],data.d,pars,a[check_ix],data.targets[check_ix],None)
            err=float(np.max(np.abs(exact['score_log_odds']-p['score_log_odds'][check_ix])))
            tables.add('numerical_audit',dict(split=label,exact_interpolation_log_odds_error=err,
                       posterior_mass_error=float(abs(p['posterior_mass']-1).max()),input_indices=check_ix.tolist(),passed=err<2e-6),**context)
            if err>=2e-6:raise FloatingPointError('Exact/interpolated log odds differ beyond audit tolerance')
            scores=scoresv if label=='validation' else scorest
            variants={'constant-kappa':np.full(data.n,median),
                      'shuffled-kappa':np.random.default_rng(args.seed+(0 if label=='validation' else 1)).permutation(data.kappa),
                      'uninformative-q':np.zeros(data.n)}
            for variant,k in variants.items():
                vv=evaluate(c,k,data.d,pars,a,data.targets,table)
                sc=precise_cost_score(vv['log_event_probabilities'],wfit['raw_weights'])
                scores['Diagnostic '+variant]=sc
                jj=parts['audit'] if label=='validation' else np.arange(data.n)
                tables.add('fixed_parameter_controls',Metrics(a[jj],data.targets[jj],args.seed).evaluate(sc[jj]),variant=variant,
                           split='audit' if label=='validation' else 'test',refitted=False,**context)
            reject=a==0
            if reject.any() and wfit['raw_weights'][2]>0:
                au=auc(data.targets[reject]>0,p['score_log_odds'][reject]);aw=auc(data.targets[reject]>0,scores['EviRisk'][reject])
                tables.add('rejection_invariance',dict(split=label,unit_auroc=au,weighted_auroc=aw,
                         absolute_difference=abs(au-aw),lambda_fr=wfit['raw_weights'][2],expected='same ordering for strictly positive FR weight'),**context)
            for event,keep in masks(a,data.targets).items():
                if event not in ['false_reject','true_reject','false_accept','misidentification','tp']:continue
                j=np.flatnonzero(keep)
                tables.add('event_geometry',dict(split=label,event=event,n=len(j),
                     median_kappa=float(np.median(data.kappa[j])) if len(j) else np.nan,
                     median_effective_kappa=float(np.median(data.kappa[j]*pars.probe_scale)) if len(j) else np.nan,
                     mean_max_cosine=float(np.mean(np.asarray(c[j]).max(1))) if len(j) else np.nan,
                     mean_p_unknown=float(p['p0'][j].mean()) if len(j) else np.nan,
                     mean_unit_risk=float(p['risk'][j].mean()) if len(j) else np.nan),**context)
        vl=tl=vh=th=None
        if args.include_holue or args.include_mprisk:
            from experiments.mprisk_evidence.study import fit_holue
            kind=str(native_method(core,'MPRisk raw').get('gallery_prior','power'))
            vref=operating_point(kind,'validation')
            tref=operating_point(kind,'test')
            vl=run_legacy(core,val,far,gallery_kappa=vref['gallery_kappa'],actions_override=av,cosines=cv)
            tl=run_legacy(core,test,far,gallery_kappa=tref['gallery_kappa'],actions_override=at,cosines=ct)
            vl['tau']=tv;tl['tau']=tt
            vl['fpir_fit_indices']=parts['fit'];tl['fpir_fit_indices']=np.arange(test.n)
            for label,legacy,op in [('validation',vl,vref),('test',tl,tref)]:
                parity=legacy['native_parity']
                if parity['action_disagreements'] or parity['counterfactual_disagreements']:
                    raise AssertionError('Native MPRisk MAP/reference decisions differ: '+label+' '+str(parity))
                tables.add('operating_point_checks',dict(method='MPRisk',split=label,
                    fit_split=op['fit_split'],gallery_kappa=op['gallery_kappa'],temperature=legacy['temperature'],
                    density=kind,achieved_fpir=op['achieved_posterior_fpir'],
                    unknown_count=op['unknown_count'],requested_acceptances=op['requested_acceptances'],
                    actual_acceptances=op['actual_acceptances'],action_mismatches=0),**context)
                tables.add('native_posterior_parity',dict(method='MPRisk',split=label,**parity),**context)
            write_json(case/'native_operating_points.json',dict(validation=vref,test=tref))
            if args.include_holue:
                hv,ht,vh,th,hp=fit_holue(core,val,test,vl,tl,ix,far,case,args.seed,False)
                write_json(case/'HolUE_fit.json',hp)
                scoresv['HolUE']=hv;scorest['HolUE']=ht
                for label,legacy,data,a in [('validation',vh,val,av),('test',th,test,at)]:
                    op=operating_point(hp['density'],label)
                    if not np.isclose(legacy['gallery_kappa'],op['gallery_kappa'],rtol=1e-10):
                        raise AssertionError('HolUE concentration/report mismatch: '+label)
                    tables.add('operating_point_checks',dict(method='HolUE',split=label,
                        fit_split=op['fit_split'],gallery_kappa=legacy['gallery_kappa'],
                        temperature=legacy['temperature'],density=hp['density'],
                        achieved_fpir=op['achieved_posterior_fpir'],unknown_count=op['unknown_count'],
                        requested_acceptances=op['requested_acceptances'],actual_acceptances=op['actual_acceptances'],
                        action_mismatches=int(np.count_nonzero(legacy['native_actions']!=a))),**context)
                    tables.add('native_posterior_parity',dict(method='HolUE',split=label,
                        **legacy['native_parity']),**context)
            if args.include_mprisk:
                native_v=np.column_stack([vl['components'][key] for key in ['r_fa','r_id','r_fr']])
                native_t=np.column_stack([tl['components'][key] for key in ['r_fa','r_id','r_fr']])
                le_v=vl['components']['log_event_probabilities'];le_t=tl['components']['log_event_probabilities']
                ln_v,ln_t=vl['log_nonspecificity'],tl['log_nonspecificity']
                precise=getattr(args,'mprisk_ranking','precise')=='precise'
                options=dict(log_events=le_v[ix],log_nonspecificity=ln_v[ix]) if precise else {}
                nw3=fit_native_component_weights(native_v[ix],av[ix],val.targets[ix],args.search_budget,args.seed,**options)
                nv4=np.column_stack((native_v,vl['r_ns']));nt4=np.column_stack((native_t,tl['r_ns']))
                nw4=fit_native_component_weights(nv4[ix],av[ix],val.targets[ix],args.search_budget,args.seed,
                                                 include=[nw3['raw_weights']+[0.]],**options)
                for count,weights,xv,xt in [(3,nw3,native_v,native_t),(4,nw4,nv4,nt4)]:
                    name=f'MPRisk reference (retuned {count})'
                    for label,legacy,e,ln,a,x,scores in [
                        ('validation',vl,le_v,ln_v,av,xv,scoresv),('test',tl,le_t,ln_t,at,xt,scorest)]:
                        raw=x@weights['raw_weights']
                        order,audit=native_risk_score(e,a,ln,weights['raw_weights'],True)
                        scores[name]=order if precise else raw
                        scores[f'MPRisk float64 same-weights control ({count})']=raw
                        # Numeric fusion features MUST NOT be batch-dependent ranks.
                        legacy[f'raw_fusion_score_{count}']=raw
                        tables.add('mprisk_precision',dict(split=label,components=count,
                            raw_distinct=int(len(np.unique(raw))),precise_distinct=int(len(np.unique(order))),
                            high_precision_rows=audit['high_precision_rows'],primary_encoding='precise' if precise else 'raw',
                            comparison='same weights, same probability model, same fixed actions'),**context)
                write_json(case/'MPRisk_reference_fit.json',dict(three=nw3,four=nw4,training_indices=ix.tolist(),
                    gallery_density=kind,temperature=vl['temperature'],validation_gallery_kappa=vl['gallery_kappa'],
                    test_gallery_kappa=tl['gallery_kappa'],same_reference_actions=True,
                    ranking_encoding='precise same-loss order' if precise else 'raw float64 sum',
                    note='Native M=0 probabilities and original NS penalty; fresh shared-validation tuning. No claim of paper-table reproduction.'))
                for label,legacy,a,data in [('validation',vl,av,val),('test',tl,at,test)]:
                    np.savez_compressed(case/(label+'_mprisk_components.npz'),
                        log_events=legacy['components']['log_event_probabilities'],
                        log_nonspecificity=legacy['log_nonspecificity'],actions=a,
                        native_actions=legacy['native_actions'],targets=data.targets,
                        template_ids=data.template_ids.astype(str),
                        r_fa=legacy['components']['r_fa'],r_id=legacy['components']['r_id'],
                        r_fr=legacy['components']['r_fr'],r_ns=legacy['r_ns'])
            # HolUE/MPRisk retain their published power-spherical internals.
            # The GalUE baseline is the split-FPIR-matched point model above,
            # matching the GalUE formulation used in the dissertation.
        if args.synthetic:
            # Native stand-ins exercise the interface only; never label them as
            # published HolUE/MPRisk empirical results.
            from experiments.mprisk_evidence.data import synthetic_legacy
            from experiments.mprisk_evidence.study import fit_holue
            vl=synthetic_legacy(val,cv,far,args.beta,tv)
            tl=synthetic_legacy(test,ct,far,args.beta,tt)
            hv,ht,vh,th,hp=fit_holue(None,val,test,vl,tl,ix,far,case,args.seed,True)
            scoresv['Synthetic HolUE stand-in']=hv;scorest['Synthetic HolUE stand-in']=ht
        extras=supplementary.enrich(args,context,case,tables,val,test,cv,ct,parts,pars,pars_nll,fit,table,
            av,at,pv,pt,wfit,scoresv,scorest,vl,tl,vh,th)
        audit=parts['audit']
        record(tables,'audit',av[audit],val.targets[audit],{k:s[audit] for k,s in scoresv.items()},
               {k:v[audit] for k,v in pv.items()},context)
        record(tables,'test',at,test.targets,scorest,pt,context)
        if args.bootstrap:
            chosen={k:s for k,s in scorest.items() if k in ['EviRisk','EviRisk-1','EviRisk NLL-selected control','HolUE','GalUE','Lin-4',
                      'MPRisk reference (retuned 3)','MPRisk reference (retuned 4)','Lin-All','Lin-All+E']}
            tables.add('bootstrap',bootstrap(at,test.targets,chosen,'EviRisk',test.probe_ids,args.bootstrap,args.seed),**context)
        for label,data,a,p,scores in [('validation',val,av,pv,scoresv),('test',test,at,pt,scorest)]:
            if digest_array(a)!=hashes[label]:raise AssertionError('Recognizer actions changed')
            role=np.full(data.n,'test',dtype='U8')
            if label=='validation':
                for key,ids in parts.items():role[ids]=key
            gp=gpv if label=='validation' else gpt
            np.savez_compressed(case/(label+'.npz'),actions=a,targets=data.targets,
               galue_actions=gp['actions'],galue_uncertainty_log_odds=gp['uncertainty_log_odds'],
               template_ids=data.template_ids.astype(str),
               subject_ids=data.probe_ids.astype(str),gallery_ids=data.gallery_ids.astype(str),kappa=data.kappa,
               role=role,score_names=np.array(list(scores)),scores=np.column_stack(list(scores.values())),**p)
        write_json(case/'status.json',dict(status='complete',parameters=asdict(pars),
            reference_action_hashes=hashes,primary_method='EviRisk',extras=extras))
        tables.save()
    supplementary.within_dataset_transfer(out,tables,args)
    state['warnings']=sorted(set(state['warnings']))
    state['status']='complete'
    state['new_test_results_must_not_be_used_to_choose_model']=True

