#!/usr/bin/env python3
"""Recompute Holm correction over prespecified cross-task comparison families."""
from pathlib import Path
import json, sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from stat_tests import holm_adjust
TASKS=['cardio','cardio_screening','diabetes','diabetes_screening','hypertension','hypertension_nhanes_cdc']
POLICIES=['legacy_v2','strict_v3']
BASE=ROOT/'reports/experiments/repeated_nested_cv'
model=[]; baseline=[]
for pol in POLICIES:
    runroot=BASE/('quick' if pol=='legacy_v2' else 'quick_strict_v3')
    for task in TASKS:
        p=runroot/task/'summary.json'
        if not p.exists(): raise FileNotFoundError(p)
        x=json.loads(p.read_text(encoding='utf-8'))
        for z in x.get('paired_comparisons_vs_reference',[]):
            if z.get('metric')=='roc_auc':
                model.append({'task':task,'policy':pol,'model_a':z.get('model_a'),'model_b':z.get('model_b'),
                              'mean_diff_auc':z.get('mean_diff'),'p_raw':z.get('p_value'),
                              'n_resamples':z.get('n_resamples'),'method':z.get('method')})
        for z in x.get('nested_selected_vs_simple_baselines',[]):
            if z.get('metric')=='roc_auc':
                baseline.append({'task':task,'policy':pol,'model_a':z.get('model_a'),'model_b':z.get('model_b'),
                                 'mean_diff_auc':z.get('mean_diff'),'p_raw':z.get('p_value'),
                                 'n_resamples':z.get('n_resamples'),'method':z.get('method')})
for family,rows in [('model_vs_lr',model),('nested_selected_vs_baselines',baseline)]:
    adj=holm_adjust([r['p_raw'] for r in rows])
    for r,p in zip(rows,adj):
        r['p_holm_global']=p
        r['significant_holm_0_05']=bool(p<.05)
        r['interpretation']='Exploratory quick-profile; Nadeau-Bengio test is approximate; not confirmatory.'

out=ROOT/'reports/revision_v5_execution'
out.mkdir(exist_ok=True,parents=True)
for name,rows in [('holm_model_vs_lr_12_tests.csv',model),('holm_selected_vs_baselines_36_tests.csv',baseline)]:
    pd.DataFrame(rows).to_csv(out/name,index=False)
summary={
 'method':'Holm step-down correction recomputed globally over prespecified family of comparisons',
 'family_1':{'name':'LightGBM vs LogisticRegression ROC-AUC','n_tests':len(model),'rows':model},
 'family_2':{'name':'Nested-selected model vs Majority/AgeOnly/AgeBMI ROC-AUC','n_tests':len(baseline),'rows':baseline},
 'caveat':'All p-values use Nadeau-Bengio corrected resampled t-test from 2 repeats x 3 outer folds x 2 inner folds, 6 fold estimates per task; intervals and p-values are approximate exploratory diagnostics. The families use a reduced candidate pool (LogisticRegression, LightGBM), and do not represent the complete 5-model official benchmark.'
}
(out/'MULTIPLICITY_HOLM_V5.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
print('model family',len(model),'baseline family',len(baseline))
print('model significant',sum(x['significant_holm_0_05'] for x in model),'baseline significant',sum(x['significant_holm_0_05'] for x in baseline))
