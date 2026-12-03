#!/usr/bin/env python3
"""Fairness + robustness on exactly the locked test predictions/model from Split Conformal.
Simulated perturbation is reported separately from observed cycle/subgroup shifts.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import DISEASE_CONFIGS, RAW_DIR, REPORTS_DIR, MODELS_DIR
from data_pipeline import load_raw, clean, get_feature_frame, get_screening_features, transform_to_df
from eval_metrics import full_metric_set, calibration_slope_intercept, calibration_in_the_large
from split_conformal import three_way_split


def wilson(k, n, alpha=0.05):
    if n <= 0:
        return [None, None]
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z*z/n
    ctr = (p + z*z/(2*n)) / den
    rad = z * np.sqrt((p*(1-p)/n) + z*z/(4*n*n)) / den
    return [float(max(0, ctr-rad)), float(min(1, ctr+rad))]


def rate_ci(values, condition, numerator):
    idx = np.asarray(condition, dtype=bool)
    den = int(idx.sum())
    num = int((np.asarray(values, dtype=bool) & idx).sum())
    return (num / den if den else None), wilson(num, den)


def bootstrap_metric_ci(y, p, metric, seed=42, reps=300):
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=float)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    vals=[]
    if metric == "roc_auc":
        i0=np.where(y==0)[0]; i1=np.where(y==1)[0]
        if min(len(i0),len(i1)) < 10: return [None,None]
        for _ in range(reps):
            ix=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
            vals.append(roc_auc_score(y[ix],p[ix]))
    else:
        for _ in range(reps):
            ix=rng.integers(0,len(y),len(y))
            if len(np.unique(y[ix])) < 2: continue
            if metric=="brier": vals.append(brier_score_loss(y[ix],p[ix]))
            elif metric=="average_precision": vals.append(average_precision_score(y[ix],p[ix]))
    if len(vals)<max(30,reps//3): return [None,None]
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]


def _fast_calibration_params(y, p):
    """Fast Newton fit of logistic recalibration y ~ intercept + slope*logit(p)."""
    y=np.asarray(y,dtype=float); p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    z=np.log(p/(1-p)); X=np.column_stack([np.ones(len(z)),z])
    beta=np.array([0.0,1.0])
    for _ in range(40):
        mu=expit(np.clip(X@beta,-30,30)); w=np.maximum(mu*(1-mu),1e-10)
        grad=X.T@(y-mu); info=X.T@(w[:,None]*X)
        try: step=np.linalg.solve(info+np.eye(2)*1e-9,grad)
        except np.linalg.LinAlgError: return float("nan"),float("nan")
        beta=beta+step
        if np.max(np.abs(step))<1e-8: break
    if not np.all(np.isfinite(beta)): return float("nan"),float("nan")
    return float(beta[1]),float(beta[0])


def bootstrap_calibration_ci(y, p, metric, seed=42, reps=120):
    """Stratified participant-bootstrap percentile CI for recalibration parameters.

    This is an internal locked-test CI, not an NHANES PSU/stratum survey CI.
    """
    y=np.asarray(y).astype(int); p=np.asarray(p,float)
    if len(y)<40 or len(np.unique(y))<2 or int(y.sum())<10 or int((1-y).sum())<10:
        return [None, None]
    rng=np.random.default_rng(seed); vals=[]
    i0=np.where(y==0)[0]; i1=np.where(y==1)[0]
    for _ in range(reps):
        ix=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]
        yy=y[ix]; pp=p[ix]
        try:
            slope, intercept=_fast_calibration_params(yy,pp)
            cil=calibration_in_the_large(yy,pp)
            val={"calibration_slope":slope,"calibration_intercept":intercept,"calibration_in_the_large":cil}[metric]
            if np.isfinite(val): vals.append(float(val))
        except Exception:
            continue
    if len(vals)<max(25,reps//3): return [None,None]
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]


def subgroup_report(frame, y, p, group_col, seed=42):
    out=[]
    y=np.asarray(y).astype(int); p=np.asarray(p,float); pred=(p>=0.5).astype(int)
    for value, idx0 in frame.groupby(group_col, dropna=False, observed=False).groups.items():
        ix=np.asarray(list(idx0),dtype=int)
        yy=y[ix]; pp=p[ix]; pr=pred[ix]
        n=len(ix); ev=int(yy.sum()); neg=n-ev
        if n==0: continue
        tpr, tpr_ci=rate_ci(pr, yy==1, np.ones(n,dtype=bool))
        # Explicit numerator/denominator for rates
        tp=int(((pr==1)&(yy==1)).sum()); fp=int(((pr==1)&(yy==0)).sum())
        fn=int(((pr==0)&(yy==1)).sum()); tn=int(((pr==0)&(yy==0)).sum())
        tpr=tp/ev if ev else None; fpr=fp/neg if neg else None; ppv=tp/(tp+fp) if (tp+fp) else None
        brier=float(brier_score_loss(yy,pp)) if len(np.unique(yy))>0 else None
        row={"group_variable":group_col,"group":str(value),"n":n,"event_n":ev,"non_event_n":neg,
             "prevalence":ev/n,"prevalence_ci95_wilson":wilson(ev,n),
             "TPR":tpr,"TPR_ci95_wilson":wilson(tp,ev),
             "FPR":fpr,"FPR_ci95_wilson":wilson(fp,neg),
             "PPV":ppv,"PPV_ci95_wilson":wilson(tp,tp+fp),
             "Brier":brier,"Brier_ci95_bootstrap":bootstrap_metric_ci(yy,pp,"brier",seed+int(ix[0]),120),
             "threshold":0.5,"calibration_slope":None,"calibration_intercept":None,"calibration_in_the_large":None,
             "calibration_note":"Not estimated when n<40 or event/non-event count<10."}
        if n>=40 and ev>=10 and neg>=10:
            try:
                ms=full_metric_set(yy,pp)
                row.update({"calibration_slope":ms["calibration_slope"],
                            "calibration_slope_ci95_bootstrap":bootstrap_calibration_ci(yy,pp,"calibration_slope",seed+int(ix[0]),120),
                            "calibration_intercept":ms["calibration_intercept"],
                            "calibration_intercept_ci95_bootstrap":bootstrap_calibration_ci(yy,pp,"calibration_intercept",seed+int(ix[0])+1,120),
                            "calibration_in_the_large":ms["calibration_in_the_large"],
                            "calibration_in_the_large_ci95_bootstrap":bootstrap_calibration_ci(yy,pp,"calibration_in_the_large",seed+int(ix[0])+2,120),
                            "ECE":ms["ece"],
                            "ROC_AUC":ms["roc_auc"],
                            "ROC_AUC_ci95_bootstrap":bootstrap_metric_ci(yy,pp,"roc_auc",seed+int(ix[0]),120)})
                row["calibration_note"]="Point estimates and stratified participant-bootstrap percentile CI; CI is not NHANES survey-design based."
            except Exception as e:
                row["calibration_note"]=f"Not estimable: {e}"
        out.append(row)
    return out


def build_subgroups(df):
    result={}
    for c in ["RIAGENDR","Gender","gender","RIDRETH1","Race1","race","Race"]:
        if c in df.columns and df[c].nunique(dropna=True)>1:
            result[c]=df[c].astype("string").fillna("Missing")
    age_col=next((c for c in ["RIDAGEYR","age_years","age","Age"] if c in df.columns),None)
    if age_col:
        age=pd.to_numeric(df[age_col],errors="coerce")
        result["age_group"] = pd.cut(age, bins=[-np.inf,39,59,np.inf], labels=["18-39","40-59","60+"], right=True).astype("string").fillna("Missing")
    return result


def metric_summary(y,p):
    ms=full_metric_set(y,p)
    return {**ms,
            "roc_auc_ci95_bootstrap":bootstrap_metric_ci(y,p,"roc_auc",42,300),
            "average_precision_ci95_bootstrap":bootstrap_metric_ci(y,p,"average_precision",43,300),
            "brier_ci95_bootstrap":bootstrap_metric_ci(y,p,"brier",44,300),
            "ci_note":"300-replicate percentile bootstrap on locked test participants; internal validation only, not NHANES design-based population CI."}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--disease",required=True,choices=list(DISEASE_CONFIGS))
    ap.add_argument("--track",default="full",choices=["full","screening"])
    ap.add_argument("--seed",type=int,default=20260101)
    ap.add_argument("--out-dir",default=None)
    args=ap.parse_args()
    disease,track=args.disease,args.track
    cfg=DISEASE_CONFIGS[disease]
    tag=disease if track=="full" else f"{disease}_screening"
    tag=f"{tag}_strict_v3"
    out_dir=Path(args.out_dir or (ROOT/"reports/revision_v5_execution/conformal"/tag))
    pred_path=out_dir/f"{tag}_locked_test_predictions.csv"
    if not pred_path.exists():
        raise SystemExit(f"Missing locked-test predictions: {pred_path}; run strict Split Conformal first.")
    test=pd.read_csv(pred_path)
    y=test.y_true.to_numpy(int); p=test.p_positive.to_numpy(float)
    overall=metric_summary(y,p)
    (out_dir/f"{tag}_locked_test_metrics.json").write_text(json.dumps(overall,ensure_ascii=False,indent=2),encoding="utf-8")

    # Subgroup analysis uses exactly the same locked test predictions.
    fair=[]
    group_frame=pd.DataFrame(index=np.arange(len(test)))
    for name,series in build_subgroups(test).items():
        group_frame[name]=series.reset_index(drop=True)
        fair.extend(subgroup_report(group_frame[[name]],y,p,name,seed=42))
    pd.DataFrame(fair).to_csv(out_dir/f"{tag}_fairness_locked_test.csv",index=False)

    # Reconstruct the exact training/test split to estimate training-only scaling for perturbations.
    X_all_df=clean(disease,load_raw(disease),policy="strict_v3")
    if track=="screening":
        num,cat=get_screening_features(disease)
    else:
        num,cat=cfg["numeric_features"],cfg["categorical_features"]
    X_all=get_feature_frame(disease,X_all_df,num,cat).reset_index(drop=True)
    y_all=X_all_df._label.to_numpy(int)
    tr,cal,te=three_way_split(y_all,args.seed)
    bundle=joblib.load(ROOT/"models/conformal"/f"{tag}_frozen_model.pkl")
    pp,model=bundle["preprocessor"],bundle["model"]
    Xtr=X_all.iloc[tr]
    Xtest=test[X_all.columns].copy()
    num_cols=[c for c in num if c in X_all.columns]
    means=Xtr[num_cols].mean(numeric_only=True)
    sds=Xtr[num_cols].std(numeric_only=True).replace(0,1).fillna(1)
    rows=[]
    base=metric_summary(y,p)
    rows.append({"perturbation":"none","level":0.0,"replicate":0,"roc_auc":base["roc_auc"],"average_precision":base["average_precision"],"brier":base["brier"]})
    rng_master=np.random.default_rng(20261129)
    for kind, levels in [("feature_missingness",[.05,.10,.20,.30]),("gaussian_noise_sd_fraction",[.10,.20,.30])]:
        for level in levels:
            for rep in range(5):
                Xp=Xtest.copy()
                rng=np.random.default_rng(int(rng_master.integers(1,2**31-1)))
                if kind=="feature_missingness":
                    for c in num_cols:
                        mask=rng.random(len(Xp))<level
                        Xp.loc[mask,c]=np.nan
                else:
                    for c in num_cols:
                        Xp[c]=pd.to_numeric(Xp[c],errors="coerce") + rng.normal(0,level*float(sds[c]),size=len(Xp))
                Xt=pp.transform(Xp)
                if hasattr(Xt,"toarray"): Xt=Xt.toarray()
                pred_prob=model.predict_proba(Xt)[:,1]
                if len(np.unique(y))==2:
                    rows.append({"perturbation":kind,"level":level,"replicate":rep,
                                 "roc_auc":roc_auc_score(y,pred_prob),
                                 "average_precision":average_precision_score(y,pred_prob),
                                 "brier":brier_score_loss(y,pred_prob)})
    robust_df=pd.DataFrame(rows)
    robust_df["interpretation"] = "Synthetic stress test only; missingness is MCAR and Gaussian noise is scaled to training SD. Not observed distribution shift."
    robust_df.to_csv(out_dir/f"{tag}_robustness_simulated.csv",index=False)

    # Observed cycle heterogeneity is kept separate from synthetic perturbation.
    cycle_rows=[]
    if "Cycle" in test.columns:
        for cyc,g in test.groupby("Cycle"):
            if g.y_true.nunique()<2: continue
            m=metric_summary(g.y_true.to_numpy(int),g.p_positive.to_numpy(float))
            cycle_rows.append({"cycle":str(cyc),"n":len(g),"events":int(g.y_true.sum()),**m,
                               "interpretation":"within-dataset period heterogeneity; NOT independent external validation"})
    pd.DataFrame(cycle_rows).to_csv(out_dir/f"{tag}_observed_cycle_heterogeneity.csv",index=False)
    print(json.dumps({"tag":tag,"n_test":len(y),"event_n":int(y.sum()),"overall":overall,
                      "fairness_rows":len(fair),"robustness_rows":len(rows),"cycle_rows":len(cycle_rows)},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
