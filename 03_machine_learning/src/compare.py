"""Post-lock comparison, paired policy bootstrap and group diagnostics."""
from data3 import (OUT, HERE, NAMES, FAMILIES, ROUTES, VIEWS, CUTS, cell, sample, csv,
                   digest, save_json, metrics, errors, component_scores)
from freeze import check_lock, seed_scores
import numpy as np
import pandas as pd

P2=HERE.parent/"02_actuarial_modeling/outputs"
GLM="poisson_gamma_glm"
RATE="limited_plus_excess_p999"
BENCH=["constant",GLM,RATE]
ALL=BENCH+NAMES
REPEATS=2000
BOOT_SEED=20261231


def aligned(file,p,exposure=True):
    f=pd.read_parquet(file).set_index("IDpol").sort_index()
    if not f.index.is_unique or f.index.hasnans:
        raise ValueError(f"Duplicate or missing contract ID in {file}")
    pd.testing.assert_index_equal(f.index,p.index,exact=False)
    if exposure:
        np.testing.assert_array_equal(f.Exposure,p.Exposure)
    return f


def joined(p,dev):
    m=aligned(OUT/"holdout_predictions.parquet",p)
    assert len(p)==135598 and not p.index.isin(dev.index).any()
    glm=aligned(P2/"holdout_predictions.parquet",p)
    rate=aligned(P2/"credibility/holdout_rate_predictions.parquet",p)
    for pred in [glm,rate]:
        np.testing.assert_allclose(pred.expected_pure_premium*p.Exposure,pred.expected_loss,rtol=1e-12)
    np.testing.assert_allclose(rate[RATE],rate.expected_pure_premium,rtol=1e-12)
    np.testing.assert_allclose(glm.annual_claim_frequency*glm.expected_claim_severity,glm.expected_pure_premium)
    m["constant"]=dev.ClaimAmountTotal.sum()/dev.Exposure.sum()
    m[GLM]=glm.expected_pure_premium
    m[RATE]=rate[RATE]
    m["glm_frequency"]=glm.annual_claim_frequency
    m["glm_severity"]=glm.expected_claim_severity
    for name in BENCH:
        m[name+"_loss"]=m[name]*p.Exposure
    # Verify Project 2 against the existing independent score files.
    prior=pd.read_csv(P2/"credibility/comparison.csv").query('sample=="holdout"').set_index("method")
    for name in BENCH:
        s=metrics(p,m[name])
        for field,orig in [("expected","expected_loss"),("actual","actual_loss"),("oe","pure_premium_oe"),
                           ("deviance","tweedie_p1_5_deviance_per_policy_year"),("mae","loss_mae_per_policy_year")]:
            np.testing.assert_allclose(s[field],prior.loc[name,orig],rtol=1e-9)
    np.testing.assert_allclose([metrics(p,m[n])["deviance"] for n in BENCH],
                               [107.5967090707,89.9707145590,89.1882998210],rtol=1e-10)
    return m


def contrasts(selected):
    # Differences are always left minus right. Primary contrasts are fixed before comparison.
    for a in NAMES:
        for b in BENCH:
            yield ("primary" if a in selected and b in [GLM,RATE] else "benchmark"),a,b
    for f in FAMILIES:
        for v in VIEWS:
            yield "route",f"{f}_{v}_direct",f"{f}_{v}_split"
        for r in ROUTES:
            yield "information",f"{f}_full_{r}",f"{f}_bands_{r}"
    for v in VIEWS:
        for r in ROUTES:
            yield "learner",f"mlp_{v}_{r}",f"lgb_{v}_{r}"
    yield "representatives",selected[1],selected[0]


def bootstrap(p,m,selected):
    y,e=p.ClaimAmountTotal.to_numpy(),p.Exposure.to_numpy()
    names=ALL
    terms=[e,y]
    for a in names:
        d,ae=errors(y,e,m[a])
        terms.extend([d,ae,m[a+"_loss"].to_numpy()])
    matrix=np.column_stack(terms)
    rng=np.random.default_rng(BOOT_SEED)
    # Counts per original ID are exactly equivalent to repeated rows, shared by all models.
    total=np.empty((REPEATS+1,len(terms)))
    total[0]=matrix.sum(axis=0)
    for start in range(1,REPEATS+1,32):
        rows=total[start:start+32]
        idx=rng.integers(0,len(p),size=(len(rows),len(p)),dtype=np.int32)
        counts=np.stack([np.bincount(ids,minlength=len(p)) for ids in idx]).astype(float)
        rows[:]=counts@matrix
    series={}
    for i,a in enumerate(names):
        d,err,expected=total[:,2+3*i:5+3*i].T
        series[a]={"deviance":d/total[:,0],"mae":err/total[:,0],"oe":total[:,1]/expected}
    def interval(v):
        lo,hi=np.quantile(v[1:],[.025,.975])
        return dict(estimate=v[0],low=lo,high=hi,bootstrap_sd=v[1:].std(ddof=1))
    summary=[dict(model=a,metric=k,**interval(v)) for a in names for k,v in series[a].items()]
    csv(pd.DataFrame(summary),"model_intervals.csv")
    rows=[]
    for contrast,a,b in contrasts(selected):
        for metric in ["deviance","mae","oe"]:
            diff=series[a][metric]-series[b][metric]
            ci=interval(diff)
            rows.append(dict(contrast=contrast,left=a,right=b,metric=metric,**ci,
                             includes_zero=bool(ci["low"]<=0<=ci["high"])))
    csv(pd.DataFrame(rows),"paired_differences.csv")
    pd.DataFrame({a+"_"+metric:v[1:] for a in names for metric,v in series[a].items()}).to_parquet(
        OUT/"paired_draws.parquet",index=False)
    return [x for x in rows if x["contrast"]=="primary" and x["metric"]=="deviance"]


def diagnostics(dev,p,oof,m):
    grouped=cell(dev)
    counts=dev.ClaimNb.groupby(grouped).sum()
    train_counts=grouped.map(counts)-dev.ClaimNb.groupby([grouped,dev.fold]).transform("sum")
    hcell=cell(p)
    assert len(counts)==35 and set(hcell)==set(counts.index)
    limits=[0,30/365,.25,.5,1,1.0000001,np.inf]
    labels=["<30d","30d-<0.25","0.25-<0.5","0.5-<1","1",">1"]
    rows=[]
    for tag,pol,x,grp,fit_counts,names in [
        ("development_oof",dev,oof,grouped,train_counts,NAMES),
        ("holdout",p,m,hcell,hcell.map(counts),ALL)]:
        sparse=fit_counts.lt(50)
        for cut,groups in [
            ("cell",grp),("sparse",sparse.map({True:"<50",False:">=50"})),
            ("exposure",pd.cut(pol.Exposure,limits,right=False,labels=labels)),
            ("fold_cell",pol.fold.astype(str)+" / "+grp if tag=="development_oof" else None)]:
            if groups is None:
                continue
            for level,indices in pol.groupby(groups,observed=True).indices.items():
                sub=pol.iloc[indices]
                fc=fit_counts.iloc[indices]
                a=x.iloc[indices]
                for model in names:
                    rows.append(dict(sample=tag,grouping=cut,level=level,model=model,
                                     train_claims_min=int(fc.min()),train_claims_max=int(fc.max()),
                                     sparse_contracts=int((fc<50).sum()),**metrics(sub,a[model])))
    out=pd.DataFrame(rows)
    csv(out,"group_diagnostics.csv")
    cells=out[(out["sample"]=="holdout")&(out.grouping=="cell")].copy()
    cells["sparse"]=cells.train_claims_max<50
    cells[["driver_age","bonus_malus"]]=cells.level.str.split(" / ",expand=True)
    csv(cells,"holdout_cells.csv")
    rows=[]
    for name in ALL:
        # Equal-score contracts stay together even when a quantile cut has ties.
        q=pd.qcut(m[name],10,duplicates="drop",labels=False).fillna(0).astype(int)
        for i,indices in p.groupby(q).indices.items():
            s=m[name].iloc[indices]
            rows.append(dict(model=name,bin=i+1,min_score=s.min(),max_score=s.max(),**metrics(p.iloc[indices],s)))
    csv(pd.DataFrame(rows),"holdout_calibration.csv")


def influence(p,cl,dc,m):
    cap=dc.ClaimAmount.quantile(.999)
    excess=(cl.ClaimAmount-cap).clip(lower=0)
    layers=pd.DataFrame({"excess":excess,"above":excess.gt(0).astype(int),
                         "limited":cl.ClaimAmount-excess}).groupby(cl.IDpol).sum().reindex(p.index,fill_value=0)
    np.testing.assert_allclose(layers.limited+layers.excess,p.ClaimAmountTotal,atol=1e-7)
    layers["exposure"]=p.Exposure
    layers["claims"]=p.ClaimNb
    by_group=layers.groupby(cell(p)).sum()
    by_group.loc["all"]=layers.sum()
    by_group["cap"]=cap
    by_group["loss"]=by_group.limited+by_group.excess
    by_group["excess_share"]=by_group.excess/by_group.loss
    by_group["dev_excess_per_year"]=(dc.ClaimAmount-cap).clip(lower=0).sum()/read_exposure()
    csv(by_group.rename_axis("cell").reset_index(),"loss_layers.csv")
    largest=cl.nlargest(2,"ClaimAmount")
    stress={"all":p.ClaimAmountTotal,"cap_actual_only":layers.limited}
    for i in (1,2):
        removed=largest.iloc[:i].groupby("IDpol").ClaimAmount.sum().reindex(p.index,fill_value=0)
        stress[f"subtract_{i}_claims"]=(p.ClaimAmountTotal-removed).clip(lower=0)
    rows=[]
    for scenario,loss in stress.items():
        altered=p.assign(ClaimAmountTotal=loss)
        for model in ALL:
            rows.append(dict(scenario=scenario,model=model,subtracted=p.ClaimAmountTotal.sum()-loss.sum(),
                             **metrics(altered,m[model])))
    stress_df=pd.DataFrame(rows)
    stress_df["rank_D"]=stress_df.groupby("scenario").deviance.rank(method="min")
    stress_df["gap_vs_glm"]=stress_df.deviance-stress_df.scenario.map(
        stress_df[stress_df.model==GLM].set_index("scenario").deviance)
    csv(stress_df,"large_loss_stress.csv")
    # Exact change in D(model)-D(GLM) attributable to the excess of each individual claim.
    factors=4*(1/np.sqrt(m[ALL].to_numpy())-1/np.sqrt(m[[GLM]].to_numpy()))/p.Exposure.sum()
    impact=pd.DataFrame(factors,index=p.index,columns=ALL)
    contributions=[]
    for row in cl.loc[excess>0].sort_values("ClaimAmount",ascending=False).itertuples():
        for name in ALL:
            coeff=impact.loc[row.IDpol,name]
            contributions.append(dict(source_row=row.SourceClaimRow,IDpol=row.IDpol,model=name,
                cell=cell(p.loc[[row.IDpol]]).iloc[0],claim=row.ClaimAmount,premium=m.loc[row.IDpol,name],
                excess_d_gap_vs_glm=coeff*(row.ClaimAmount-cap),claim_d_gap_vs_glm=coeff*row.ClaimAmount))
    contrib=pd.DataFrame(contributions)
    csv(contrib,"tail_contributions.csv")
    gap=stress_df.pivot(index="model",columns="scenario",values="gap_vs_glm")
    np.testing.assert_allclose(gap["all"]-gap.cap_actual_only,
                               contrib.groupby("model").excess_d_gap_vs_glm.sum(),atol=1e-9)


def read_exposure():
    from data3 import read_json
    return read_json(OUT/"input_audit.json")["total_exposure"]


def compare():
    lock=check_lock()
    dev,dc=sample(outcomes=True)
    p,cl=sample("holdout",outcomes=True)
    m=joined(p,dev)
    selected=[lock["selected"][f] for f in FAMILIES]
    oof=aligned(OUT/"development_oof.parquet",dev)
    table=pd.DataFrame([dict(model=n,selected=n in selected,**metrics(p,m[n])) for n in ALL])
    csv(table,"holdout_scores.csv")
    print(table[["model","deviance","mae","oe"]].to_string(index=False),flush=True)
    components=[]
    for name in [GLM]+[n for n in NAMES if n.endswith("_split")]:
        prefix="glm_" if name==GLM else name[:-5]
        components.append(dict(model=name,**component_scores(p,cl,m[prefix+"frequency"],m[prefix+"severity"])))
    csv(pd.DataFrame(components),"holdout_components.csv")
    seeds=aligned(OUT/"holdout_predictions_seeds.parquet",p,False)
    csv(pd.DataFrame(seed_scores(p,seeds,"holdout")),"holdout_seeds.csv")
    m.assign(ClaimNb=p.ClaimNb,ClaimAmountTotal=p.ClaimAmountTotal,cell=cell(p)).reset_index().to_parquet(
        OUT/"comparison_by_policy.parquet",index=False,compression="zstd")
    diagnostics(dev,p,oof,m)
    influence(p,cl,dc,m)
    primary=bootstrap(p,m,selected)
    save_json(OUT/"comparison_settings.json",dict(lock=digest(OUT/"selection.json"),repetitions=REPEATS,
              seed=BOOT_SEED,unit="IDpol",method="paired percentile 95%, pointwise, fixed models",
              primary=primary,baseline_sha256={str(f.relative_to(P2)):digest(f) for f in [
                  P2/"holdout_predictions.parquet",P2/"credibility/holdout_rate_predictions.parquet",
                  P2/"credibility/comparison.csv"]}))
    print(pd.DataFrame(primary).to_string(index=False))


if __name__=="__main__":
    compare()
