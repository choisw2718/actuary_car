"""Independent numeric checks on saved data, models, training losses and scores."""
from data3 import (NAMES, FEATURES, CUTS, SEEDS, OUT, sample, csv, save_json, read_json,
                   digest, bands, cell, matrix_spec, encode, metrics, errors)
from learners import gradients, score_loss, initialize, forward, collapse
from compare import ALL, BENCH, GLM, RATE, P2, REPEATS, aligned, check_lock
from freeze import choose
from predict import score
import numpy as np
import pandas as pd


def check_gradients():
    rng=np.random.default_rng(2027)
    X=rng.normal(size=(11,5))
    params=initialize(5,4,rng,np.float64)
    w=rng.uniform(.2,1.5,len(X))
    w/=w.mean()
    y=rng.random(len(X))**2
    reg=.002
    worst=0.
    for power in (1.,1.5,2.):
        def loss():
            penalty=reg*sum((params[i]**2).sum() for i in [0,2])/2
            return score_loss(y,w,forward(X,params)[1],power)+penalty
        grads=gradients(X,y,w,params,power,reg)
        for p,g in zip(params,grads):
            for i in np.ndindex(p.shape):
                base=p[i]
                p[i]=base+1e-5
                high=loss()
                p[i]=base-1e-5
                low=loss()
                p[i]=base
                worst=max(worst,abs((high-low)/2e-5-g[i]))
    assert worst<1e-7
    return worst


def check_preprocessing(dev):
    schema=read_json(P2/"baseline_model.json")
    assert schema["assignment_sha256"]==read_json(OUT/"input_audit.json")["split"]
    assert {f["column"]:(f["edges"][:-1],f["levels"]) for f in schema["features"]}==CUTS
    spec=matrix_spec(dev,"bands")
    X,_=encode(dev,spec,"lgb")
    b=bands(dev)
    for i,col in enumerate(CUTS):
        np.testing.assert_array_equal(X[:,i],b[col].cat.codes)
    # Verify the sufficient-statistic reduction for repeated one-hot patterns.
    x,_=encode(dev.iloc[:12000],spec,"mlp")
    w=dev.Exposure.iloc[:len(x)].to_numpy()
    y=dev.ClaimAmountTotal.iloc[:len(x)].to_numpy()/w
    xx,yy,ww=collapse((x,y,w))
    model=np.random.default_rng(442).normal(0,.2,(x.shape[1],))
    for power in [1.,1.5,2.]:
        np.testing.assert_allclose(score_loss(y,w,np.exp(x@model),power),
                                   score_loss(yy,ww,np.exp(xx@model),power),rtol=1e-10)


def alternative_metrics(pol,rate):
    y=pol.ClaimAmountTotal.to_numpy()
    e=pol.Exposure.to_numpy()
    mu=np.asarray(rate)
    # Expanded unit deviance at p=1.5, independent of errors().
    d=4*(y/np.sqrt(mu)-2*np.sqrt(y*e)+e*np.sqrt(mu))
    return [d.sum()/e.sum(),np.average(abs(y/e-mu),weights=e),y.sum()/np.dot(e,mu)]


def check_predictions(p,hold):
    fresh=score(p.reset_index()[["IDpol","Exposure",*FEATURES]],NAMES)
    fresh=fresh.set_index("IDpol")
    for n in fresh:
        if not n.endswith("_unseen"):
            np.testing.assert_array_equal(fresh[n],hold[n])
    demo=p.reset_index().iloc[:32].copy()
    clean=score(demo,NAMES)
    demo["ClaimNb"]=999
    demo["ClaimAmountTotal"]=1e10
    demo["Exposure"]*=.5
    changed=score(demo,NAMES)
    for n in NAMES:
        np.testing.assert_array_equal(changed[n],clean[n])
        np.testing.assert_array_equal(changed[n+"_loss"],clean[n+"_loss"]*.5)
    for bad in [demo.assign(Exposure=0),demo.assign(IDpol=0),demo.assign(DrivAge=np.nan),demo.drop(columns="Region")]:
        try:
            score(bad,NAMES)
        except ValueError:
            continue
        raise AssertionError("Invalid data accepted")
    unknown=score(demo.assign(Region="NEW"),NAMES)
    assert unknown.Region_unseen.all() and np.isfinite(unknown[NAMES].to_numpy()).all()
    return {c:int(fresh[c].sum()) for c in fresh if c.endswith("_unseen")}


def check_tables(dev,p,cl,lock):
    oof=aligned(OUT/"development_oof.parquet",dev)
    hold=aligned(OUT/"holdout_predictions.parquet",p)
    combined=aligned(OUT/"comparison_by_policy.parquet",p)
    np.testing.assert_array_equal(oof.fold,dev.fold)
    np.testing.assert_array_equal(combined.ClaimAmountTotal,p.ClaimAmountTotal)
    np.testing.assert_array_equal(combined.ClaimNb,p.ClaimNb)
    assert len(cl)==5250 and len(oof)==542393 and len(hold)==135598
    assert set(hold.columns)==set(["Exposure","fold"]+NAMES+[n+"_loss" for n in NAMES]+
            [n[:-5]+t for n in NAMES if n.endswith("_split") for t in ["frequency","severity"]])
    assert not dev.index.intersection(p.index).size
    unseen=check_predictions(p,hold)
    scores=pd.read_csv(OUT/"development_scores.csv").query("fold==0").set_index("model")
    table=pd.read_csv(OUT/"holdout_scores.csv").set_index("model")
    assert set(table.index)==set(ALL) and len(scores)==12
    assert choose(lock["scores"])==lock["selected"]
    for q,a,s in [(dev,oof,scores),(p,combined,table)]:
        for n in s.index:
            np.testing.assert_allclose(alternative_metrics(q,a[n]),s.loc[n,["deviance","mae","oe"]].to_numpy(float),
                                       rtol=1e-9)
            np.testing.assert_array_equal(a[n]*q.Exposure,a[n+"_loss"])
            assert (a[n]>0).all() and np.isfinite(a[n]).all()
    assert set(table[table.selected].index)==set(lock["selected"].values())
    headline=pd.read_csv(OUT/"model_comparison.csv").set_index("model")
    np.testing.assert_allclose(headline.loc[ALL,"holdout_deviance"],table.loc[ALL,"deviance"],rtol=1e-10)
    np.testing.assert_allclose(headline.loc[NAMES,"oof_deviance"],scores.loc[NAMES,"deviance"],rtol=1e-10)
    components=pd.read_csv(OUT/"holdout_components.csv").set_index("model")
    glm=pd.read_csv(P2/"baseline_metrics.csv").query('sample=="holdout"').set_index("model").loc[GLM]
    np.testing.assert_allclose(components.loc[GLM,["poisson","gamma","frequency_oe","severity_oe"]],
            glm[["poisson_deviance_per_policy_year","mean_gamma_deviance","frequency_oe","severity_oe"]].to_numpy(float),
            rtol=1e-8)
    bridge=pd.read_csv(OUT/"frequency_severity_gap.csv").query('cell=="all"').set_index("model")
    np.testing.assert_allclose(bridge.frequency_gap+bridge.severity_gap,headline.loc[bridge.index,"holdout_gap"])
    for f in ["01_comparison","02_large_losses","03_cells","04_effects"]:
        from PIL import Image
        with Image.open(OUT/"figures"/(f+".png")) as pic:
            assert pic.width>=1200 and pic.height>=700
            pic.verify()
    for t in ["development","holdout"]:
        seeds=pd.read_csv(OUT/(t+"_seeds.csv"))
        assert set(seeds.seed)==set(SEEDS) and seeds.groupby("model").size().eq(3).all()
    draws=pd.read_parquet(OUT/"paired_draws.parquet")
    pairs=pd.read_csv(OUT/"paired_differences.csv")
    assert len(draws)==REPEATS and len(pairs.query('contrast=="primary" and metric=="deviance"'))==4
    for row in pairs.itertuples():
        left,right,k=row.left,row.right,row.metric
        v=draws[left+"_"+k]-draws[right+"_"+k]
        np.testing.assert_allclose(v.quantile([.025,.975]),[row.low,row.high],atol=1e-9)
        np.testing.assert_allclose(table.at[left,k]-table.at[right,k],row.estimate,atol=1e-8)
    stress=pd.read_csv(OUT/"large_loss_stress.csv")
    previous=pd.read_csv(P2/"credibility/holdout_influence.csv")
    for i,scenario in enumerate(["all","subtract_1_claims","subtract_2_claims"]):
        prior=previous[previous.top_claims_subtracted==i].set_index("method")
        sub=stress[stress.scenario==scenario].set_index("model")
        np.testing.assert_allclose(sub.loc[BENCH,"deviance"],prior.loc[BENCH,"tweedie_p1_5_deviance_per_policy_year"])
    cells=pd.read_csv(OUT/"holdout_cells.csv")
    for n in ALL:
        block=cells[cells.model==n]
        assert len(block)==35 and block.level.is_unique and block.contracts.sum()==len(p)
        np.testing.assert_allclose(block.actual.sum(),cl.ClaimAmount.sum(),rtol=1e-10)
        np.testing.assert_allclose(block.expected.sum(),table.at[n,"expected"],rtol=1e-10)
    groups=pd.read_csv(OUT/"group_diagnostics.csv")
    byfold=groups[(groups.model==NAMES[0])&(groups.grouping=="fold_cell")].set_index("level")
    c=cell(dev)
    for k in range(1,6):
        train=dev.fold!=k
        counts=dev[train].groupby(c[train]).ClaimNb.sum()
        for name,num in counts.items():
            row=byfold.loc[str(k)+" / "+name]
            assert row.train_claims_min==num==row.train_claims_max
            assert row.sparse_contracts==(row.contracts if num<50 else 0)
    imp=pd.read_csv(OUT/"permutation_repeats.csv")
    assert len(imp)==90 and imp.groupby(["model","feature"]).size().eq(5).all()
    assert set(imp.model)==set(lock["selected"].values())
    profiles=pd.read_csv(OUT/"partial_dependence.csv")
    assert set(profiles.feature)==set(FEATURES) and (profiles.relative>0).all()
    search=pd.read_csv(OUT/"inner_search.csv")
    assert len(search)==144 and search.groupby(["family","view","fold","route"]).chosen.sum().eq(1).all()
    return unseen


def main():
    if not __debug__:
        raise RuntimeError("Do not disable Python assertions")
    lock=check_lock()
    for f in ["comparison_settings","interpretation_settings"]:
        assert read_json(OUT/(f+".json"))["lock"]==digest(OUT/"selection.json")
    cfg=read_json(OUT/"comparison_settings.json")
    assert all(digest(P2/f)==h for f,h in cfg["baseline_sha256"].items())
    from data3 import DATA
    assert all(digest(DATA/f)==h for f,h in lock["input"]["sha256"].items())
    dev,_=sample(outcomes=True)
    p,cl=sample("holdout",True)
    err=check_gradients()
    check_preprocessing(dev)
    unseen=check_tables(dev,p,cl,lock)
    info=dict(passed=True,development=len(dev),holdout=len(p),holdout_claims=len(cl),
              mlp_gradient_max_abs_error=err,unseen=unseen,matched_bands=list(CUTS),
              score_roundtrip_rows=len(p)*len(NAMES),models=len(lock["model_sha256"]),
              bootstrap_repetitions=REPEATS,selected=lock["selected"],freeze_sha256=digest(OUT/"selection.json"))
    info["script_sha256"]={f.name:digest(f) for f in sorted(OUT.parent.glob("src/*.py"))}
    info["outputs_sha256"]={str(f.relative_to(OUT)):digest(f) for f in sorted(OUT.rglob("*"))
                            if f.is_file() and f.name!="validation.json" and "models" not in f.parts}
    save_json(OUT/"validation.json",info)
    print("PASS", {k:v for k,v in info.items() if k!="outputs_sha256"})


if __name__=="__main__":
    main()
