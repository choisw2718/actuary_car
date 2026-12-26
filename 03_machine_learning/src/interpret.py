"""Post-selection descriptive perturbations. No predictions are re-fitted."""
from data3 import (OUT, FEATURES, CATS, FAMILIES, read_json, save_json, sample,
                   csv, metrics, encode, digest)
from learners import predict_component
from train import key
from freeze import check_lock
from compare import aligned
import numpy as np
import pandas as pd

REPEATS=5
SEED=260317
N_PROFILE=12000


def columns(spec,family):
    offset=0
    spans={}
    for col,info in spec["fields"].items():
        n=len(info["levels"]) if "levels" in info and family=="mlp" else 1
        spans[col]=slice(offset,offset+n)
        offset+=n
    return spans


def predict(bundle,X,route):
    def run(t):
        return predict_component(bundle["models"][t],X).mean(axis=0)
    return run("direct") if route=="direct" else run("frequency")*run("severity")


def importance(p,m,selected):
    # Identical permutations across learners. Shuffle one whole factor, including its dummy columns.
    rows=[]
    for f in FAMILIES:
        name=selected[f]
        model=read_json(key(f,"full",0))
        route=name.split("_")[-1]
        X,_=encode(p,model["preprocessor"],f)
        spans=columns(model["preprocessor"],f)
        np.testing.assert_allclose(predict(model,X,route),m[name],rtol=1e-7)
        baseline=metrics(p,m[name])
        rng=np.random.default_rng(SEED)
        work=X.copy()
        for j in range(REPEATS):
            ids=rng.permutation(len(p))
            for col in FEATURES:
                span=spans[col]
                work[:,span]=X[ids,span]
                permuted=metrics(p,predict(model,work,route))
                rows.append(dict(model=name,feature=col,repeat=j+1,
                        delta_D=permuted["deviance"]-baseline["deviance"],
                        delta_MAE=permuted["mae"]-baseline["mae"]))
                work[:,span]=X[:,span]
        print("Permutation scores",name,flush=True)
    raw=pd.DataFrame(rows)
    csv(raw,"permutation_repeats.csv")
    summary=raw.groupby(["model","feature"]).agg(mean_change=("delta_D","mean"),sd_shuffle=("delta_D","std"),
                  min_change=("delta_D","min"),max_change=("delta_D","max"),mean_mae=("delta_MAE","mean"))
    csv(summary.reset_index().sort_values(["model","mean_change"],ascending=[True,False]),
        "permutation_importance.csv")


def profiles(p,dev,selected):
    idx=np.random.default_rng(SEED+1).choice(len(p),N_PROFILE,replace=False)
    ref=p.iloc[idx]
    grid={"DrivAge":[18,20,22,24,25,28,30,35,40,45,50,55,60,65,70,75,80,85],
          "VehAge":[0,1,2,3,4,5,6,8,10,12,15,18,20,25,30],
          "BonusMalus":[50,51,55,60,65,70,75,80,85,90,95,100,101,110,120,130,150],
          "Density":[1,10,30,50,100,200,500,1000,2000,3000,5000,10000,20000,27000],
          "VehPower":sorted(dev.VehPower.unique())}
    grid.update({c:sorted(dev[c].astype(str).unique()) for c in CATS})
    rows=[]
    for f in FAMILIES:
        name=selected[f]
        route=name.split("_")[-1]
        model=read_json(key(f,"full",0))
        spec=model["preprocessor"]
        X,_=encode(ref,spec,f)
        spans=columns(spec,f)
        avg=lambda x:np.average(x,weights=ref.Exposure)
        baseline=avg(predict(model,X,route))
        for col,values in grid.items():
            span=spans[col]
            grid_rows=pd.concat([ref.iloc[:1]]*len(values),ignore_index=True)
            grid_rows[col]=values
            codes=encode(grid_rows,spec,f)[0][:,span]
            work=X.copy()
            counts=dev[col].astype(str).value_counts() if col in CATS else dev[col].value_counts()
            for value,code in zip(values,codes):
                work[:,span]=code
                value_mu=avg(predict(model,work,route))
                rows.append(dict(model=name,feature=col,level=value,exposure_weighted_premium=value_mu,
                                 baseline=baseline,relative=value_mu/baseline,dev_exact_count=int(counts.get(value,0))))
    csv(pd.DataFrame(rows),"partial_dependence.csv")


def main():
    lock=check_lock()
    p,_=sample("holdout",True)
    dev=sample()
    m=aligned(OUT/"holdout_predictions.parquet",p)
    importance(p,m,lock["selected"])
    profiles(p,dev,lock["selected"])
    save_json(OUT/"interpretation_settings.json",dict(lock=digest(OUT/"selection.json"),
              permutation_seed=SEED,repeats=REPEATS,permutation_population=len(p),
              profile_seed=SEED+1,profile_n=N_PROFILE,models=lock["selected"],
              profile_weight="Exposure",interpretation="Marginal associations only. Factor dependence is not preserved."))


if __name__=="__main__":
    main()
