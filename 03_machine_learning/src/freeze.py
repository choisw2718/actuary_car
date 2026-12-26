"""Select on pooled OOF predictions, then write and lock prospective scores."""
from data3 import (FAMILIES, SEEDS, VIEWS, ROUTES, NAMES, OUT, HERE, DATA, TARGETS, sample,
                   features, read_json, save_json, digest, metrics, component_scores, csv, matrix_spec)
from learners import predict_all, BUDGET, LIMITS, PATIENCE
from train import signature, key, idhash, split_inner
import numpy as np
import pandas as pd
import lightgbm as lgb
import platform
import json


def choose(scores):
    ranked={s["model"]:(s["deviance"],s["mae"],s["model"].endswith("_split")) for s in scores}
    return {f:min([f"{f}_full_{r}" for r in ROUTES],key=ranked.get) for f in FAMILIES}


def provenance():
    audit=read_json(OUT/"input_audit.json")
    assert all(digest(DATA/f)==h for f,h in audit["sha256"].items())
    return {"input":audit,"signature":signature(),"versions":dict(python=platform.python_version(),
            numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__),
            "program_sha256":{n:digest(HERE/"src"/n) for n in ["data3.py","learners.py","train.py","freeze.py"]},
            "budget":BUDGET,"limits":LIMITS,"patience":PATIENCE,"mlp_seeds":SEEDS,
            "model_sha256":{},"data_sha256":{}}


def check_lock():
    lock=read_json(OUT/"selection.json")
    assert lock["signature"]==signature()
    for directory,group in [(OUT,"data_sha256"),(OUT/"models","model_sha256"),(HERE/"src","program_sha256")]:
        for name,h in lock[group].items():
            if digest(directory/name)!=h:
                raise ValueError(f"Frozen run mismatch: {name}")
    assert len(lock["model_sha256"])==34 and len(lock["data_sha256"])==4
    return lock


def score_fold(dev,k,p,manifest,log,search):
    train=dev.loc[dev.fold!=k]
    inner,valid=split_inner(train,k)
    check=[idhash(x) for x in (train,inner,valid)]
    assert not train.index.isin(p.index).any()
    result=p[["Exposure","fold"]].copy()
    seeds={}
    for view in VIEWS+(["no_bonus"] if k else []):
        spec=matrix_spec(train,view)
        for family in FAMILIES:
            path=key(family,view,k)
            bundle=read_json(path)
            meta=dict(fold=k,view=view,family=family)
            assert all(bundle[x]==v for x,v in meta.items()) and bundle["signature"]==manifest["signature"]
            assert bundle["preprocessor"]==spec and spec["cols"]==features(view)
            size=bundle["sizes"]
            assert [size[x+"_sha"] for x in ("training","inner_train","inner_valid")]==check
            assert size["claims"]==int(train.ClaimNb.sum())
            assert size["inner_claims"]==int(inner.ClaimNb.sum())
            if view=="no_bonus":
                assert bundle["choice"]==read_json(key(family,"full",k))["choice"]
            manifest["model_sha256"][path.name]=digest(path)
            log.append({**meta,**size,"search_s":bundle["search_seconds"],"refit_s":bundle["refit_seconds"],
                        **{t+"_candidate":bundle["choice"][t]["candidate"] for t in TARGETS},
                        **{t+"_steps":str(bundle["models"][t]["steps"]) for t in TARGETS}})
            for row in bundle["search"]:
                search.append({**meta,**row,"config":json.dumps(row["config"])})
            pred,units=predict_all(bundle,p)
            prefix=f"{family}_{view}_"
            for target,v in pred.items():
                result[prefix+target]=v
                if target in ROUTES:
                    result[prefix+target+"_loss"]=v*p.Exposure
            if family=="mlp":
                for i,seed in enumerate(SEEDS):
                    seeds[f"{prefix}direct_{seed}"]=units["direct"][i]
                    seeds[f"{prefix}split_{seed}"]=units["frequency"][i]*units["severity"][i]
    return result,pd.DataFrame(seeds,index=p.index)


def persist(preds,seeds,pol,tag,manifest):
    frames=[]
    for parts,name in [(preds,tag),(seeds,tag+"_seeds")]:
        df=pd.concat(parts,verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(df.index,pol.index)
        assert np.isfinite(df.to_numpy()).all()
        if name==tag:
            np.testing.assert_array_equal(df.Exposure,pol.Exposure)
            for model in NAMES:
                assert (df[model]>0).all()
                np.testing.assert_array_equal(df[model+"_loss"],df.Exposure*df[model])
                if model.endswith("split"):
                    prefix=model[:-5]
                    np.testing.assert_array_equal(df[model],df[prefix+"frequency"]*df[prefix+"severity"])
        file=OUT/(name+".parquet")
        df.reset_index().to_parquet(file,index=False,compression="zstd")
        pd.testing.assert_frame_equal(pd.read_parquet(file).set_index("IDpol"),df,check_exact=True)
        manifest["data_sha256"][file.name]=digest(file)
        frames.append(df)
    return frames


def seed_scores(p,seeds,tag):
    rows=[]
    for name in seeds:
        model,seed=name.rsplit("_",1)
        rows.append(dict(sample=tag,model=model,seed=int(seed),**metrics(p,seeds[name])))
    return rows


def development_scores(dev,cl,oof):
    scores=[]
    parts=[]
    names=NAMES+[f"{f}_no_bonus_{r}" for f in FAMILIES for r in ROUTES]
    for k in [0,1,2,3,4,5]:
        p=dev if k==0 else dev[dev.fold==k]
        c=cl[cl.IDpol.isin(p.index)]
        a=oof.loc[p.index]
        for model in names:
            scores.append(dict(model=model,fold=k,**metrics(p,a[model])))
            if model.endswith("_split"):
                parts.append(dict(model=model,fold=k,**component_scores(p,c,a[model[:-5]+"frequency"],
                                                                       a[model[:-5]+"severity"])))
    csv(pd.DataFrame(scores),"development_scores.csv")
    csv(pd.DataFrame(parts),"development_components.csv")
    return [s for s in scores if s["fold"]==0 and s["model"] in NAMES]


def freeze():
    manifest=provenance()
    dev,cl=sample(outcomes=True)
    preds,seeds,log,search=[],[],[],[]
    for k in range(1,6):
        p=dev.loc[dev.fold==k]
        a,b=score_fold(dev,k,p,manifest,log,search)
        preds.append(a)
        seeds.append(b)
        print("OOF",k,len(a),flush=True)
    oof,unit=persist(preds,seeds,dev,"development_oof",manifest)
    scores=development_scores(dev,cl,oof)
    csv(pd.DataFrame(seed_scores(dev,unit,"development_oof")),"development_seeds.csv")
    manifest.update(rule=["full only","pooled OOF Tweedie p=1.5","exposure MAE","direct first"],
                    scores=scores,selected=choose(scores))
    print("Development choices",manifest["selected"],flush=True)
    # Outcome-free holdout input only. No Project 2 reads occur in this program.
    hold=sample("holdout")
    assert not {"ClaimNb","ClaimAmountTotal"}.intersection(hold.columns)
    a,b=score_fold(dev,0,hold,manifest,log,search)
    persist([a],[b],hold,"holdout_predictions",manifest)
    csv(pd.DataFrame(log),"training_log.csv")
    csv(pd.DataFrame(search),"inner_search.csv")
    save_json(OUT/"selection.json",manifest)
    print("Frozen",check_lock()["data_sha256"],flush=True)


if __name__=="__main__":
    freeze()
