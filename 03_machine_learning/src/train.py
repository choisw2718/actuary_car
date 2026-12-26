"""Nested development fits. Fold zero denotes the full development refit."""
from data3 import (FAMILIES, VIEWS, TARGETS, MODELS, HERE, OUT, sample, digest,
                   matrix_spec, encode, read_json, save_json, metrics, sha256)
from learners import (BUDGET, LIMITS, PATIENCE, objective_data, fit_component,
                      predict_component, predict_all)
import numpy as np
import argparse
import time
from itertools import product


def signature():
    files=[HERE/"src"/f for f in ("data3.py","learners.py","train.py")]
    files.extend([HERE/"requirements.txt",OUT/"input_audit.json"])
    return sha256("".join(map(digest,files)).encode()).hexdigest()


def key(family,view,fold):
    return MODELS/f"{family}_{view}_{fold}.json"


def subset(cl,pol):
    return cl.loc[cl.IDpol.isin(pol.index)]


def split_inner(base,k):
    rng=np.random.default_rng(41037+k)
    mask=np.zeros(len(base),bool)
    mask[rng.permutation(len(base))[:len(base)//5]]=True
    return base.loc[~mask],base.loc[mask]


def tune(family,view,fit,valid,fit_cl,val_cl):
    spec=matrix_spec(fit,view)
    X,cats=encode(fit,spec,family)
    V,_=encode(valid,spec,family)
    results={}
    for t in TARGETS:
        tr=objective_data(X,fit,fit_cl,t)
        va=objective_data(V,valid,val_cl,t)
        results[t]=[]
        for i in range(len(BUDGET[family])):
            t0=time.perf_counter()
            comp=fit_component(tr,va,family,view,t,cats,i)
            pred=predict_component(comp,V).mean(axis=0)
            results[t].append((pred,comp["steps"],time.perf_counter()-t0))
    rows=[]
    chosen={}
    for route,ts in [("direct",["direct"]),("split",["frequency","severity"])]:
        trials=[]
        for inds in product(range(len(BUDGET[family])),repeat=len(ts)):
            candidate={t:dict(candidate=i,steps=results[t][i][1]) for t,i in zip(ts,inds)}
            pred=np.prod([results[t][i][0] for t,i in zip(ts,inds)],axis=0)
            s=metrics(valid,pred)
            trials.append(dict(route=route,config=candidate,deviance=s["deviance"],mae=s["mae"],oe=s["oe"]))
        winner=min(trials,key=lambda r:(r["deviance"],r["mae"]))
        for row in trials:
            row["chosen"]=row is winner
        chosen.update(winner["config"])
        rows.extend(trials)
    costs={t:[v[2] for v in results[t]] for t in TARGETS}
    return chosen,rows,costs


def fit_bundle(base,cl,family,view,chosen):
    spec=matrix_spec(base,view)
    X,cats=encode(base,spec,family)
    models={}
    for t in TARGETS:
        cfg=chosen[t]
        models[t]=fit_component(objective_data(X,base,cl,t),None,family,view,t,cats,
                                cfg["candidate"],cfg["steps"])
    return dict(family=family,preprocessor=spec,models=models)


def idhash(pol):
    return sha256(pol.index.to_numpy(dtype="<i8").tobytes()).hexdigest()


def train(family,resume=False):
    dev,claims=sample(outcomes=True)
    sig=signature()
    for k in [1,2,3,4,5,0]:
        base=dev[dev.fold!=k]
        cl=subset(claims,base)
        fit,valid=split_inner(base,k)
        fit_cl,val_cl=subset(cl,fit),subset(cl,valid)
        assert len(fit_cl)+len(val_cl)==len(cl) and not fit.index.isin(valid.index).any()
        sizes=dict(training=len(base),claims=len(cl),inner_train=len(fit),inner_valid=len(valid),
                   inner_claims=len(fit_cl),valid_claims=len(val_cl),training_sha=idhash(base),
                   inner_train_sha=idhash(fit),inner_valid_sha=idhash(valid))
        for view in (["full","no_bonus","bands"] if k else VIEWS):
            file=key(family,view,k)
            if resume and file.exists() and read_json(file)["signature"]==sig:
                print("Cached",file.name,flush=True)
                continue
            t0=time.perf_counter()
            if view=="no_bonus":
                chosen=read_json(key(family,"full",k))["choice"]
                rows,costs=[],{}
            else:
                chosen,rows,costs=tune(family,view,fit,valid,fit_cl,val_cl)
            t1=time.perf_counter()
            bundle=fit_bundle(base,cl,family,view,chosen)
            bundle.update(signature=sig,fold=k,view=view,choice=chosen,search=rows,sizes=sizes,
                          search_seconds=t1-t0,refit_seconds=time.perf_counter()-t1,component_seconds=costs,
                          budget=BUDGET[family],limit=LIMITS[family],patience=PATIENCE[family])
            save_json(file,bundle)
            small=base.iloc[:128]
            left=predict_all(bundle,small)[0]
            right=predict_all(read_json(file),small)[0]
            for name in left:
                np.testing.assert_array_equal(left[name],right[name])
            print(file.stem,round(time.perf_counter()-t0,1),"s",chosen,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--family",choices=FAMILIES,required=True)
    parser.add_argument("--resume",action="store_true")
    opt=parser.parse_args()
    train(opt.family,opt.resume)
