"""Use the frozen final bundles on a new policy file with no outcome columns required."""
from data3 import OUT, FAMILIES, VIEWS, NAMES, FEATURES, CATS, read_json, digest
from train import key
from learners import predict_all
import pandas as pd
import numpy as np
from pathlib import Path
import argparse


def score(frame,models=None):
    lock=read_json(OUT/"selection.json")
    if models is None:
        models=list(lock["selected"].values())
    if not set(models).issubset(NAMES) or not models:
        raise ValueError("Unknown or empty model list")
    if frame.empty or frame.IDpol.isna().any() or not frame.IDpol.is_unique:
        raise ValueError("Supply at least one policy with unique, nonmissing IDpol")
    df=frame.copy()
    for col in ["Exposure",*FEATURES]:
        if col in frame and col not in CATS:
            df[col]=pd.to_numeric(frame[col],errors="raise")
    result=df[["IDpol","Exposure"]].copy()
    for family in FAMILIES:
        for view in VIEWS:
            prefix=f"{family}_{view}_"
            requested=[n for n in models if n.startswith(prefix)]
            if not requested:
                continue
            path=key(family,view,0)
            if digest(path)!=lock["model_sha256"][path.name]:
                raise ValueError("Final model file differs from selected run")
            bundle=read_json(path)
            pred,_=predict_all(bundle,df)
            for n in requested:
                route=n.split("_")[-1]
                result[n]=pred[route]
                result[n+"_loss"]=pred[route]*df.Exposure
                if not np.isfinite(result[n+"_loss"]).all():
                    raise ValueError("Invalid expected loss")
                if route=="split":
                    result[prefix+"frequency"]=pred["frequency"]
                    result[prefix+"severity"]=pred["severity"]
            for col,info in bundle["preprocessor"]["fields"].items():
                if "levels" in info:
                    result[col+"_unseen"]=~df[col].astype(str).isin(info["levels"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--models",choices=NAMES,nargs="+",default=None)
    parser.add_argument("--all",action="store_true")
    opt=parser.parse_args()
    if opt.output.exists() or opt.output.suffix.lower() not in (".csv",".parquet"):
        parser.error("Provide a new .csv or .parquet output path")
    frame=pd.read_parquet(opt.input) if opt.input.suffix.lower()==".parquet" else pd.read_csv(opt.input)
    result=score(frame,NAMES if opt.all else opt.models)
    if opt.output.suffix.lower()==".parquet":
        result.to_parquet(opt.output,index=False)
    else:
        result.to_csv(opt.output,index=False,encoding="utf-8-sig")
