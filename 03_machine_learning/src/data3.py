"""Project 1 -> blinded design. No Project 2 data or result dependency."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
P1 = HERE.parent / "01_data_analysis"
DATA = P1 / "data/processed"
OUT = HERE / "outputs"
MODELS = OUT / "models"
FEATURES = ["DrivAge", "VehAge", "BonusMalus", "Density", "VehPower", "VehBrand", "VehGas", "Area", "Region"]
CATS = FEATURES[5:]
CUTS = {
    "DrivAge": ([18,25,35,45,55,65,75], ["18-24","25-34","35-44","45-54","55-64","65-74","75+"]),
    "VehAge": ([0,3,6,11,16], ["0-2","3-5","6-10","11-15","16+"]),
    "BonusMalus": ([0,51,75,100,101], ["<=50","51-74","75-99","100","101+"]),
    "Density": ([0,100,500,2000], ["0-99","100-499","500-1999","2000+"])
}
FOLD_SEED = 20261229
FOLD_HASH = "229a426ab492ceac0bf51e1e172743fa97f7b2325cc0a29502cb934a4106da4b"
ASSIGNMENT_HASH = "b149cef01c5144fc526f85bf66627839652951caa7ed63df4577e7b7cc574258"
FAMILIES = ["lgb", "mlp"]
VIEWS = ["full","bands"]
ROUTES = ["direct","split"]
NAMES = [f"{a}_{b}_{c}" for a in FAMILIES for b in VIEWS for c in ROUTES]
SEEDS = [71, 193, 887]
TARGETS = ["direct","frequency","severity"]


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv(df, name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.12g", encoding="utf-8-sig")


def partition():
    split = pd.read_parquet(DATA/"policy_split.parquet")
    meta = read_json(P1/"outputs/tables/eda_sample.json")
    if sha256(split.to_csv(index=False, lineterminator="\n").encode("ascii")).hexdigest() != ASSIGNMENT_HASH \
            or meta["assignment_sha256"] != ASSIGNMENT_HASH or not split.IDpol.is_unique:
        raise ValueError("Unexpected holdout assignment")
    ids = split.loc[split.sample_role=="eda","IDpol"].sort_values()
    order = np.random.default_rng(FOLD_SEED).permutation(len(ids))
    fold = np.zeros(len(ids),dtype="int8")
    fold[order] = np.arange(len(ids))%5 + 1
    mapping = pd.Series(fold,index=ids,name="fold")
    if sha256(mapping.to_csv(lineterminator="\n").encode("ascii")).hexdigest() != FOLD_HASH:
        raise ValueError("Cross-validation assignments changed")
    return split.assign(fold=split.IDpol.map(mapping).fillna(0).astype(int)).set_index("IDpol")


def sample(role="eda", outcomes=False):
    # Only request holdout outcomes during comparison after the predictions have been frozen.
    part = partition()
    selected = part[part.sample_role==role]
    cols = ["IDpol","Exposure",*FEATURES]
    if outcomes:
        cols += ["ClaimNb","ClaimAmountTotal"]
    # Project 1 Parquet stores both roles. Project only inputs when scoring.
    pol = pd.read_parquet(DATA/"policies.parquet", columns=cols).set_index("IDpol")
    if not pol.index.is_unique or len(pol)!=len(part) or not pol.index.isin(part.index).all():
        raise ValueError("Policy identifiers do not match split")
    pol = pol.loc[selected.index].copy()
    pol["fold"] = selected.fold
    pol = pol.sort_index()
    validate_inputs(pol, FEATURES)
    if not outcomes:
        return pol
    cl = pd.read_parquet(DATA/"claims.parquet",columns=["IDpol","ClaimAmount","SourceClaimRow"])
    if not cl.IDpol.isin(part.index).all() or not cl.SourceClaimRow.is_unique:
        raise ValueError("Invalid source claim keys")
    cl = cl[cl.IDpol.isin(pol.index)].sort_values("SourceClaimRow").reset_index(drop=True)
    if not (np.isfinite(cl.ClaimAmount) & (cl.ClaimAmount>0)).all():
        raise ValueError("Invalid claim amounts")
    sums = cl.groupby("IDpol").ClaimAmount.agg(["size","sum"]).reindex(pol.index,fill_value=0)
    np.testing.assert_array_equal(sums["size"],pol.ClaimNb)
    np.testing.assert_allclose(sums["sum"],pol.ClaimAmountTotal,rtol=0,atol=1e-7)
    return pol,cl


def validate_inputs(frame, cols):
    for col in [*cols, "Exposure"]:
        if col not in frame or frame[col].isna().any():
            raise ValueError(f"Missing {col}")
        if col not in CATS:
            x = frame[col].to_numpy(float)
            lo = CUTS[col][0][0] if col in CUTS else 0
            if not np.isfinite(x).all() or (x<lo).any() or (col=="Exposure" and (x==0).any()):
                raise ValueError(f"Invalid {col}")


def bands(df):
    return pd.DataFrame({k:pd.cut(df[k],edges+[np.inf],right=False,labels=labels)
                         for k,(edges,labels) in CUTS.items()},index=df.index)


def cell(df):
    b=bands(df)
    return b.DrivAge.astype(str)+" / "+b.BonusMalus.astype(str)


def features(view):
    if view=="bands":
        return list(CUTS)
    if view=="no_bonus":
        return [x for x in FEATURES if x!="BonusMalus"]
    if view=="full":
        return FEATURES.copy()
    raise ValueError(view)


def matrix_spec(df, view):
    # Categories are learned from training values, never from Parquet dictionary metadata.
    spec={"view":view, "cols":features(view), "fields":{}}
    for col in spec["cols"]:
        if view=="bands":
            spec["fields"][col]={"edges":CUTS[col][0]}
        elif col in CATS:
            spec["fields"][col]={"levels":sorted(df[col].astype(str).unique().tolist())}
        else:
            v=np.log1p(df[col].to_numpy(float))
            spec["fields"][col]={"mean":float(v.mean()),"scale":float(v.std()) or 1.0}
    return spec


def encode(df,spec,family):
    parts=[]
    categorical=[]
    for col,info in spec["fields"].items():
        x=df[col].to_numpy()
        if "mean" in info:
            arr=x.astype(float)
            if family=="mlp":
                arr=(np.log1p(arr)-info["mean"])/info["scale"]
            parts.append(arr[:,None])
            continue
        if "edges" in info:
            codes=np.searchsorted(info["edges"],x,side="right")-1
            size=len(info["edges"])
        else:
            codes=pd.Categorical(df[col].astype(str),categories=info["levels"]).codes
            size=len(info["levels"])
        if family=="lgb":
            categorical.append(len(parts))
            parts.append(codes[:,None])  # unseen categories mapped to missing by LightGBM
        else:
            parts.append((codes[:,None]==np.arange(size)).astype("float32"))
    return np.ascontiguousarray(np.concatenate(parts,axis=1),dtype="float32"),categorical


def errors(y, e, mu):
    y,e,mu=map(lambda x:np.asarray(x,float),(y,e,mu))
    if not (np.isfinite(mu)&(mu>0)).all():
        raise ValueError("Prediction must be positive and finite")
    d=4*e*(np.sqrt(y/e)-np.sqrt(mu))**2/np.sqrt(mu)
    return d,np.abs(y-e*mu)


def metrics(p, mu):
    y=p.ClaimAmountTotal.to_numpy(float)
    e=p.Exposure.to_numpy(float)
    d,a=errors(y,e,mu)
    fitted=e*np.asarray(mu)
    return dict(contracts=len(p), exposure=e.sum(), claims=int(p.ClaimNb.sum()), actual=y.sum(),
                expected=fitted.sum(), observed_premium=y.sum()/e.sum(), premium=fitted.sum()/e.sum(),
                oe=y.sum()/fitted.sum(), deviance=d.sum()/e.sum(), mae=a.sum()/e.sum())


def component_scores(p,cl,freq,sev):
    count=p.ClaimNb.to_numpy(float)
    e=p.Exposure.to_numpy()
    expected=np.asarray(freq)*e
    nz=count>0
    pois=2*(expected.sum()-count.sum()+(count[nz]*np.log(count[nz]/expected[nz])).sum())/e.sum()
    pos=p.index.get_indexer(cl.IDpol)
    if (pos<0).any():
        raise ValueError("Unmatched claims")
    pred=np.asarray(sev)[pos]
    act=cl.ClaimAmount.to_numpy()
    ratio=act/pred
    return dict(poisson=pois,frequency_oe=count.sum()/expected.sum(),expected_count=expected.sum(),
                gamma=2*(ratio-1-np.log(ratio)).mean(),severity_mae=np.abs(act-pred).mean(),
                severity_oe=act.sum()/pred.sum())


def audit():
    dev, cl=sample(outcomes=True)
    p=partition()
    manifest=read_json(P1/"outputs/tables/data_audit.json")
    for f,h in manifest["source_sha256"].items():
        if digest(P1/"data/raw"/f)!=h:
            raise ValueError("Source file mismatch")
    if len(dev)!=542393 or len(p)-len(dev)!=135598 or len(cl)!=21194:
        raise ValueError("Sample counts changed")
    meta={"sha256":{f.name:digest(f) for f in DATA.glob("*.parquet")},
          "source":manifest["source_revision"],"split":ASSIGNMENT_HASH,"folds":FOLD_HASH,
          "fold_seed":FOLD_SEED,"development":len(dev),"holdout":len(p)-len(dev),
          "development_claims":len(cl),"total_exposure":float(dev.Exposure.sum()),
          "total_loss":float(cl.ClaimAmount.sum()),"no_claim_fraction":float(dev.ClaimNb.eq(0).mean()),
          "positive_claim_quantiles":{str(q):float(cl.ClaimAmount.quantile(q)) for q in [.5,.9,.99,.999,1]},
          "feature_counts":dev[FEATURES].nunique().to_dict()}
    save_json(OUT/"input_audit.json",meta)
    frames=[]
    for name,groups in {**{col:dev[col] for col in FEATURES},**{"band_"+k:v for k,v in bands(dev).items()},
                        "exposure_bin":pd.cut(dev.Exposure,[0,30/365,.25,.5,1,1.0000001,np.inf],right=False,
                                             labels=["<30d","30d-<0.25","0.25-<0.5","0.5-<1","1",">1"]),
                        "cell":cell(dev),"fold":dev.fold}.items():
        s=dev.groupby(groups,observed=True).agg(contracts=("Exposure","size"),exposure=("Exposure","sum"),
            claims=("ClaimNb","sum"),claimed=("ClaimNb",lambda x:(x>0).sum()),loss=("ClaimAmountTotal","sum"))
        if s.contracts.sum()!=len(dev) or s.claims.sum()!=len(cl):
            raise ValueError(name)
        s=s.assign(no_claim_share=1-s.claimed/s.contracts,frequency=s.claims/s.exposure,
                   severity=s.loss/s.claims.replace(0,np.nan),premium=s.loss/s.exposure,under_50_claims=s.claims<50)
        frames.append(s.rename_axis("level").reset_index().assign(feature=name))
    csv(pd.concat(frames,ignore_index=True),"development_eda.csv")
    print(json.dumps(meta,indent=2))


if __name__=="__main__":
    audit()
