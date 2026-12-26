"""CPU LightGBM and a one-hidden-layer MLP with analytical log-link gradients."""
from data3 import SEEDS, TARGETS, encode, validate_inputs
import numpy as np
import lightgbm as lgb

POWERS={"direct":1.5,"frequency":1.0,"severity":2.0}
OBJECTIVES={"direct":"tweedie","frequency":"poisson","severity":"gamma"}
BUDGET={
    "lgb":[dict(leaves=7,min_contracts=2400,min_claims=180,rate=.06,l2=10.0),
           dict(leaves=15,min_contracts=800,min_claims=80,rate=.045,l2=5.0)],
    "mlp":[dict(width=12,rate=.011,l2=.0015),dict(width=24,rate=.006,l2=.0005)]
}
LIMITS={"lgb":125,"mlp":14}
PATIENCE={"lgb":14,"mlp":3}


def objective_data(X, pol, claims, target):
    if target=="severity":
        pos=pol.index.get_indexer(claims.IDpol)
        if (pos<0).any():
            raise ValueError("Training severity includes non-fitting claims")
        y=claims.ClaimAmount.to_numpy(dtype=float)
        return X[pos], y, np.ones(len(y))
    e=pol.Exposure.to_numpy(dtype=float)
    y=pol.ClaimAmountTotal if target=="direct" else pol.ClaimNb
    return X,y.to_numpy(dtype=float)/e,e


def fit_tree(train, valid, target, categorical, settings, steps=None):
    X,y,w=train
    m=settings["min_claims" if target=="severity" else "min_contracts"]
    params=dict(objective=OBJECTIVES[target],metric=OBJECTIVES[target],num_leaves=settings["leaves"],
                min_data_in_leaf=m,learning_rate=settings["rate"],lambda_l2=settings["l2"],
                force_col_wise=True,deterministic=True,num_threads=2,verbosity=-1,seed=193,
                feature_pre_filter=False,max_bin=128)
    if target=="direct":
        params["tweedie_variance_power"]=1.5
    ds=lgb.Dataset(X,label=y,weight=w,categorical_feature=categorical,free_raw_data=True)
    kwargs={}
    if valid is not None:
        vx,vy,vw=valid
        vs=lgb.Dataset(vx,label=vy,weight=vw,reference=ds)
        kwargs={"valid_sets":[vs],"callbacks":[lgb.early_stopping(PATIENCE["lgb"],verbose=False)]}
    tree=lgb.train(params,ds,num_boost_round=steps or LIMITS["lgb"],**kwargs)
    n=tree.best_iteration if tree.best_iteration>0 else tree.current_iteration()
    return {"tree":tree.model_to_string(num_iteration=n),"steps":int(n)}


def collapse(data):
    # Within a common X, all three losses depend on sum(w*y), sum(w) plus constants.
    X,y,w=data
    codes=np.packbits(X.astype(np.uint8),axis=1)
    _,first,group=np.unique(codes,axis=0,return_index=True,return_inverse=True)
    group=group.ravel()
    weight=np.bincount(group,weights=w)
    return X[first],np.bincount(group,weights=w*y)/weight,weight


def score_loss(y, w, m, power):
    # Constants independent of the prediction are omitted for early stopping.
    if power==1:
        val=m-y*np.log(m)
    elif power==2:
        val=np.log(m)+y/m
    else:
        val=2*(np.sqrt(m)+y/np.sqrt(m))
    return np.average(val,weights=w)


def initialize(n, width, rng, dtype=np.float32):
    return [rng.normal(0,np.sqrt(2/(n+width)),(n,width)).astype(dtype),np.zeros(width,dtype),
            rng.normal(0,.06,(width,1)).astype(dtype),np.zeros(1,dtype)]


def forward(X, pars):
    W,b,V,c=pars
    H=np.tanh(X@W+b)
    eta=(H@V).ravel()+c[0]
    return H,np.exp(eta)


def gradients(X, y, w, pars, power, l2):
    W,_,V,_=pars
    hidden,mu=forward(X,pars)
    g=w*(mu-y)/len(X)
    if power==1.5:
        g/=np.sqrt(mu)
    elif power==2:
        g/=mu
    g=g[:,None]
    dh=(g@V.T)*(1-hidden*hidden)
    return [X.T@dh+l2*W,dh.sum(axis=0),hidden.T@g+l2*V,g.sum(axis=0)]


def fit_net(train, valid, target, settings, seed, grouped, steps=None):
    X,y,w=train
    scale=float(np.average(y,weights=w))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("MLP needs a positive training mean")
    y=(y/scale).astype("float32")
    w=(w/w.mean()).astype("float32")
    rng=np.random.default_rng(seed)
    pars=initialize(X.shape[1],settings["width"],rng)
    m=[np.zeros_like(p) for p in pars]
    v=[np.zeros_like(p) for p in pars]
    power=POWERS[target]
    best=float("inf")
    best_epoch=0
    snapshot=None
    step=0
    batch=512 if target=="severity" else 8192
    for epoch in range(1,(steps or LIMITS["mlp"])+1):
        if grouped:
            batches=((X,y,w) for _ in range(12))
        else:
            perm=rng.permutation(len(X))
            batches=((X[idx],y[idx],w[idx]) for idx in np.array_split(perm,int(np.ceil(len(X)/batch))))
        for xb,yb,wb in batches:
            step+=1
            grads=gradients(xb,yb,wb,pars,power,settings["l2"])
            rate=settings["rate"]*np.sqrt(1-.999**step)/(1-.9**step)
            for j,(param,g) in enumerate(zip(pars,grads,strict=True)):
                m[j]*=.9
                m[j]+=.1*g
                v[j]*=.999
                v[j]+=.001*g*g
                param-=rate*m[j]/(np.sqrt(v[j])+1e-8)
        if valid is None:
            continue
        vx,vy,vw=valid
        pred=forward(vx,pars)[1].astype(float)*scale
        score=score_loss(vy,vw,pred,power)
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        if score<best:
            best,best_epoch=score,epoch
            snapshot=[p.copy() for p in pars]
        elif epoch-best_epoch>=PATIENCE["mlp"]:
            break
    final=snapshot if valid is not None else pars
    return {"seed":seed,"steps":best_epoch or steps,"scale":scale,"params":[p.tolist() for p in final]}


def fit_component(train, valid, family, view, target, cats, index, steps=None):
    cfg=BUDGET[family][index]
    if family=="lgb":
        units=[fit_tree(train,valid,target,cats,cfg,None if steps is None else steps[0])]
    else:
        grouped=view=="bands"
        if grouped:
            train=collapse(train)
            if valid is not None:
                valid=collapse(valid)
        units=[fit_net(train,valid,target,cfg,seed,grouped,None if steps is None else steps[j])
               for j,seed in enumerate(SEEDS)]
    return {"units":units,"steps":[u["steps"] for u in units],"candidate":index}


def predict_component(comp, X):
    predictions=[]
    for u in comp["units"]:
        if "tree" in u:
            tree=lgb.Booster(model_str=u["tree"])
            pred=tree.predict(X,num_threads=2)
        else:
            pars=[np.asarray(p,dtype=np.float32) for p in u["params"]]
            pred=forward(X,pars)[1].astype(float)*u["scale"]
        if not (np.isfinite(pred)&(pred>0)).all():
            raise FloatingPointError("Invalid model output")
        predictions.append(pred)
    return np.asarray(predictions)


def combine(units):
    direct=units["direct"].mean(axis=0)
    freq=units["frequency"].mean(axis=0)
    sev=units["severity"].mean(axis=0)
    return {"direct":direct,"split":freq*sev,"frequency":freq,"severity":sev}


def predict_all(bundle, frame):
    validate_inputs(frame,bundle["preprocessor"]["cols"])
    X,_=encode(frame,bundle["preprocessor"],bundle["family"])
    units={t:predict_component(bundle["models"][t],X) for t in TARGETS}
    return combine(units),units
