"""Machine-readable contrasts. All analysis here is downstream of the freeze."""
from data3 import OUT, NAMES, FAMILIES, ROUTES, csv
from compare import ALL, GLM, BENCH, P2, check_lock
import pandas as pd
import numpy as np


def model_table(lock):
    dev=pd.read_csv(OUT/"development_scores.csv")
    hold=pd.read_csv(OUT/"holdout_scores.csv").set_index("model")
    prior=pd.read_csv(P2/"credibility/comparison.csv").query('sample=="internal_oof"').set_index("method")
    prior=prior.rename(columns={"tweedie_p1_5_deviance_per_policy_year":"deviance",
                                "loss_mae_per_policy_year":"mae","pure_premium_oe":"oe"})
    cols=["deviance","mae","oe"]
    base=dev.query("fold==0").set_index("model")
    rates=pd.concat([base.loc[NAMES,cols],prior.loc[BENCH,cols]])
    result=hold[["selected",*cols,"premium","expected","actual"]].add_prefix("holdout_")
    result=result.rename(columns={"holdout_selected":"selected_on_oof"})
    result=rates.add_prefix("oof_").join(result).loc[ALL]
    result["holdout_delta_vs_glm"]=hold.deviance-hold.at[GLM,"deviance"]
    result["holdout_pct_vs_glm"]=100*result.holdout_delta_vs_glm/hold.at[GLM,"deviance"]
    result["holdout_gap"]=hold.actual-hold.expected
    assert set(result[result.selected_on_oof].index)==set(lock["selected"].values())
    csv(result.rename_axis("model").reset_index(),"model_comparison.csv")
    rows=[]
    for k in range(6):
        df=dev.loc[dev.fold==k].set_index("model")
        for f in FAMILIES:
            for r in ROUTES:
                left,right=f"{f}_no_bonus_{r}",f"{f}_full_{r}"
                rows.append(dict(fold=k,model=right,with_bonus=df.at[right,"deviance"],
                                 without_bonus=df.at[left,"deviance"],
                                 **{"delta_"+c:df.at[left,c]-df.at[right,c] for c in cols}))
    csv(pd.DataFrame(rows),"bonus_sensitivity.csv")
    seeds=pd.concat([pd.read_csv(OUT/(t+"_seeds.csv")) for t in ("development","holdout")])
    summaries=seeds.groupby(["sample","model"])[cols].agg(["mean","std","min","max"])
    summaries.columns=["_".join(c) for c in summaries]
    csv(summaries.reset_index(),"seed_dispersion.csv")


def gap_by_component():
    # Bridge from predicted loss to actual loss at predicted claim severities.
    # Severity is evaluated at each realized claim. Both terms sum to the exact loss gap.
    df=pd.read_parquet(OUT/"comparison_by_policy.parquet")
    rows=[]
    for n in [GLM]+[x for x in NAMES if x.endswith("_split")]:
        prefix="glm_" if n==GLM else n[:-5]
        exp=df.Exposure*df[prefix+"frequency"]
        sev=df[prefix+"severity"]
        freq_term=(df.ClaimNb-exp)*sev
        sev_term=df.ClaimAmountTotal-df.ClaimNb*sev
        total=df.ClaimAmountTotal-df[n+"_loss"]
        np.testing.assert_allclose(freq_term+sev_term,total,rtol=1e-9,atol=1e-7)
        group=pd.DataFrame(dict(frequency_gap=freq_term,severity_gap=sev_term,total_gap=total,
            expected=df[n+"_loss"],observed=df.ClaimAmountTotal,observed_count=df.ClaimNb,expected_count=exp))
        out=group.groupby(df.cell).sum()
        out.loc["all"]=group.sum()
        rows.append(out.reset_index().assign(model=n))
    csv(pd.concat(rows),"frequency_severity_gap.csv")


def cell_contribution():
    df=pd.read_csv(OUT/"holdout_cells.csv")
    ref=df[df.model==GLM].set_index("level").deviance
    e=df[df.model==GLM].exposure.sum()
    df["D_contribution_vs_glm"]=(df.deviance-df.level.map(ref))*df.exposure/e
    df["gap"]=df.actual-df.expected
    df["absolute_gap"]=df.gap.abs()
    out=df.groupby("model").agg(total_abs_cell_gap=("absolute_gap","sum"),net_gap=("gap","sum"),
                       D_difference=("D_contribution_vs_glm","sum"),total_expected=("expected","sum"))
    out["absolute_cell_gap_per_year"]=out.total_abs_cell_gap/e
    scores=pd.read_csv(OUT/"holdout_scores.csv").set_index("model").deviance
    np.testing.assert_allclose(out.D_difference,scores.loc[out.index]-scores[GLM],atol=1e-8)
    csv(out.reset_index(),"cell_calibration.csv")
    csv(df[["model","level","sparse","contracts","exposure","claims","oe","gap","D_contribution_vs_glm"]],
        "cell_contribution.csv")


if __name__=="__main__":
    model_table(check_lock())
    gap_by_component()
    cell_contribution()
