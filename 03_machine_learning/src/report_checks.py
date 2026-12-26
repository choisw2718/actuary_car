"""Verify the archived run and reproduce the two post-hoc breakdowns in the report."""
from pathlib import Path
import json
from hashlib import sha256
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = ROOT / "reports" / "report-breakdown.csv"


def check_files():
    record = json.loads((OUT / "validation.json").read_text(encoding="utf8"))
    assert record["passed"]
    lock = json.loads((OUT / "selection.json").read_text(encoding="utf8"))
    for base, expected in [(OUT, record["outputs_sha256"]), (OUT / "models", lock["model_sha256"]),
                           (ROOT / "src", record["script_sha256"])]:
        for name, digest in expected.items():
            assert sha256((base / name.replace("\\", "/")).read_bytes()).hexdigest() == digest, name
    return lock["selected"]


def breakdown():
    selected = check_files()
    df = pd.read_parquet(OUT / "comparison_by_policy.parquet")
    scores = pd.read_csv(OUT / "model_comparison.csv").set_index("model")
    tails = pd.read_csv(OUT / "tail_contributions.csv")
    key = "poisson_gamma_glm"
    top = tails.loc[tails.model == key].nlargest(2, "claim")
    group = "18-24 / 100"
    assert top.cell.eq(group).all() and top.IDpol.nunique() == 2
    in_group = df.cell.eq(group)
    assert df.loc[in_group, "IDpol"].isin(top.IDpol).sum() == 2
    y, e = df.ClaimAmountTotal, df.Exposure
    zero = df.ClaimNb.eq(0)
    assert len(df) == df.IDpol.nunique() == 135598
    rows = []
    for name, row in scores.iterrows():
        fitted = df[name + "_loss"]
        error = (y - fitted).abs()
        by_zero = error[zero].sum() / e.sum()
        by_claim = error[~zero].sum() / e.sum()
        d = lambda loss: 4 * (loss / np.sqrt(df[name]) - 2 * np.sqrt(loss * e)
                               + e * np.sqrt(df[name])).sum() / e.sum()
        np.testing.assert_allclose([by_zero + by_claim, d(y), y.sum()/fitted.sum()],
                                   [row.holdout_mae,row.holdout_deviance,row.holdout_oe], rtol=1e-9)
        group_expected = fitted[in_group].sum()
        actual = y[in_group].sum()
        rows.append(dict(model=name, primary=name in selected.values(),
                         zero_contracts=int(zero.sum()), positive_contracts=int((~zero).sum()),
                         mae_zero_contribution=by_zero, mae_claim_contribution=by_claim,
                         shortfall_pct=100*(1-fitted.sum()/y.sum()), cell=group,
                         cell_contracts=int(in_group.sum()), cell_exposure=e[in_group].sum(),
                         cell_claims=int(df.ClaimNb[in_group].sum()), cell_loss=actual,
                         cell_expected=group_expected, cell_oe=actual/group_expected,
                         top_two_loss=top.claim.sum(), top_two_share=top.claim.sum()/y.sum(),
                         cell_oe_less_two=(actual-top.claim.sum())/group_expected,
                         other_cells_oe=y[~in_group].sum()/fitted[~in_group].sum(),
                         cell_share_of_gap=(actual-group_expected)/(y.sum()-fitted.sum())))
    result = pd.DataFrame(rows).set_index("model")
    for label in ("zero","claim"):
        field = "mae_"+label+"_contribution"
        result["gain_from_"+label+"_vs_glm"] = result.at[key,field] - result[field]
    result.to_csv(DEST, encoding="utf-8-sig", float_format="%.12g")
    print("Verified",len(result),"models")
    print(result.loc[selected["lgb"]].to_string())
    print("Share from claim-free contracts",result.at[selected["lgb"],"gain_from_zero_vs_glm"]/
          (scores.at[key,"holdout_mae"]-scores.at[selected["lgb"],"holdout_mae"]))


if __name__ == "__main__":
    breakdown()
