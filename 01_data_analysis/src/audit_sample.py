"""Check the raw files and measure sample availability without changing any rows."""

import json

import numpy as np
import pandas as pd
import rdata

from fetch_data import FILES, RAW_DIR, REVISION, verify_file


OUTPUT_DIR = RAW_DIR.parents[1] / "outputs" / "tables"
PRIMARY_BANDS = {
    "driver_age": (
        "DrivAge", [18, 25, 35, 45, 55, 65, 75, np.inf],
        ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"],
    ),
    "vehicle_age": ("VehAge", [0, 3, 6, 11, 16, np.inf], ["0-2", "3-5", "6-10", "11-15", "16+"]),
    "bonus_malus": (
        "BonusMalus", [0, 51, 75, 100, 101, np.inf], ["<=50", "51-74", "75-99", "100", "101+"],
    ),
    "density": ("Density", [0, 100, 500, 2_000, np.inf], ["0-99", "100-499", "500-1999", "2000+"]),
}


def read_data(name):
    filename = f"{name}.rda"
    path = RAW_DIR / filename
    digest = verify_file(path, *FILES[filename])
    return rdata.read_rda(path)[name], digest


def bracket(values, boundaries, labels):
    return pd.cut(values, boundaries, labels=labels, right=False).astype("string")


def primary_groups(policies):
    return {
        factor: bracket(policies[column], boundaries, labels)
        for factor, (column, boundaries, labels) in PRIMARY_BANDS.items()
    }


def sample_groups(policies):
    bands = primary_groups(policies)
    region = policies["Region"].astype("string")
    return {
        **bands,
        "area": policies["Area"],
        "region": region,
        "region_by_driver_age": region + " / " + bands["driver_age"],
    }


def main():
    policies, policy_digest = read_data("freMTPL2freq")
    claims, claim_digest = read_data("freMTPL2sev")
    policy_ids = policies["IDpol"]
    if policy_ids.isna().any() or not policy_ids.is_unique:
        raise ValueError("Policy IDs must be complete and unique for the linkage audit")

    exposure = pd.to_numeric(policies["Exposure"]).astype("float64")
    claim_counts = pd.to_numeric(policies["ClaimNb"]).astype("float64")
    claim_amounts = pd.to_numeric(claims["ClaimAmount"]).astype("float64")
    valid_exposure = np.isfinite(exposure) & (exposure > 0)
    valid_count = np.isfinite(claim_counts) & (claim_counts >= 0) & (claim_counts % 1 == 0)
    finite_amount = np.isfinite(claim_amounts)
    matched_claim = claims["IDpol"].isin(policy_ids)
    positive_amount = finite_amount & (claim_amounts > 0)

    linked_rows = policy_ids.map(claims.loc[matched_claim, "IDpol"].value_counts()).fillna(0).astype(int)
    linked_positive_rows = (
        policy_ids.map(claims.loc[matched_claim & positive_amount, "IDpol"].value_counts())
        .fillna(0)
        .astype(int)
    )
    assert linked_rows.sum() == matched_claim.sum()
    assert linked_positive_rows.sum() == (matched_claim & positive_amount).sum()

    mismatch = valid_count & (claim_counts != linked_rows)
    summary = {
        "source_revision": REVISION,
        "source_sha256": {"freMTPL2freq.rda": policy_digest, "freMTPL2sev.rda": claim_digest},
        "policy_rows": len(policies),
        "policy_columns": list(policies.columns),
        "policy_missing_by_column": policies.isna().sum().astype(int).to_dict(),
        "claim_rows": len(claims),
        "claim_columns": list(claims.columns),
        "claim_missing_by_column": claims.isna().sum().astype(int).to_dict(),
        "exposure_years_positive_finite": float(exposure.where(valid_exposure).sum()),
        "policies_invalid_exposure": int((~valid_exposure).sum()),
        "policies_exposure_over_one_year": int((exposure > 1).sum()),
        "invalid_recorded_claim_counts": int((~valid_count).sum()),
        "recorded_claims": int(claim_counts.where(valid_count).sum()),
        "policies_with_recorded_claims": int((valid_count & (claim_counts > 0)).sum()),
        "policies_with_linked_claims": int((linked_rows > 0).sum()),
        "linked_claim_rows": int(matched_claim.sum()),
        "unlinked_claim_rows": int((~matched_claim).sum()),
        "positive_claim_amount_rows": int(positive_amount.sum()),
        "linked_positive_claim_amount_rows": int((matched_claim & positive_amount).sum()),
        "zero_claim_amount_rows": int((finite_amount & (claim_amounts == 0)).sum()),
        "negative_claim_amount_rows": int((finite_amount & (claim_amounts < 0)).sum()),
        "missing_or_nonfinite_claim_amount_rows": int((~finite_amount).sum()),
        "policies_claim_count_mismatch": int(mismatch.sum()),
        "policies_recorded_claim_count_above_linked": int((mismatch & (claim_counts > linked_rows)).sum()),
        "policies_linked_claim_count_above_recorded": int((mismatch & (claim_counts < linked_rows)).sum()),
        "policies_with_recorded_claims_but_no_linked_rows": int(
            (valid_count & (claim_counts > 0) & (linked_rows == 0)).sum()
        ),
        "policies_with_linked_rows_but_zero_recorded_claims": int(
            (valid_count & (claim_counts == 0) & (linked_rows > 0)).sum()
        ),
        "exposure_years_of_count_mismatch_policies": float(exposure.where(mismatch & valid_exposure).sum()),
    }

    counts = pd.DataFrame({
        "exposure_years": exposure.where(valid_exposure),
        "recorded_claims": claim_counts.where(valid_count),
        "linked_claim_rows": linked_rows,
        "linked_positive_claim_rows": linked_positive_rows,
        "count_mismatch_policies": mismatch,
    })
    tables = []
    for factor, groups in sample_groups(policies).items():
        groups = groups.astype("string").fillna("missing_or_out_of_range").rename("group")
        table = counts.groupby(groups).sum().join(groups.value_counts().rename("policy_rows"))
        if table["policy_rows"].sum() != len(policies) or table["linked_claim_rows"].sum() != matched_claim.sum():
            raise ValueError(f"Group totals failed reconciliation for {factor}")
        table.insert(0, "factor", factor)
        tables.append(table.reset_index())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "data_audit.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    columns = ["factor", "group", "policy_rows", *counts.columns]
    groups_path = OUTPUT_DIR / "sample_by_risk_group.csv"
    pd.concat(tables, ignore_index=True)[columns].to_csv(groups_path, index=False, float_format="%.6f")
    print(summary_path.name, groups_path.name)


if __name__ == "__main__":
    main()
