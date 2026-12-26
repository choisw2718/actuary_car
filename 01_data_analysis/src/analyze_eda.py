"""Freeze the contract split and calculate one-way metrics on its EDA sample."""

from hashlib import sha256
import json
from math import isclose

import numpy as np
import pandas as pd

from audit_sample import OUTPUT_DIR, PRIMARY_BANDS, primary_groups
from fetch_data import REVISION
from prepare_data import POLICIES_PATH, PROCESSED_DIR, write_parquet
from review_data_quality import BOOTSTRAP_REPLICATES, OUTCOME_COLUMNS, bootstrap_intervals


PARTITION_PATH = PROCESSED_DIR / "policy_split.parquet"
SUMMARY_PATH = OUTPUT_DIR / "eda_risk_group_summary.csv"
METADATA_PATH = OUTPUT_DIR / "eda_sample.json"
SPLIT_SEED = 20261226
EDA_BOOTSTRAP_SEED = 20261227


def load_or_create_partition(policy_ids):
    if policy_ids.isna().any() or not policy_ids.is_unique:
        raise ValueError("A complete, unique contract key is required for the sample split")

    sorted_ids = np.sort(policy_ids.to_numpy(dtype="int64"))
    holdout_count = len(sorted_ids) // 5
    holdout_indices = np.random.default_rng(SPLIT_SEED).permutation(len(sorted_ids))[:holdout_count]
    roles = np.full(len(sorted_ids), "eda", dtype="<U7")
    roles[holdout_indices] = "holdout"
    expected = pd.DataFrame({"IDpol": sorted_ids, "sample_role": roles})

    if PARTITION_PATH.exists():
        saved = pd.read_parquet(PARTITION_PATH)
        if not saved.equals(expected):
            raise ValueError("The stored contract split differs from the frozen cohort and split rule")
        return saved
    write_parquet(expected, PARTITION_PATH)
    return expected


def summarize(policies, factor, level, rng):
    totals = policies[OUTCOME_COLUMNS].sum()
    row = {
        "factor": factor,
        "group": level,
        "policy_count": len(policies),
        "exposure_policy_years": float(totals["Exposure"]),
        "claim_count": int(totals["ClaimNb"]),
        "observed_loss_total": float(totals["ClaimAmountTotal"]),
    }
    intervals = bootstrap_intervals(policies, rng)
    metric_scales = {
        "frequency": ("frequency_per_100_policy_years", 100),
        "severity": ("severity_per_claim", 1),
        "observed_pure_premium": ("observed_pure_premium_per_policy_year", 1),
    }
    for metric, (column, scale) in metric_scales.items():
        values = intervals[metric]
        row[column] = values["estimate"] * scale if values["estimate"] is not None else None
        for bound in ("lower_95pct", "upper_95pct"):
            row[f"{column}_{bound}"] = values[bound] * scale if values[bound] is not None else None

    frequency = row["frequency_per_100_policy_years"] / 100
    severity = row["severity_per_claim"]
    premium = row["observed_pure_premium_per_policy_year"]
    if severity is not None and not isclose(frequency * severity, premium, rel_tol=1e-12):
        raise ValueError(f"Frequency and severity failed the loss-cost identity for {factor} / {level}")
    return row


def main():
    policies = pd.read_parquet(POLICIES_PATH)
    partition = load_or_create_partition(policies["IDpol"])
    eda_ids = partition.loc[partition["sample_role"] == "eda", "IDpol"]
    eda = policies.loc[policies["IDpol"].isin(eda_ids)].sort_values("IDpol")
    if len(eda) != len(eda_ids):
        raise ValueError("The analysis rows do not match the frozen EDA contract IDs")

    rng = np.random.default_rng(EDA_BOOTSTRAP_SEED)
    overall = summarize(eda, "portfolio", "all_eda", rng)
    rows = [overall]
    check_columns = ["policy_count", "exposure_policy_years", "claim_count", "observed_loss_total"]
    for factor, groups in primary_groups(eda).items():
        if groups.isna().any():
            raise ValueError(f"The pre-specified {factor} bands do not cover all EDA contracts")
        grouped = eda[OUTCOME_COLUMNS].groupby(groups)
        levels = PRIMARY_BANDS[factor][2]
        factor_rows = [summarize(grouped.get_group(level), factor, level, rng) for level in levels]
        for column in check_columns:
            group_total = sum(row[column] for row in factor_rows)
            if not isclose(group_total, overall[column], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Group totals failed reconciliation for {factor} / {column}")
        rows.extend(factor_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SUMMARY_PATH, index=False, float_format="%.8f")
    metadata = {
        "source_revision": REVISION,
        "split_seed": SPLIT_SEED,
        "assignment_sha256": sha256(partition.to_csv(index=False, lineterminator="\n").encode("ascii")).hexdigest(),
        "eda_policy_count": len(eda),
        "holdout_policy_count": len(partition) - len(eda),
        "bootstrap_seed": EDA_BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"EDA: {len(eda):,} contracts, {overall['claim_count']:,} claims, {len(rows) - 1} risk groups")
    print(f"Holdout: {metadata['holdout_policy_count']:,} contracts. Summary: {SUMMARY_PATH.name}")


if __name__ == "__main__":
    main()
