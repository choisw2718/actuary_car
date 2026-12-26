"""Compare ages 18–24 and 25+ within risk groups and under large-loss caps."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from analyze_eda import METADATA_PATH, PARTITION_PATH
from audit_sample import OUTPUT_DIR, PRIMARY_BANDS, primary_groups
from prepare_data import CLAIMS_PATH, POLICIES_PATH
from review_data_quality import BOOTSTRAP_REPLICATES, bootstrap_totals


AGE_COHORTS = ("age18_24", "age25_plus")
SCENARIOS = {"observed": "ClaimAmountTotal", "cap_p99_9": "CappedLossP999", "cap_p99": "CappedLossP99"}
TOTAL_COLUMNS = ["Exposure", "ClaimNb", *SCENARIOS.values()]
STRATA_PATH = OUTPUT_DIR / "age_stratified_comparison.csv"
SENSITIVITY_PATH = OUTPUT_DIR / "age_large_loss_sensitivity.csv"
BOOTSTRAP_SEED = 20261228


def load_exploration_data():
    partition = pd.read_parquet(PARTITION_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    digest = sha256(partition.to_csv(index=False, lineterminator="\n").encode("ascii")).hexdigest()
    if digest != metadata["assignment_sha256"]:
        raise ValueError("The contract split differs from the recorded EDA partition")
    eda_ids = partition.loc[partition["sample_role"].eq("eda"), "IDpol"]
    policies = pd.read_parquet(POLICIES_PATH, filters=[("IDpol", "in", eda_ids.tolist())]).sort_values("IDpol")
    if not policies["IDpol"].reset_index(drop=True).equals(eda_ids.reset_index(drop=True)):
        raise ValueError("The contract rows do not match the frozen EDA sample")

    claims = pd.read_parquet(CLAIMS_PATH)
    claims = claims.loc[claims["IDpol"].isin(eda_ids)].copy()
    if len(claims) != policies["ClaimNb"].sum() or not np.isclose(
        claims["ClaimAmount"].sum(), policies["ClaimAmountTotal"].sum(), rtol=0, atol=1e-6
    ):
        raise ValueError("EDA claim rows and amounts do not reconcile to the contract table")

    caps = {
        "observed": None,
        "cap_p99_9": float(claims["ClaimAmount"].quantile(0.999)),
        "cap_p99": float(claims["ClaimAmount"].quantile(0.99)),
    }
    clipped_counts = {"observed": 0}
    for scenario in ("cap_p99_9", "cap_p99"):
        cap = caps[scenario]
        clipped_counts[scenario] = int((claims["ClaimAmount"] > cap).sum())
        capped = claims["ClaimAmount"].clip(upper=cap).groupby(claims["IDpol"]).sum()
        policies[SCENARIOS[scenario]] = policies["IDpol"].map(capped).fillna(0.0)

    groups = primary_groups(policies)
    return policies.assign(
        bonus_band=groups["bonus_malus"], vehicle_band=groups["vehicle_age"],
        age_cohort=np.where(policies["DrivAge"].lt(25), *AGE_COHORTS),
    ), caps, clipped_counts


def joint_totals(policies, bonus_levels, vehicle_levels):
    groups = policies.groupby(["bonus_band", "vehicle_band", "age_cohort"])
    base_shape = (len(bonus_levels), len(vehicle_levels), len(AGE_COHORTS))
    totals = np.zeros((*base_shape, 1 + BOOTSTRAP_REPLICATES, len(TOTAL_COLUMNS)))
    counts = np.zeros(base_shape, dtype="int64")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for i, bonus in enumerate(bonus_levels):
        for j, vehicle in enumerate(vehicle_levels):
            for k, cohort in enumerate(AGE_COHORTS):
                key = (bonus, vehicle, cohort)
                if key not in groups.indices:
                    raise ValueError(f"The age groups have no common support in stratum {key}")
                contracts = groups.get_group(key)
                counts[i, j, k] = len(contracts)
                totals[i, j, k, 0] = contracts[TOTAL_COLUMNS].sum()
                totals[i, j, k, 1:] = bootstrap_totals(contracts, TOTAL_COLUMNS, rng)
    if counts.sum() != len(policies):
        raise ValueError("Joint strata do not cover all exploratory contracts")
    return totals, counts


def comparison_views(totals, counts, bonus_levels, vehicle_levels):
    return {
        "unadjusted": [("all", "all", totals.sum(axis=(0, 1)), counts.sum(axis=(0, 1)))],
        "bonus_malus": [(level, "all", totals[i].sum(axis=0), counts[i].sum(axis=0))
                        for i, level in enumerate(bonus_levels)],
        "vehicle_age": [("all", level, totals[:, j].sum(axis=0), counts[:, j].sum(axis=0))
                        for j, level in enumerate(vehicle_levels)],
        "joint": [(bonus, vehicle, totals[i, j], counts[i, j])
                  for i, bonus in enumerate(bonus_levels) for j, vehicle in enumerate(vehicle_levels)],
    }


def rate_draws(totals):
    return totals[..., 1:] / totals[..., :1]


def ratio_summary(young, older, label):
    if (older <= 0).any():
        raise ValueError(f"The reference group has an undefined bootstrap ratio for {label}")
    ratio = young / older
    lower, upper = np.quantile(ratio[1:], [0.025, 0.975])
    return {label: ratio[0], f"{label}_lower_95pct": lower, f"{label}_upper_95pct": upper}


def strata_table(views):
    rows = []
    for adjustment, group_list in views.items():
        for bonus, vehicle, totals, counts in group_list:
            young, older = rate_draws(totals)
            frequency_ratio = ratio_summary(young[:, 0], older[:, 0], "frequency_ratio")
            for index, scenario in enumerate(SCENARIOS, start=1):
                risk = {
                    "stratification": adjustment, "bonus_malus": bonus, "vehicle_age": vehicle, "scenario": scenario,
                    "low_claim_count": bool((totals[:, 0, 1] < 30).any()),
                    **frequency_ratio,
                    **ratio_summary(young[:, index], older[:, index], "pure_premium_ratio"),
                }
                for i, cohort in enumerate(AGE_COHORTS):
                    exposure, claims = totals[i, 0, :2]
                    loss = totals[i, 0, index + 1]
                    risk.update({
                        f"{cohort}_policies": int(counts[i]), f"{cohort}_exposure": exposure,
                        f"{cohort}_claims": int(claims), f"{cohort}_frequency_per_100": 100 * claims / exposure,
                        f"{cohort}_pure_premium": loss / exposure,
                    })
                rows.append(risk)
    return pd.DataFrame(rows)


def sensitivity_table(views, caps, clipped_counts):
    rows = []
    for adjustment, group_list in views.items():
        weights = [totals[0, 0, 0] for _, _, totals, _ in group_list]
        young, older = np.average(
            np.stack([rate_draws(totals) for _, _, totals, _ in group_list]), axis=0, weights=weights
        )
        raw_young, raw_older = young[0, 1], older[0, 1]
        for index, scenario in enumerate(SCENARIOS, start=1):
            rows.append({
                "adjustment": adjustment, "scenario": scenario, "claim_amount_cap": caps[scenario],
                "capped_claim_rows": clipped_counts[scenario], "strata_in_standard": len(group_list),
                "age18_24_frequency_per_100": 100 * young[0, 0], "age25_plus_frequency_per_100": 100 * older[0, 0],
                "age18_24_pure_premium": young[0, index], "age25_plus_pure_premium": older[0, index],
                "age18_24_pure_premium_change_pct": 100 * (young[0, index] / raw_young - 1),
                "age25_plus_pure_premium_change_pct": 100 * (older[0, index] / raw_older - 1),
                **ratio_summary(young[:, 0], older[:, 0], "frequency_ratio"),
                **ratio_summary(young[:, index], older[:, index], "pure_premium_ratio"),
            })
    return pd.DataFrame(rows)


def main():
    policies, caps, clipped_counts = load_exploration_data()
    bonus_levels = PRIMARY_BANDS["bonus_malus"][2]
    vehicle_levels = PRIMARY_BANDS["vehicle_age"][2]
    totals, counts = joint_totals(policies, bonus_levels, vehicle_levels)
    views = comparison_views(totals, counts, bonus_levels, vehicle_levels)
    strata_table(views).to_csv(STRATA_PATH, index=False, float_format="%.8f")
    sensitivity_table(views, caps, clipped_counts).to_csv(SENSITIVITY_PATH, index=False, float_format="%.8f")
    print(f"{STRATA_PATH.name}: 36 comparisons across {len(SCENARIOS)} loss scenarios")
    print(f"{SENSITIVITY_PATH.name}: 4 comparisons across {len(SCENARIOS)} loss scenarios")


if __name__ == "__main__":
    main()
