"""Measure sample precision, claim concentration and sensitivity to cleaning rules."""

import json
from math import ceil

import numpy as np
import pandas as pd

from audit_sample import OUTPUT_DIR, sample_groups
from prepare_data import CLAIMS_PATH, POLICIES_PATH


OUTCOME_COLUMNS = ["Exposure", "ClaimNb", "ClaimAmountTotal"]
METRICS = {
    "frequency": (1, 0),
    "severity": (2, 1),
    "observed_pure_premium": (2, 0),
}
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20261226


def ratio_precision(outcomes, totals):
    """Approximate relative 95% half-width from contract-level ratio residuals."""
    result = {}
    for metric, (numerator, denominator) in METRICS.items():
        half_width = None
        if len(outcomes) > 1 and totals[numerator] > 0 and totals[denominator] > 0:
            estimate = totals[numerator] / totals[denominator]
            residuals = outcomes[:, numerator] - estimate * outcomes[:, denominator]
            variance = np.dot(residuals, residuals) * len(outcomes) / (len(outcomes) - 1)
            half_width = float(100 * 1.96 * np.sqrt(variance) / totals[numerator])
        result[f"{metric}_95pct_relative_half_width_pct"] = half_width
    return result


def risk_group_precision(policies):
    groups = sample_groups(policies)
    age_broad = policies["DrivAgeBandBroad"]
    area = policies["Area"].astype("string")
    region = policies["Region"].astype("string")
    groups["region_by_broad_driver_age"] = region + " / " + age_broad
    groups["area_by_broad_driver_age"] = area + " / " + age_broad

    rows = []
    for factor, levels in groups.items():
        levels = levels.astype("string").fillna("missing_or_out_of_range")
        for label, subset in policies[OUTCOME_COLUMNS].groupby(levels):
            outcomes = subset.to_numpy(dtype="float64")
            totals = outcomes.sum(axis=0)
            rows.append({
                "factor": factor,
                "group": label,
                "policy_rows": len(subset),
                "exposure_years": totals[0],
                "claim_rows": int(totals[1]),
                **ratio_precision(outcomes, totals),
            })
    return pd.DataFrame(rows)


def bootstrap_totals(policies, columns, rng):
    # Contracts with the same outcomes can share one multinomial cell.
    cells = policies.groupby(columns, sort=False).size().reset_index(name="count")
    probabilities = cells["count"].to_numpy() / len(policies)
    outcomes = cells[columns].to_numpy(dtype="float64")
    totals = np.empty((BOOTSTRAP_REPLICATES, len(columns)))
    for start in range(0, BOOTSTRAP_REPLICATES, 50):
        stop = min(start + 50, BOOTSTRAP_REPLICATES)
        weights = rng.multinomial(len(policies), probabilities, size=stop - start)
        totals[start:stop] = weights @ outcomes
    return totals


def bootstrap_intervals(policies, rng):
    totals = bootstrap_totals(policies, OUTCOME_COLUMNS, rng)
    observed_totals = policies[OUTCOME_COLUMNS].sum().to_numpy(dtype="float64")
    intervals = {}
    for metric, (numerator, denominator) in METRICS.items():
        estimate = lower = upper = None
        if observed_totals[denominator] > 0:
            estimate = float(observed_totals[numerator] / observed_totals[denominator])
            if (totals[:, denominator] > 0).all():
                draws = totals[:, numerator] / totals[:, denominator]
                lower, upper = map(float, np.quantile(draws, [0.025, 0.975]))
        intervals[metric] = {
            "estimate": estimate,
            "lower_95pct": lower,
            "upper_95pct": upper,
        }
    return intervals


def sensitivity(policies, claims, large_claim_cap):
    capped_totals = claims["ClaimAmount"].clip(upper=large_claim_cap).groupby(claims["IDpol"]).sum()
    # Each stress scenario changes one rule while the other raw outcomes are held fixed.
    scenarios = {
        "observed": policies[OUTCOME_COLUMNS],
        "cap_exposure_at_one_year": policies[OUTCOME_COLUMNS].assign(Exposure=policies["Exposure"].clip(upper=1)),
        "exclude_exposure_under_30_days": policies.loc[~policies["QAExposureLt30Days"], OUTCOME_COLUMNS],
        "cap_claim_amount_at_p99_9": policies[OUTCOME_COLUMNS].assign(
            ClaimAmountTotal=policies["IDpol"].map(capped_totals).fillna(0.0)
        ),
    }
    rows = []
    for scenario, dataset in scenarios.items():
        exposure, claim_count, loss = dataset.sum()
        rows.append({
            "scenario": scenario,
            "policy_rows": len(dataset),
            "exposure_years": exposure,
            "claim_rows": int(claim_count),
            "observed_loss": loss,
            "frequency": claim_count / exposure,
            "severity": loss / claim_count,
            "observed_pure_premium": loss / exposure,
        })
    results = pd.DataFrame(rows)
    for metric in METRICS:
        results[f"{metric}_change_pct"] = 100 * (results[metric] / results.at[0, metric] - 1)
    return results


def main():
    policies = pd.read_parquet(POLICIES_PATH)
    claims = pd.read_parquet(CLAIMS_PATH)
    amounts = claims["ClaimAmount"]
    top_claim_count = ceil(len(claims) / 100)
    large_claim_cap = float(amounts.quantile(0.999))
    amount_mode, amount_mode_count = next(iter(amounts.value_counts().items()))
    amount_total = float(amounts.sum())
    precision = risk_group_precision(policies)
    sparse_by_factor = {}
    for factor, groups in precision.groupby("factor"):
        half_width = groups["observed_pure_premium_95pct_relative_half_width_pct"]
        sparse_by_factor[factor] = {
            "groups": len(groups),
            "claim_rows_min": int(groups["claim_rows"].min()),
            "groups_under_30_claims": int((groups["claim_rows"] < 30).sum()),
            "groups_pure_premium_half_width_over_30pct_or_undefined": int(
                (half_width.isna() | (half_width > 30)).sum()
            ),
        }

    profile = {
        "policy_rows": len(policies),
        "claim_rows": len(claims),
        "claiming_policy_rows": int((policies["ClaimNb"] > 0).sum()),
        "exposure_years": float(policies["Exposure"].sum()),
        "loss_amount_total": amount_total,
        "exposure_min_years": float(policies["Exposure"].min()),
        "exposure_max_years": float(policies["Exposure"].max()),
        "policies_exposure_over_one_year": int(policies["QAExposureOverYear"].sum()),
        "policies_exposure_under_30_days": int(policies["QAExposureLt30Days"].sum()),
        "policies_with_five_or_more_claims": int((policies["ClaimNb"] >= 5).sum()),
        "rows_with_repeated_policy_and_claim_amount": int(claims["QARepeatedIDAmount"].sum()),
        "additional_rows_with_repeated_policy_and_claim_amount": int(claims.duplicated(["IDpol", "ClaimAmount"]).sum()),
        "risk_values_outside_documented_bounds": {
            "driver_age_below_18": int((policies["DrivAge"] < 18).sum()),
            "vehicle_age_below_zero": int((policies["VehAge"] < 0).sum()),
            "bonus_malus_outside_50_to_350": int((~policies["BonusMalus"].between(50, 350)).sum()),
            "density_below_zero": int((policies["Density"] < 0).sum()),
            "area_outside_A_to_F": int((~policies["Area"].isin(list("ABCDEF"))).sum()),
        },
        "claim_amount_mode": float(amount_mode),
        "claim_amount_mode_rows": int(amount_mode_count),
        "claim_amount_max": float(amounts.max()),
        "top_one_pct_claim_count_rounded_up": top_claim_count,
        "top_one_pct_share_of_total_loss_pct": float(100 * amounts.nlargest(top_claim_count).sum() / amount_total),
        "claim_amount_cap_p99_9": large_claim_cap,
        "groups_by_factor": sparse_by_factor,
        "portfolio_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "portfolio_bootstrap_seed": BOOTSTRAP_SEED,
        "portfolio_bootstrap": bootstrap_intervals(policies, np.random.default_rng(BOOTSTRAP_SEED)),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "data_quality_review.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    precision.to_csv(OUTPUT_DIR / "risk_group_precision.csv", index=False, float_format="%.8f")
    sensitivity(policies, claims, large_claim_cap).to_csv(
        OUTPUT_DIR / "data_quality_sensitivity.csv", index=False, float_format="%.8f"
    )
    print("Data quality, risk-group precision and sensitivity tables written")


if __name__ == "__main__":
    main()
