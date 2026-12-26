"""Construct exposure-weighted actuarial rates and score contracts with them."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from baseline_model import PROJECT_DIR, risk_bands


OUTPUT_DIR = PROJECT_DIR / "outputs" / "credibility"
GROUPS = ["driver_age", "bonus_malus"]
COMBINED_METHOD = "credibility_plus_excess_p999"
SPLIT_METHOD = "limited_plus_excess_p999"
PRIMARY_METHODS = ("raw_experience", "credibility_full_loss", SPLIT_METHOD, COMBINED_METHOD)
CAP_SCENARIOS = {"p999": 0.999, "p99": 0.99}
CONFIDENCE = 0.95
TOLERANCE = 0.10
TOLERANCE_SCENARIOS = {"tol05": 0.05, "tol15": 0.15}
RATE_METHODS = (
    *PRIMARY_METHODS, "limited_plus_excess_p99", "credibility_plus_excess_p99",
    *(f"{COMBINED_METHOD}_{label}" for label in TOLERANCE_SCENARIOS),
)


def rating_features(features):
    by_factor = {feature["factor"]: feature for feature in features}
    return [by_factor[factor] for factor in GROUPS]


def group_rates(table, portfolio_rate):
    same_bonus = table[["exposure_years", "loss"]].groupby(level="bonus_malus").transform("sum")
    peers = same_bonus - table[["exposure_years", "loss"]]
    useful_peer = (peers["exposure_years"] > 0) & (peers["loss"] > 0)
    complement = (peers["loss"] / peers["exposure_years"].where(useful_peer)).fillna(portfolio_rate)
    observed = table["loss"] / table["exposure_years"].replace(0, np.nan)
    rate = observed.fillna(complement)
    return pd.DataFrame({
        "observed_rate": observed,
        "group_rate": rate,
        "complement_rate": complement,
        "complement_source": np.where(useful_peer, "same_bonus_other_ages", "portfolio"),
        "observed_zero_or_missing": observed.isna() | (observed == 0),
    }, index=table.index)


def credibility_weights(group_exposure, process_variance, portfolio_rate, tolerance):
    z_score = norm.ppf((1 + CONFIDENCE) / 2)
    full_exposure = process_variance * (z_score / (tolerance * portfolio_rate)) ** 2
    if not np.isfinite(full_exposure) or full_exposure <= 0:
        raise ValueError("The full-credibility exposure must be finite and positive")
    return np.minimum(1.0, np.sqrt(group_exposure / full_exposure)), float(full_exposure)


def loss_layer(policies, keys, exposure_table, loss):
    observed = loss.groupby([keys[factor] for factor in GROUPS], observed=True).sum()
    layer = exposure_table.assign(loss=observed.reindex(exposure_table.index, fill_value=0.0))
    exposure = policies["Exposure"]
    portfolio_rate = loss.sum() / exposure.sum()
    rates = group_rates(layer, portfolio_rate)
    group_rate_by_policy = rates["observed_rate"].reindex(pd.MultiIndex.from_frame(keys)).to_numpy()
    residuals = loss.to_numpy() - exposure.to_numpy() * group_rate_by_policy
    nonempty_groups = int((layer["exposure_years"] > 0).sum())
    if len(policies) <= nonempty_groups or portfolio_rate <= 0:
        raise ValueError("Credibility requires positive losses and within-group replication")
    process_variance = np.sum(residuals ** 2 / exposure.to_numpy()) / (len(policies) - nonempty_groups)
    rates["loss"] = layer["loss"]
    return rates, float(process_variance), float(portfolio_rate)


def blend(rates, weight, excess_rate=0.0):
    blended = weight * rates["group_rate"] + (1 - weight) * rates["complement_rate"] + excess_rate
    return blended.where(blended > 0, rates["complement_rate"] + excess_rate)


def fit_rate_table(policies, claims, features):
    if not policies["IDpol"].is_unique or not policies.index.is_unique:
        raise ValueError("Fitting requires one row per contract with a unique index")
    for column in (policies["Exposure"], claims["ClaimAmount"]):
        if not (np.isfinite(column) & (column > 0)).all() or column.isna().any():
            raise ValueError(f"{column.name} must be positive and finite")
    keys = risk_bands(policies, features)
    levels = [feature["levels"] for feature in features]
    grid = pd.MultiIndex.from_product(levels, names=GROUPS)
    table = policies.join(keys).groupby(GROUPS, observed=True).agg(
        contracts=("IDpol", "size"), exposure_years=("Exposure", "sum"), claims=("ClaimNb", "sum"),
        observed_full_loss=("ClaimAmountTotal", "sum"),
    ).reindex(grid, fill_value=0)
    exposure_table = table[["exposure_years"]]
    total_exposure = table["exposure_years"].sum()
    linked = claims.groupby("IDpol")["ClaimAmount"].agg(["size", "sum"]).reindex(policies["IDpol"], fill_value=0)
    if len(claims) != linked["size"].sum() or not np.array_equal(linked["size"], policies["ClaimNb"]) or not np.allclose(
        linked["sum"], policies["ClaimAmountTotal"], rtol=0, atol=1e-7
    ):
        raise ValueError("The rate-table claims and losses must match the fitting contracts")

    full, variance, mean = loss_layer(policies, keys, exposure_table, policies["ClaimAmountTotal"])
    full_weight, full_threshold = credibility_weights(table["exposure_years"], variance, mean, TOLERANCE)
    table["raw_observed_rate"] = full["observed_rate"]
    table["raw_fallback"] = full["observed_zero_or_missing"]
    table["raw_experience"] = full["observed_rate"].where(~table["raw_fallback"], full["complement_rate"])
    table["full_loss_z"] = full_weight
    table["full_loss_complement"] = full["complement_rate"]
    table["full_loss_complement_source"] = full["complement_source"]
    table["credibility_full_loss"] = blend(full, full_weight)
    diagnostics = {"full_loss": {"process_variance": variance, "portfolio_rate": mean, "full_exposure": full_threshold}}

    for scenario, percentile in CAP_SCENARIOS.items():
        cap = float(claims["ClaimAmount"].quantile(percentile))
        limited_amount = claims["ClaimAmount"].clip(upper=cap)
        excess_amount = claims["ClaimAmount"] - limited_amount
        limited = policies["IDpol"].map(limited_amount.groupby(claims["IDpol"]).sum()).fillna(0.0)
        excess = policies["ClaimAmountTotal"] - limited
        actual_excess = policies["IDpol"].map(excess_amount.groupby(claims["IDpol"]).sum()).fillna(0.0)
        np.testing.assert_allclose(excess, actual_excess, rtol=0, atol=1e-7)
        excess_rate = float(excess_amount.sum() / total_exposure)

        rates, variance, mean = loss_layer(policies, keys, exposure_table, limited)
        weight, threshold = credibility_weights(table["exposure_years"], variance, mean, TOLERANCE)
        table[f"{scenario}_limited_loss"] = rates["loss"]
        table[f"{scenario}_observed_excess_loss"] = table["observed_full_loss"] - rates["loss"]
        table[f"{scenario}_limited_rate"] = rates["group_rate"]
        table[f"{scenario}_complement_rate"] = rates["complement_rate"]
        table[f"{scenario}_complement_source"] = rates["complement_source"]
        table[f"{scenario}_z"] = weight
        table[f"{scenario}_excess_rate"] = excess_rate
        table[f"limited_plus_excess_{scenario}"] = blend(rates, 1.0, excess_rate)
        table[f"credibility_plus_excess_{scenario}"] = blend(rates, weight, excess_rate)
        diagnostics[scenario] = {
            "claim_amount_cap": cap, "capped_claims": int((excess_amount > 0).sum()),
            "total_excess_loss": float(excess_amount.sum()), "excess_rate": excess_rate,
            "process_variance": variance, "portfolio_rate": mean, "full_exposure": threshold,
        }
        if scenario == "p999":
            for label, tolerance in TOLERANCE_SCENARIOS.items():
                alternative_weight, alternative_threshold = credibility_weights(
                    table["exposure_years"], variance, mean, tolerance,
                )
                table[f"p999_z_{label}"] = alternative_weight
                table[f"{COMBINED_METHOD}_{label}"] = blend(rates, alternative_weight, excess_rate)
                diagnostics[scenario][f"full_exposure_{label}"] = alternative_threshold

        # Splitting redistributes the observed total. Credibility blending need not preserve it.
        fitted_total = (table[f"limited_plus_excess_{scenario}"] * table["exposure_years"]).sum()
        if excess_rate > 0:
            np.testing.assert_allclose(fitted_total, table["observed_full_loss"].sum(), rtol=1e-12)
    if not (table[list(RATE_METHODS)].gt(0) & np.isfinite(table[list(RATE_METHODS)])).all().all():
        raise ValueError("Each cell must have a finite, positive premium")
    return table, diagnostics


def score_rate_table(policies, table, features, methods):
    if not table.index.is_unique:
        raise ValueError("A rate table must have one row per rating cell")
    keys = pd.MultiIndex.from_frame(risk_bands(policies, features))
    premiums = table[methods].reindex(keys).set_axis(policies.index)
    if not (np.isfinite(premiums.to_numpy()) & (premiums.to_numpy() > 0)).all():
        raise ValueError("No positive finite premium is available for at least one contract")
    return premiums
