"""Evaluate claim frequency, positive severity and expected contract loss."""

import numpy as np
import pandas as pd
from scipy.special import xlogy


def pure_premium_errors(exposure, observed_loss, predicted_premium):
    predicted_root = np.sqrt(predicted_premium)
    observed_root = np.sqrt(observed_loss / exposure)
    tweedie = 4 * (observed_root - predicted_root) ** 2 / predicted_root
    absolute_loss_error = np.abs(observed_loss - predicted_premium * exposure)
    return tweedie, absolute_loss_error


def aggregate_calibration(policies, predictions):
    exposure = policies["Exposure"].sum()
    actual_claims = policies["ClaimNb"].sum()
    expected_claims = predictions["expected_claim_count"].sum()
    actual_loss = policies["ClaimAmountTotal"].sum()
    expected_loss = predictions["expected_loss"].sum()
    severity_on_actual_claims = (policies["ClaimNb"] * predictions["expected_claim_severity"]).sum()
    return {
        "contracts": len(policies), "exposure_years": exposure,
        "actual_claims": int(actual_claims), "expected_claims": expected_claims,
        "actual_loss": actual_loss, "expected_loss": expected_loss,
        "frequency_oe": actual_claims / expected_claims,
        "severity_oe": actual_loss / severity_on_actual_claims if actual_claims else np.nan,
        "pure_premium_oe": actual_loss / expected_loss,
        "actual_pure_premium": actual_loss / exposure, "expected_pure_premium": expected_loss / exposure,
    }


def evaluate(policies, claims, predictions):
    exposure = policies["Exposure"].to_numpy(dtype="float64")
    observed_count = policies["ClaimNb"].to_numpy(dtype="float64")
    expected_count = predictions["expected_claim_count"].to_numpy()
    observed_loss = policies["ClaimAmountTotal"].to_numpy(dtype="float64")

    severity_by_id = pd.Series(predictions["expected_claim_severity"].to_numpy(), index=policies["IDpol"])
    observed_severity = claims["ClaimAmount"].to_numpy(dtype="float64")
    expected_severity = claims["IDpol"].map(severity_by_id).to_numpy()
    severity_ratio = observed_severity / expected_severity

    poisson = 2 * (xlogy(observed_count, observed_count / expected_count) - observed_count + expected_count)
    log_severity_ratio = np.log(severity_ratio)
    gamma = 2 * (np.expm1(log_severity_ratio) - log_severity_ratio)
    tweedie, absolute_loss_error = pure_premium_errors(
        exposure, observed_loss, predictions["expected_pure_premium"].to_numpy(),
    )

    return {
        **aggregate_calibration(policies, predictions),
        "poisson_deviance_per_policy_year": poisson.sum() / exposure.sum(),
        "mean_gamma_deviance": gamma.mean(),
        "tweedie_p1_5_deviance_per_policy_year": np.average(tweedie, weights=exposure),
        "severity_mae": np.abs(observed_severity - expected_severity).mean(),
        "loss_mae_per_policy_year": absolute_loss_error.sum() / exposure.sum(),
    }


def holdout_calibration(policies, bands, predictions):
    rows = [{"factor": "portfolio", "group": "all", **aggregate_calibration(policies, predictions)}]
    for factor in bands:
        for level, group in policies.groupby(bands[factor], observed=True):
            rows.append({
                "factor": factor, "group": level, **aggregate_calibration(group, predictions.loc[group.index]),
            })
    return pd.DataFrame(rows)
