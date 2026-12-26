"""Fit and evaluate the local Poisson–Gamma baseline on Project 1's fixed split."""

from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from statsmodels.genmod.families import Gamma, Poisson, links
from statsmodels.genmod.generalized_linear_model import GLM

from baseline_evaluation import evaluate, holdout_calibration
from baseline_model import (
    MODEL_PATH, MODEL_VERSION, PROJECT_DIR, design_matrix, expected_outcomes, predict, risk_bands,
)


PROJECT1_DIR = PROJECT_DIR.parent / "01_data_analysis"
PROCESSED_DIR = PROJECT1_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"
REFERENCES = {"driver_age": "35-44", "vehicle_age": "0-2", "bonus_malus": "<=50", "density": "0-99"}


def feature_spec():
    # Reuse the Project 1 cut points. Save them in the model for standalone scoring.
    if str(PROJECT1_DIR / "src") not in sys.path:
        sys.path.insert(0, str(PROJECT1_DIR / "src"))
    from audit_sample import PRIMARY_BANDS

    return [
        {"factor": factor, "column": column, "levels": labels, "reference": REFERENCES[factor],
         "edges": [float(edge) if np.isfinite(edge) else None for edge in edges]}
        for factor, (column, edges, labels) in PRIMARY_BANDS.items()
    ]


def load_project1_sample(features):
    metadata = json.loads((PROJECT1_DIR / "outputs" / "tables" / "eda_sample.json").read_text(encoding="utf-8"))
    split = pd.read_parquet(PROCESSED_DIR / "policy_split.parquet")
    digest = sha256(split.to_csv(index=False, lineterminator="\n").encode("ascii")).hexdigest()
    if digest != metadata["assignment_sha256"]:
        raise ValueError("The contract assignments differ from the frozen Project 1 split")
    if split["sample_role"].value_counts().to_dict() != {
        "eda": metadata["eda_policy_count"], "holdout": metadata["holdout_policy_count"],
    }:
        raise ValueError("The saved split does not contain the recorded cohorts")

    columns = ["IDpol", "Exposure", "ClaimNb", "ClaimAmountTotal", *(feature["column"] for feature in features)]
    policies = pd.read_parquet(PROCESSED_DIR / "policies.parquet", columns=columns)
    if len(policies) != len(split):
        raise ValueError("Project 1 policy count differs from the partition size")
    policies = policies.merge(split, on="IDpol", how="left", validate="one_to_one")
    policies = policies.sort_values("IDpol").reset_index(drop=True)
    exposure = policies["Exposure"].to_numpy()
    if policies["sample_role"].isna().any() or not (np.isfinite(exposure) & (exposure > 0)).all():
        raise ValueError("Every contract must have an assigned cohort and positive finite exposure")

    claims = pd.read_parquet(PROCESSED_DIR / "claims.parquet", columns=["IDpol", "ClaimAmount", "SourceClaimRow"])
    if not np.array_equal(np.sort(claims["SourceClaimRow"]), np.arange(1, len(claims) + 1)):
        raise ValueError("Source claim row identifiers must cover each raw record exactly once")
    claims = claims.merge(split, on="IDpol", how="left", validate="many_to_one")
    claims = claims.sort_values("SourceClaimRow").reset_index(drop=True)
    amounts = claims["ClaimAmount"].to_numpy()
    if claims["sample_role"].isna().any() or not (np.isfinite(amounts) & (amounts > 0)).all():
        raise ValueError("Every severity record must link to a known contract and have a positive finite loss")
    linked = claims.groupby("IDpol")["ClaimAmount"].agg(["size", "sum"]).reindex(policies["IDpol"], fill_value=0)
    if not np.array_equal(linked["size"], policies["ClaimNb"]) or not np.allclose(
        linked["sum"], policies["ClaimAmountTotal"], rtol=0, atol=1e-7,
    ):
        raise ValueError("Project 1 policy counts or losses do not match the linked claims")
    return policies, claims, metadata


def fit_models(policies, claims, features, metadata):
    bands = risk_bands(policies, features)
    cells = policies[["ClaimNb", "Exposure"]].join(bands).groupby(list(bands.columns), observed=True).sum().reset_index()
    frequency_design = design_matrix(cells, features)
    frequency = GLM(
        cells["ClaimNb"], frequency_design, family=Poisson(link=links.Log()), exposure=cells["Exposure"].to_numpy(),
    ).fit(maxiter=200, tol=1e-9)

    claim_bands = claims.merge(policies[["IDpol"]].join(bands), on="IDpol", how="inner", validate="many_to_one")
    if len(claim_bands) != len(claims):
        raise ValueError("Every training claim must have a training contract")
    severity_design = design_matrix(claim_bands, features)
    severity = GLM(claim_bands["ClaimAmount"], severity_design, family=Gamma(link=links.Log())).fit(maxiter=200, tol=1e-9)

    fits = {"frequency": frequency, "severity": severity}
    if any(not fit.converged or not np.isfinite(fit.params).all() for fit in fits.values()):
        raise RuntimeError("A GLM failed to converge to finite coefficients")
    if any(fit.model.df_model + 1 != len(fit.params) for fit in fits.values()):
        raise RuntimeError("A model design is rank deficient")

    model = {
        "schema_version": MODEL_VERSION, "source_revision": metadata["source_revision"],
        "assignment_sha256": metadata["assignment_sha256"],
        "training_contracts": len(policies), "training_claims": len(claims),
        "features": features, "design_columns": list(frequency_design.columns),
        "coefficients": {component: fit.params.tolist() for component, fit in fits.items()},
        "constant_benchmark": {
            "annual_claim_frequency": float(policies["ClaimNb"].sum() / policies["Exposure"].sum()),
            "expected_claim_severity": float(claims["ClaimAmount"].mean()),
        },
        "diagnostics": {
            "frequency_cells": len(cells), "poisson_iterations": frequency.fit_history["iteration"],
            "gamma_iterations": severity.fit_history["iteration"], "gamma_pearson_dispersion": float(severity.scale),
        },
    }
    return model


def main():
    features = feature_spec()
    policies, claims, metadata = load_project1_sample(features)
    train = policies.loc[policies["sample_role"].eq("eda")]
    training_claims = claims.loc[claims["sample_role"].eq("eda")]
    model = fit_models(train, training_claims, features, metadata)
    print(f"Fitted both GLMs to {len(train):,} development contracts and {len(training_claims):,} claims")

    metrics, calibration = [], []
    for role, label in (("eda", "development"), ("holdout", "holdout")):
        subset = policies.loc[policies["sample_role"].eq(role)]
        linked_claims = claims.loc[claims["sample_role"].eq(role)]
        constant = model["constant_benchmark"]
        comparisons = {
            "constant": expected_outcomes(subset["Exposure"], constant["annual_claim_frequency"],
                                          constant["expected_claim_severity"], subset.index),
            "poisson_gamma_glm": predict(subset, model),
        }
        for name, predicted in comparisons.items():
            metrics.append({"sample": label, "model": name, **evaluate(subset, linked_claims, predicted)})
        if role == "eda":
            mean_count = comparisons["poisson_gamma_glm"]["expected_claim_count"]
            squared_pearson = ((subset["ClaimNb"] - mean_count) ** 2 / mean_count).sum()
            model["diagnostics"]["poisson_contract_pearson_dispersion"] = float(
                squared_pearson / (len(subset) - len(model["design_columns"]))
            )
        else:
            bands = risk_bands(subset, features)
            for name, predicted in comparisons.items():
                calibration.append(holdout_calibration(subset, bands, predicted).assign(model=name))
            holdout_scores = subset[["IDpol", "Exposure"]].join(comparisons["poisson_gamma_glm"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    coefficient_rows = [
        {"component": component, "term": term, "log_coefficient": coefficient,
         "multiplicative_factor": np.exp(coefficient)}
        for component, coefficients in model["coefficients"].items()
        for term, coefficient in zip(model["design_columns"], coefficients, strict=True)
    ]
    pd.DataFrame(coefficient_rows).to_csv(OUTPUT_DIR / "baseline_coefficients.csv", index=False, float_format="%.10f")
    pd.DataFrame(metrics).to_csv(OUTPUT_DIR / "baseline_metrics.csv", index=False, float_format="%.10f")
    pd.concat(calibration, ignore_index=True).to_csv(OUTPUT_DIR / "holdout_calibration.csv", index=False, float_format="%.10f")
    holdout_scores.to_parquet(OUTPUT_DIR / "holdout_predictions.parquet", index=False)
    print(f"Evaluated both models on {len(holdout_scores):,} frozen holdout contracts")


if __name__ == "__main__":
    main()
