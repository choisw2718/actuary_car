"""Fit and validate the credibility and large-loss rate tables locally."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from baseline_evaluation import pure_premium_errors
from baseline_model import MODEL_PATH, predict, risk_bands
from credibility_rates import (
    COMBINED_METHOD, CONFIDENCE, GROUPS, OUTPUT_DIR, PRIMARY_METHODS, RATE_METHODS, SPLIT_METHOD, TOLERANCE,
    fit_rate_table, rating_features, score_rate_table,
)
from fit_baseline import feature_spec, fit_models, load_project1_sample


FOLDS = 5
FOLD_SEED = 20261229
REPEAT_SEEDS = (101, 102, 103, 104)  # Descriptive only. Never reselect on these runs.
BOOTSTRAP_SEED = 20261230
SMALL_CLAIM_COUNT = 50
DEVIANCE = "tweedie_p1_5_deviance_per_policy_year"


def create_folds(policies, seed=FOLD_SEED):
    ordered_ids = np.sort(policies["IDpol"].to_numpy())
    shuffled = np.random.default_rng(seed).permutation(len(ordered_ids))
    folds = np.empty(len(ordered_ids), dtype="int8")
    folds[shuffled] = (np.arange(len(ordered_ids)) % FOLDS) + 1
    return pd.Series(folds, index=pd.Index(ordered_ids, name="IDpol"), name="fold")


def score_methods(policies, table, glm, features):
    scores = score_rate_table(policies, table, features, list(RATE_METHODS))
    scores.insert(0, "poisson_gamma_glm", predict(policies, glm)["expected_pure_premium"])
    benchmark = glm["constant_benchmark"]
    scores.insert(0, "constant", benchmark["annual_claim_frequency"] * benchmark["expected_claim_severity"])
    return scores


def evaluate(policies, premiums):
    if not premiums.index.equals(policies.index):
        raise ValueError("Premium rows must match the policy rows in order")
    exposure = policies["Exposure"].to_numpy()
    observed = policies["ClaimAmountTotal"].to_numpy()
    total_exposure = exposure.sum()
    actual = observed.sum()
    rows = []
    for method in premiums:
        annual = premiums[method].to_numpy()
        expected = np.dot(annual, exposure)
        deviance, absolute_error = pure_premium_errors(exposure, observed, annual)
        rows.append({
            "method": method, "contracts": len(policies), "exposure_years": total_exposure,
            "claims": int(policies["ClaimNb"].sum()),
            "actual_loss": actual, "expected_loss": expected, "pure_premium_oe": actual / expected,
            "actual_pure_premium": actual / total_exposure, "expected_pure_premium": expected / total_exposure,
            DEVIANCE: np.average(deviance, weights=exposure),
            "loss_mae_per_policy_year": absolute_error.sum() / total_exposure,
        })
    return pd.DataFrame(rows)


def training_counts(policies, rates, bands):
    keys = pd.MultiIndex.from_frame(risk_bands(policies, bands))
    return rates["claims"].reindex(keys).set_axis(policies.index).astype("int64")


def internal_validation(development, claims, folds, features, metadata):
    policy_fold = development["IDpol"].map(folds)
    claim_fold = claims["IDpol"].map(folds)
    if policy_fold.isna().any() or claim_fold.isna().any():
        raise ValueError("Development contracts and claims must all map to an internal fold")
    scores, fold_metrics, fold_rates, counts = [], [], [], []
    bands = rating_features(features)
    for fold in range(1, FOLDS + 1):
        fitting = development.loc[policy_fold.ne(fold)]
        fitting_claims = claims.loc[claim_fold.ne(fold)]
        validation = development.loc[policy_fold.eq(fold)]
        rates, diagnostics = fit_rate_table(fitting, fitting_claims, bands)
        counts.append(training_counts(validation, rates, bands))
        glm = fit_models(fitting, fitting_claims, features, metadata)
        predicted = score_methods(validation, rates, glm, bands)
        scores.append(predicted)
        metrics = evaluate(validation, predicted).assign(
            fold=fold, p999_cap=diagnostics["p999"]["claim_amount_cap"], p99_cap=diagnostics["p99"]["claim_amount_cap"],
        )
        fold_metrics.append(metrics)
        fold_rates.append(rates[["claims", "exposure_years", "raw_fallback", "p999_z", *RATE_METHODS]]
                          .reset_index().assign(fold=fold))
        print(f"Internal fold {fold}/{FOLDS}: {len(validation):,} validation contracts", flush=True)
    out_of_fold = pd.concat(scores).sort_index()
    if not out_of_fold.index.equals(development.index):
        raise ValueError("Each development contract must be scored exactly once outside its fitting fold")
    return out_of_fold, pd.concat(fold_metrics), pd.concat(fold_rates), pd.concat(counts).sort_index()


def rate_stability(rates, fold_rates):
    by_method = fold_rates.melt(id_vars=[*GROUPS, "fold"], value_vars=RATE_METHODS,
                                var_name="method", value_name="pure_premium")
    stability = by_method.groupby([*GROUPS, "method"])["pure_premium"].agg(
        fold_count="size", fold_mean="mean", fold_std="std", fold_min="min", fold_max="max",
    ).reset_index()
    stability["fold_cv"] = stability["fold_std"] / stability["fold_mean"]
    stability = stability.merge(rates[["claims", "exposure_years"]].reset_index(), on=GROUPS, validate="many_to_one")
    stability["small_claim_group"] = stability["claims"].lt(SMALL_CLAIM_COUNT)
    return stability


def evaluate_cells(policies, premiums, features):
    keys = risk_bands(policies, features)
    rows = []
    for (age, bonus), group in policies.groupby([keys[factor] for factor in GROUPS], observed=True):
        rows.append(evaluate(group, premiums.loc[group.index]).assign(driver_age=age, bonus_malus=bonus))
    return pd.concat(rows, ignore_index=True)


def segment_metrics(policies, scores, counts, sample):
    if not counts.index.equals(policies.index) or counts.isna().any():
        raise ValueError("Every scored policy needs a claim count from its fitting sample")
    sparse = counts.lt(SMALL_CLAIM_COUNT)
    rows = []
    for name, mask in (("sparse", sparse), ("other", ~sparse)):
        if mask.any():
            rows.append(evaluate(policies.loc[mask], scores.loc[mask]).assign(sample=sample, segment=name))
    return pd.concat(rows, ignore_index=True)


def repeat_summary(development, scores, counts, seed):
    # Each row pools individual out-of-fold predictions, not equally weighted fold means.
    sparse = counts.lt(SMALL_CLAIM_COUNT)
    overall = evaluate(development, scores).assign(segment="all")
    subset = evaluate(development.loc[sparse], scores.loc[sparse]).assign(segment="sparse")
    return pd.concat([overall, subset], ignore_index=True).assign(seed=seed)


def loss_layers(policies, claims, scores, bands, diagnostics):
    """Reconcile observed and predicted loss for the p999 split, including cells with no claims."""
    cap = diagnostics["p999"]["claim_amount_cap"]
    excess = (claims["ClaimAmount"] - cap).clip(lower=0)
    excess_totals = excess.groupby(claims["IDpol"]).sum()
    excess_counts = excess.gt(0).groupby(claims["IDpol"]).sum()
    frame = risk_bands(policies, bands).assign(
        contracts=1, exposure_years=policies["Exposure"], claims=policies["ClaimNb"],
        over_cap_claims=policies["IDpol"].map(excess_counts).fillna(0).astype(int),
        actual_loss=policies["ClaimAmountTotal"], expected_loss=scores[SPLIT_METHOD] * policies["Exposure"],
        actual_excess=policies["IDpol"].map(excess_totals).fillna(0),
        expected_excess=diagnostics["p999"]["excess_rate"] * policies["Exposure"],
    )
    cells = frame.groupby(GROUPS, observed=True).sum()
    total = cells.sum().to_frame().T.assign(driver_age="all", bonus_malus="all")
    result = pd.concat([total, cells.reset_index()], ignore_index=True)
    result[["contracts", "claims", "over_cap_claims"]] = result[["contracts", "claims", "over_cap_claims"]].astype(int)
    for kind in ("actual", "expected"):
        result[f"{kind}_limited"] = result[f"{kind}_loss"] - result[f"{kind}_excess"]
    for layer in ("limited", "excess", "loss"):
        result[f"{layer}_gap"] = result[f"actual_{layer}"] - result[f"expected_{layer}"]
        result[f"{layer}_oe"] = result[f"actual_{layer}"] / result[f"expected_{layer}"]
    np.testing.assert_allclose(result["limited_gap"] + result["excess_gap"], result["loss_gap"], atol=1e-7)
    np.testing.assert_allclose(result.at[0, "actual_limited"], claims["ClaimAmount"].clip(upper=cap).sum())
    return result


def influence_metrics(policies, claims, premiums):
    """Change only the observed loss. Keep all policies, exposure and predictions fixed."""
    rows = []
    for k in (0, 1, 2):
        largest = claims.nlargest(k, "ClaimAmount")
        removed = policies["IDpol"].map(largest.groupby("IDpol")["ClaimAmount"].sum()).fillna(0)
        remaining = policies["ClaimAmountTotal"] - removed
        if remaining.min() < -1e-7:
            raise ValueError("Claim removal exceeds the contract total")
        adjusted = policies.assign(ClaimAmountTotal=remaining.clip(lower=0))
        rows.append(evaluate(adjusted, premiums).assign(top_claims_subtracted=k, amount_subtracted=removed.sum()))
    return pd.concat(rows, ignore_index=True)


def paired_uncertainty(holdout, scores, selected):
    from review_data_quality import BOOTSTRAP_REPLICATES, bootstrap_totals

    exposure = holdout["Exposure"].to_numpy()
    loss = holdout["ClaimAmountTotal"].to_numpy()
    design = pd.DataFrame({"exposure": exposure, "actual_loss": loss})
    methods = list(dict.fromkeys(("poisson_gamma_glm", "raw_experience", COMBINED_METHOD, selected, "constant")))
    for method in methods:
        predicted = scores[method].to_numpy()
        deviance, _ = pure_premium_errors(exposure, loss, predicted)
        design[f"{method}_loss"] = predicted * exposure
        design[f"{method}_deviance"] = deviance * exposure
    draws = pd.DataFrame(
        bootstrap_totals(design, list(design.columns), np.random.default_rng(BOOTSTRAP_SEED)), columns=design.columns,
    )
    intervals = {"bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "oe_95": {}, "deviance_difference_95": {}}
    for method in methods:
        oe = draws["actual_loss"] / draws[f"{method}_loss"]
        intervals["oe_95"][method] = np.quantile(oe, [0.025, 0.975]).tolist()
    for contender in dict.fromkeys((COMBINED_METHOD, selected, "poisson_gamma_glm")):
        for reference in ("poisson_gamma_glm", "raw_experience", "constant"):
            if contender != reference:
                delta = (draws[f"{contender}_deviance"] - draws[f"{reference}_deviance"]) / draws["exposure"]
                intervals["deviance_difference_95"][f"{contender}_minus_{reference}"] = np.quantile(
                    delta, [0.025, 0.975],
                ).tolist()
    return intervals


def main():
    features = feature_spec()
    baseline = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    policies, claims, metadata = load_project1_sample(features)
    if (baseline["assignment_sha256"] != metadata["assignment_sha256"] or baseline["features"] != features
            or baseline["source_revision"] != metadata["source_revision"]):
        raise ValueError("The existing baseline does not match the frozen split and feature definitions")
    development = policies.loc[policies["sample_role"].eq("eda")]
    development_claims = claims.loc[claims["sample_role"].eq("eda")]
    bands = rating_features(features)
    folds = create_folds(development)
    oof, fold_metrics, fold_rates, counts = internal_validation(development, development_claims, folds, features, metadata)
    internal = evaluate(development, oof)
    best = internal.loc[internal["method"].isin(PRIMARY_METHODS)].sort_values(
        DEVIANCE, kind="stable",
    ).iloc[0]
    selected = best["method"]
    rates, diagnostics = fit_rate_table(development, development_claims, bands)
    rates["selected_pure_premium"] = rates[selected]
    stability = rate_stability(rates, fold_rates)

    # Cap thresholds, group rates and the internal ranking are fixed before holdout scoring.
    print(f"Fixed rate table. Lowest internal deviance among the primary actuarial variants: {selected}", flush=True)
    segments = [segment_metrics(development, oof, counts, "internal_oof")]
    repeats = [repeat_summary(development, oof, counts, FOLD_SEED)]
    for seed in REPEAT_SEEDS:
        print(f"Development sensitivity only, seed {seed}", flush=True)
        other_scores, _, _, other_counts = internal_validation(
            development, development_claims, create_folds(development, seed), features, metadata,
        )
        repeats.append(repeat_summary(development, other_scores, other_counts, seed))
    holdout = policies.loc[policies["sample_role"].eq("holdout")]
    if holdout["IDpol"].isin(folds.index).any():
        raise ValueError("The holdout sample must remain outside internal validation")
    scores = score_methods(holdout, rates, baseline, bands)
    segments.append(segment_metrics(holdout, scores, training_counts(holdout, rates, bands), "holdout"))
    holdout_claims = claims.loc[claims["sample_role"].eq("holdout")]
    layers = loss_layers(holdout, holdout_claims, scores, bands, diagnostics)
    influence = influence_metrics(holdout, holdout_claims, scores)
    evaluated = evaluate(holdout, scores)
    uncertainty = paired_uncertainty(holdout, scores, selected)
    summaries = {
        "source_revision": metadata["source_revision"], "assignment_sha256": metadata["assignment_sha256"],
        "rating_features": bands, "primary_rate_table": selected, "best_primary_variant_by_internal_deviance": selected,
        "primary_candidates": PRIMARY_METHODS, "selection_metric": DEVIANCE, "credibility_scenario": COMBINED_METHOD,
        "sensitivity_seeds": REPEAT_SEEDS, "sparse_definition": "claims in fitting cell < small_claim_count",
        "internal_folds": FOLDS, "fold_seed": FOLD_SEED,
        "fold_assignment_sha256": sha256(folds.to_csv(lineterminator="\n").encode("ascii")).hexdigest(),
        "confidence": CONFIDENCE, "relative_tolerance": TOLERANCE, "small_claim_count": SMALL_CLAIM_COUNT,
        "development_diagnostics": diagnostics, "holdout_uncertainty": uncertainty,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rates.to_csv(OUTPUT_DIR / "rate_table.csv", float_format="%.10f")
    summaries["rate_table_sha256"] = sha256((OUTPUT_DIR / "rate_table.csv").read_bytes()).hexdigest()
    predictions = holdout[["IDpol", "Exposure"]].join(scores[list(PRIMARY_METHODS)])
    predictions["expected_pure_premium"] = scores[selected]
    predictions["expected_loss"] = scores[selected] * predictions["Exposure"]
    predictions.to_parquet(OUTPUT_DIR / "holdout_rate_predictions.parquet", index=False)
    fold_rates.to_csv(OUTPUT_DIR / "fold_rates.csv", index=False, float_format="%.10f")
    pd.concat(segments).to_csv(OUTPUT_DIR / "segment_metrics.csv", index=False, float_format="%.10f")
    pd.concat(repeats).to_csv(OUTPUT_DIR / "repeat_validation.csv", index=False, float_format="%.10f")
    layers.to_csv(OUTPUT_DIR / "holdout_loss_layers.csv", index=False, float_format="%.10f")
    influence.to_csv(OUTPUT_DIR / "holdout_influence.csv", index=False, float_format="%.10f")
    pd.concat([internal.assign(sample="internal_oof"), evaluated.assign(sample="holdout")], ignore_index=True).to_csv(
        OUTPUT_DIR / "comparison.csv", index=False, float_format="%.10f",
    )
    fold_metrics.to_csv(OUTPUT_DIR / "internal_folds.csv", index=False, float_format="%.10f")
    stability.to_csv(OUTPUT_DIR / "rate_stability.csv", index=False, float_format="%.10f")
    evaluate_cells(holdout, scores, bands).to_csv(OUTPUT_DIR / "holdout_cells.csv", index=False, float_format="%.10f")
    (OUTPUT_DIR / "validation.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(rates)} rating cells and evaluated {len(holdout):,} fixed holdout contracts")


if __name__ == "__main__":
    main()
