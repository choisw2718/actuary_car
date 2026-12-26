"""Independently audit saved Project 2 results without overwriting any model outputs."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import rdata


PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT.parent / "01_data_analysis" / "data" / "processed"
OUTPUTS = PROJECT / "outputs"
REVIEWED = OUTPUTS / "credibility"
RAW = "raw_experience"
LIMITED = "limited_plus_excess_p999"
CREDIBILITY = "credibility_plus_excess_p999"
FULL = "credibility_full_loss"
METHODS = [RAW, FULL, LIMITED, CREDIBILITY]
VARIANTS = [*METHODS, "limited_plus_excess_p99", "credibility_plus_excess_p99",
            f"{CREDIBILITY}_tol05", f"{CREDIBILITY}_tol15"]
DEVIANCE = "tweedie_p1_5_deviance_per_policy_year"


def verify_source(policies, claims, config):
    p1 = PROJECT.parent / "01_data_analysis"
    audit = json.loads((p1 / "outputs/tables/data_audit.json").read_text(encoding="utf-8"))
    sample = json.loads((p1 / "outputs/tables/eda_sample.json").read_text(encoding="utf-8"))
    assert audit["source_revision"] == config["source_revision"] == sample["source_revision"]
    assert sample["assignment_sha256"] == config["assignment_sha256"]
    for name, table, columns in (
        ("freMTPL2freq", policies.sort_values("IDpol"),
         ["IDpol", "Exposure", "ClaimNb", "DrivAge", "VehAge", "BonusMalus", "Density"]),
        ("freMTPL2sev", claims.sort_values("SourceClaimRow"), ["IDpol", "ClaimAmount"]),
    ):
        path = p1 / "data/raw" / f"{name}.rda"
        assert sha256(path.read_bytes()).hexdigest() == audit["source_sha256"][path.name]
        raw = rdata.read_rda(path)[name]
        if name == "freMTPL2freq":
            raw = raw.sort_values("IDpol")
            order = np.random.default_rng(sample["split_seed"]).permutation(len(raw))
            roles = np.full(len(raw), "eda", dtype="<U7")
            roles[order[:len(raw) // 5]] = "holdout"
            np.testing.assert_array_equal(roles, table["sample_role"])
        else:
            np.testing.assert_array_equal(table["SourceClaimRow"], np.arange(1, len(raw) + 1))
        for column in columns:
            np.testing.assert_array_equal(raw[column].to_numpy(float), table[column].to_numpy(float))
    print("Raw R files, all modeling inputs and seeded policy split verified.")


def load_inputs(config):
    split = pd.read_parquet(PROCESSED / "policy_split.parquet")
    digest = sha256(split.to_csv(index=False, lineterminator="\n").encode("ascii")).hexdigest()
    assert digest == config["assignment_sha256"]
    policies = pd.read_parquet(PROCESSED / "policies.parquet").merge(split, on="IDpol", how="left", validate="one_to_one")
    claims = pd.read_parquet(PROCESSED / "claims.parquet")
    assert len(split) == len(policies)
    verify_source(policies, claims, config)
    linked = claims.groupby("IDpol")["ClaimAmount"].agg(["size", "sum"])
    assert linked.index.isin(policies["IDpol"]).all()
    linked = linked.reindex(policies["IDpol"], fill_value=0)
    np.testing.assert_array_equal(linked["size"], policies["ClaimNb"])
    np.testing.assert_allclose(linked["sum"], policies["ClaimAmountTotal"], atol=1e-7, rtol=0)
    for feature in config["rating_features"]:
        policies[feature["factor"]] = band_labels(policies, feature)
    return policies.set_index("IDpol").sort_index(), claims


def band_labels(policies, feature):
    values = policies[feature["column"]].to_numpy()
    edges = [np.inf if edge is None else edge for edge in feature["edges"]]
    assert (np.isfinite(values) & (values >= edges[0]) & (values < edges[-1])).all()
    codes = np.searchsorted(edges[1:-1], values, side="right")
    return np.asarray(feature["levels"])[codes]


def reconstruct_rates(fitting, claims, features, confidence, tolerance):
    keys = [feature["factor"] for feature in features]
    grid = pd.MultiIndex.from_product([feature["levels"] for feature in features], names=keys)
    group = grid.get_indexer(pd.MultiIndex.from_frame(fitting[keys]))
    exposure = fitting["Exposure"].to_numpy()
    amount = claims["ClaimAmount"].to_numpy()
    position = fitting.index.get_indexer(claims["IDpol"])
    assert (position >= 0).all()
    group_exposure = np.bincount(group, weights=exposure, minlength=len(grid))
    assert (group_exposure > 0).all()
    cap = np.quantile(amount, 0.999)
    normal = NormalDist().inv_cdf((1 + confidence) / 2)
    rates = pd.DataFrame(index=grid)
    diagnostics = {}
    for layer, limit in (("full", np.inf), ("p999", cap), ("p99", np.quantile(amount, 0.99))):
        claim_loss = np.minimum(amount, limit)
        excess = np.maximum(amount - limit, 0).sum() / exposure.sum()
        policy_loss = np.bincount(position, weights=claim_loss, minlength=len(fitting))
        cell_loss = np.bincount(group, weights=policy_loss, minlength=len(grid))
        observed = cell_loss / group_exposure
        residual_term = (policy_loss - exposure * observed[group]) ** 2 / exposure
        variance = residual_term.sum() / (len(fitting) - len(grid))
        mean = policy_loss.sum() / exposure.sum()
        full_exposure = variance * (normal / (tolerance * mean)) ** 2
        weight = np.minimum(1, np.sqrt(group_exposure / full_exposure))
        peer = np.empty(len(grid))
        for index, (age, bonus) in enumerate(grid):
            mask = (grid.get_level_values("bonus_malus") == bonus) & (grid.get_level_values("driver_age") != age)
            peer_loss = cell_loss[mask].sum()
            peer[index] = peer_loss / group_exposure[mask].sum() if peer_loss > 0 else mean
        smoothed = observed * weight + peer * (1 - weight)
        if layer == "full":
            rates[RAW] = np.where(observed > 0, observed, peer)
            rates[FULL] = smoothed
        else:
            rates[f"limited_plus_excess_{layer}"] = observed + excess
            rates[f"credibility_plus_excess_{layer}"] = smoothed + excess
            rates[f"{layer}_z"] = weight
            rates[f"{layer}_complement_rate"] = peer
            rates[f"{layer}_limited_rate"] = observed
            rates[f"{layer}_excess_rate"] = excess
            if layer == "p999":
                for label, margin in (("tol05", 0.05), ("tol15", 0.15)):
                    alt = np.minimum(1, np.sqrt(group_exposure / full_exposure) * margin / tolerance)
                    rates[f"p999_z_{label}"] = alt
                    rates[f"{CREDIBILITY}_{label}"] = observed * alt + peer * (1 - alt) + excess
        diagnostics[layer] = {"variance": variance, "full_exposure": full_exposure, "residual_term": residual_term}
    return rates, cap, diagnostics


def metric_table(policies, rates, loss=None):
    exposure = policies["Exposure"].to_numpy()
    loss = policies["ClaimAmountTotal"].to_numpy() if loss is None else loss
    annual = rates.to_numpy()
    weighted_deviance = 4 * (loss[:, None] / np.sqrt(annual)
                            - 2 * np.sqrt(loss * exposure)[:, None] + exposure[:, None] * np.sqrt(annual))
    expected = np.dot(exposure, annual)
    return pd.DataFrame({
        DEVIANCE: weighted_deviance.sum(axis=0) / exposure.sum(),
        "loss_mae_per_policy_year": np.abs(loss[:, None] - annual * exposure[:, None]).sum(axis=0) / exposure.sum(),
        "pure_premium_oe": loss.sum() / expected,
    }, index=rates.columns)


def baseline_rates(policies, claims, development, test, test_claims):
    model = json.loads((OUTPUTS / "baseline_model.json").read_text(encoding="utf-8"))
    feature_labels = {feature["factor"]: band_labels(policies, feature) for feature in model["features"]}
    columns = [np.ones(len(policies))]
    for term in model["design_columns"][1:]:
        factor, level = term.split("=", maxsplit=1)
        columns.append(feature_labels[factor] == level)
    design = np.column_stack(columns)
    frequency = np.exp(design @ model["coefficients"]["frequency"])
    severity = np.exp(design @ model["coefficients"]["severity"])
    dev = policies.index.get_indexer(development.index)
    claim_rows = policies.index.get_indexer(claims["IDpol"])
    np.testing.assert_allclose(
        design[dev].T @ (development["ClaimNb"].to_numpy() - development["Exposure"].to_numpy() * frequency[dev]),
        0, atol=1e-6,
    )
    gamma_score = design[claim_rows].T @ (claims["ClaimAmount"].to_numpy() / severity[claim_rows] - 1)
    np.testing.assert_allclose(gamma_score, 0, atol=1e-4)
    recorded = pd.read_parquet(OUTPUTS / "holdout_predictions.parquet").set_index("IDpol").sort_index()
    pd.testing.assert_index_equal(recorded.index, test.index)
    pos = policies.index.get_indexer(test.index)
    exposure = test["Exposure"].to_numpy()
    expected = frequency[pos] * exposure
    np.testing.assert_allclose(recorded, np.column_stack((
        exposure, frequency[pos], expected, severity[pos], frequency[pos] * severity[pos], expected * severity[pos],
    )), rtol=1e-12)
    # Check the different denominators of the two component deviances.
    count = test["ClaimNb"].to_numpy()
    has_claim = count > 0
    ratio = test_claims["ClaimAmount"].to_numpy() / severity[policies.index.get_indexer(test_claims["IDpol"])]
    metrics = pd.read_csv(OUTPUTS / "baseline_metrics.csv").set_index(["sample", "model"]).loc["holdout", "poisson_gamma_glm"]
    poisson = expected.sum() - count.sum() + np.dot(count[has_claim], np.log(count[has_claim] / expected[has_claim]))
    np.testing.assert_allclose(metrics["poisson_deviance_per_policy_year"], 2 * poisson / exposure.sum(), atol=1e-9)
    np.testing.assert_allclose(metrics["mean_gamma_deviance"], 2 * (ratio - 1 - np.log(ratio)).mean(), atol=1e-9)
    return pd.Series(frequency * severity, index=policies.index)


def verify_segments(policies, rates, sparse, sample):
    reported = pd.read_csv(REVIEWED / "segment_metrics.csv").set_index(["sample", "segment", "method"])
    for label, mask in (("sparse", sparse), ("other", ~sparse)):
        segment = policies[mask]
        metrics = metric_table(segment, rates.loc[mask])
        saved = reported.loc[sample].loc[label].loc[rates.columns]
        np.testing.assert_allclose(metrics, saved[metrics.columns], atol=2e-7, rtol=0)
        assert (saved["contracts"] == len(segment)).all() and (saved["claims"] == segment["ClaimNb"].sum()).all()
        if label == "sparse":
            print(f"{sample} sparse, counts from fitting only: {len(segment):,} contracts, "
                  f"{segment['ClaimNb'].sum():,} claims, {segment['Exposure'].sum():,.6f} exposure")
            print(metrics.loc[METHODS].round(6).to_string())


def verify_layers(test, claims, holdout, keys, cap, rates):
    saved = pd.read_csv(REVIEWED / "holdout_loss_layers.csv").set_index(keys)
    joined = claims.join(test[keys], on="IDpol", validate="many_to_one")
    joined["limited"] = np.minimum(joined["ClaimAmount"], cap)
    joined["above"] = (joined["ClaimAmount"] > cap).astype(int)
    actual = joined.groupby(keys)[["ClaimAmount", "limited", "above"]].sum().reindex(rates.index, fill_value=0)
    exposures = test.groupby(keys)["Exposure"].sum().reindex(rates.index)
    calculated = pd.DataFrame({
        "actual_limited": actual["limited"], "actual_excess": actual["ClaimAmount"] - actual["limited"],
        "over_cap_claims": actual["above"], "expected_limited": rates["p999_limited_rate"] * exposures,
        "expected_excess": rates["p999_excess_rate"] * exposures, "exposure_years": exposures,
    })
    calculated["loss_gap"] = actual["ClaimAmount"] - holdout[LIMITED].mul(test["Exposure"]).groupby(
        [test[k] for k in keys]).sum()
    calculated.loc[("all", "all"), :] = calculated.sum()
    np.testing.assert_allclose(calculated, saved.loc[calculated.index, calculated.columns], atol=1e-6, rtol=1e-11)
    influence = pd.read_csv(REVIEWED / "holdout_influence.csv").set_index(["top_claims_subtracted", "method"])
    ordered = claims.sort_values("ClaimAmount", ascending=False)
    for n in (0, 1, 2):
        retained = ordered.iloc[n:].groupby("IDpol")["ClaimAmount"].sum().reindex(test.index, fill_value=0)
        metrics = metric_table(test, holdout, retained.to_numpy())
        np.testing.assert_allclose(metrics, influence.loc[n].loc[metrics.index, metrics.columns], atol=2e-7, rtol=0)
    print("Reconciled 35 cells, portfolio layers and top-claim diagnostics.")


def main():
    if not __debug__:
        raise RuntimeError("Run the audit without Python optimization to enable all checks")
    config = json.loads((REVIEWED / "validation.json").read_text(encoding="utf-8"))
    features = config["rating_features"]
    keys = [feature["factor"] for feature in features]
    policies, claims = load_inputs(config)
    dev = policies[policies["sample_role"] == "eda"]
    test = policies[policies["sample_role"] == "holdout"]
    assert len(dev) + len(test) == len(policies) and dev.index.intersection(test.index).empty
    dev_pos = dev.index.get_indexer(claims["IDpol"])
    dev_claims = claims[dev_pos >= 0]
    count = config["internal_folds"]
    shuffled_ids = np.random.default_rng(config["fold_seed"]).permutation(len(dev))
    assignments = pd.Series(np.tile(np.arange(1, count + 1), len(dev) // count + 1)[:len(dev)],
                            index=dev.index[shuffled_ids], name="fold").sort_index()
    assert sha256(assignments.to_csv(lineterminator="\n").encode("ascii")).hexdigest() == config["fold_assignment_sha256"]
    claim_folds = assignments.reindex(dev_claims["IDpol"]).to_numpy()
    fit_settings = (features, config["confidence"], config["relative_tolerance"])
    dev_keys = pd.MultiIndex.from_frame(dev[keys])
    test_keys = pd.MultiIndex.from_frame(test[keys])
    rates, cap, details = reconstruct_rates(dev, dev_claims, *fit_settings)
    saved = pd.read_csv(REVIEWED / "rate_table.csv", dtype={"bonus_malus": str}).set_index(keys)
    assert sha256((REVIEWED / "rate_table.csv").read_bytes()).hexdigest() == config["rate_table_sha256"]
    assert saved.index.is_unique and len(saved) == len(rates)
    np.testing.assert_allclose(rates, saved.loc[rates.index, rates.columns], atol=2e-7, rtol=0)
    np.testing.assert_allclose(cap, config["development_diagnostics"]["p999"]["claim_amount_cap"], rtol=0, atol=1e-8)
    counts = dev.groupby(keys)["ClaimNb"].sum().reindex(rates.index)
    small_cells = counts[counts < config["small_claim_count"]].index
    folds = pd.read_csv(REVIEWED / "internal_folds.csv").set_index(["fold", "method"])
    compared = pd.read_csv(REVIEWED / "comparison.csv").set_index(["sample", "method"])
    fold_tables = pd.read_csv(REVIEWED / "fold_rates.csv").set_index(["fold", *keys])
    oof = pd.DataFrame(index=dev.index, columns=VARIANTS, dtype=float)
    sparse = np.zeros(len(dev), dtype=bool)
    for fold in range(1, count + 1):
        fit = assignments.ne(fold).to_numpy()
        fold_rates, fold_cap, _ = reconstruct_rates(dev[fit], dev_claims[claim_folds != fold], *fit_settings)
        fit_counts = dev[fit].groupby(keys)["ClaimNb"].sum()
        sparse[~fit] = dev_keys[~fit].isin(fit_counts[fit_counts < config["small_claim_count"]].index)
        recorded = fold_tables.loc[fold].reindex(fold_rates.index)
        np.testing.assert_array_equal(recorded["claims"], fit_counts.reindex(fold_rates.index))
        np.testing.assert_allclose(recorded[VARIANTS], fold_rates[VARIANTS], atol=2e-7, rtol=0)
        score = fold_rates.reindex(dev_keys[~fit])[VARIANTS]
        oof.loc[~fit] = score.to_numpy()
        fold_comparison = folds.loc[fold].loc[VARIANTS]
        np.testing.assert_allclose(fold_cap, fold_comparison["p999_cap"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.quantile(dev_claims.loc[claim_folds != fold, "ClaimAmount"], 0.99),
                                   fold_comparison["p99_cap"], rtol=0, atol=1e-8)
        fold_metrics = metric_table(dev[~fit], score)
        np.testing.assert_allclose(fold_metrics, fold_comparison[fold_metrics.columns], atol=2e-7, rtol=0)
    oof_metrics = metric_table(dev, oof)
    np.testing.assert_allclose(oof_metrics, compared.loc["internal_oof"].loc[VARIANTS, oof_metrics.columns], atol=2e-7, rtol=0)
    selected = oof_metrics.loc[METHODS, DEVIANCE].idxmin()
    assert selected == config["primary_rate_table"] == config["best_primary_variant_by_internal_deviance"]
    np.testing.assert_array_equal(saved["selected_pure_premium"], saved[selected])
    verify_segments(dev, oof, sparse, "internal_oof")
    stability = pd.read_csv(REVIEWED / "rate_stability.csv").set_index([*keys, "method"])
    by_cell = fold_tables.groupby(level=keys)[VARIANTS]
    cv = by_cell.std() / by_cell.mean()
    np.testing.assert_allclose(cv, stability["fold_cv"].unstack().loc[cv.index, cv.columns], atol=1e-9, rtol=0)
    winners = folds.loc[(slice(None), METHODS), DEVIANCE].unstack().idxmin(axis=1)
    print("Five folds reproduced; primary winner counts:", winners.value_counts().to_dict())
    cell_exposure = dev.groupby(keys)["Exposure"].sum().reindex(rates.index)
    total_exposure = dev["Exposure"].sum()
    print("Development weighted mean:", rates[METHODS].mul(cell_exposure, axis=0).sum() / total_exposure)
    print("p999 Z min/max, sparse max:", rates["p999_z"].min(), rates["p999_z"].max(), rates.loc[small_cells, "p999_z"].max())
    for layer, source in (("full", "full_loss"), ("p999", "p999"), ("p99", "p99")):
        check = details[layer]
        expected = config["development_diagnostics"][source]
        np.testing.assert_allclose(check["full_exposure"], expected["full_exposure"], atol=1e-7, rtol=0)
        np.testing.assert_allclose(check["variance"], expected["process_variance"], atol=1e-7, rtol=0)
    short = dev["QAExposureLt30Days"].to_numpy()
    residual_term = details["p999"]["residual_term"]
    print("Short-exposure policy, exposure, p999 residual term shares:",
          short.mean(), dev.loc[short, "Exposure"].sum() / total_exposure, residual_term[short].sum() / residual_term.sum())
    test_claims = claims.loc[dev_pos < 0]
    holdout = rates.reindex(test_keys)[VARIANTS].set_axis(test.index)
    holdout["constant"] = dev["ClaimAmountTotal"].sum() / total_exposure
    holdout["poisson_gamma_glm"] = baseline_rates(policies, dev_claims, dev, test, test_claims).reindex(test.index)
    recorded = pd.read_parquet(REVIEWED / "holdout_rate_predictions.parquet").set_index("IDpol").sort_index()
    pd.testing.assert_index_equal(recorded.index, test.index)
    np.testing.assert_array_equal(recorded["Exposure"], test["Exposure"])
    np.testing.assert_allclose(holdout[METHODS], recorded[METHODS], rtol=1e-10)
    np.testing.assert_allclose(holdout[selected], recorded["expected_pure_premium"], rtol=1e-10)
    np.testing.assert_allclose(holdout[selected] * test["Exposure"], recorded["expected_loss"], rtol=1e-10)
    verify_segments(test, holdout, test_keys.isin(small_cells), "holdout")
    verify_layers(test, test_claims, holdout, keys, cap, rates)
    holdout_metrics = metric_table(test, holdout)
    np.testing.assert_allclose(holdout_metrics, compared.loc["holdout"].loc[holdout.columns, holdout_metrics.columns], atol=2e-7, rtol=0)
    test_loss = test["ClaimAmountTotal"].to_numpy()
    largest_claim = claims.loc[dev_pos < 0].nlargest(1, "ClaimAmount").iloc[0]
    policy_id = int(largest_claim["IDpol"])
    amount = float(largest_claim["ClaimAmount"])
    selected_gap = test_loss.sum() - np.dot(test["Exposure"], holdout[selected])
    print("Largest holdout claim: amount, cell, share of losses, share of selected gap:",
          amount, test.loc[policy_id, keys].to_list(), amount / test_loss.sum(), amount / selected_gap)
    print("Fixed holdout:\n", holdout_metrics.to_string(float_format=lambda value: f"{value:.6f}"))
    print("Audit passed. Selected rate table:", selected)


if __name__ == "__main__":
    main()
