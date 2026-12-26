"""Apply the saved frequency–severity baseline to contract-level inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "outputs" / "baseline_model.json"
MODEL_VERSION = 1


def risk_bands(policies, features):
    bands = {}
    for feature in features:
        column = feature["column"]
        values = pd.to_numeric(policies[column]).to_numpy(dtype="float64")
        edges = [np.inf if edge is None else edge for edge in feature["edges"]]
        categories = pd.cut(values, edges, labels=feature["levels"], right=False)
        if categories.isna().any():
            raise ValueError(f"{column} contains missing or out-of-range values")
        bands[feature["factor"]] = categories
    return pd.DataFrame(bands, index=policies.index)


def design_matrix(bands, features):
    columns = {"Intercept": np.ones(len(bands), dtype="float64")}
    for feature in features:
        factor = feature["factor"]
        for level in feature["levels"]:
            if level != feature["reference"]:
                columns[f"{factor}={level}"] = (bands[factor] == level).to_numpy(dtype="float64")
    return pd.DataFrame(columns, index=bands.index)


def expected_outcomes(exposure, annual_frequency, claim_severity, index):
    premium = annual_frequency * claim_severity
    return pd.DataFrame({
        "annual_claim_frequency": annual_frequency,
        "expected_claim_count": annual_frequency * exposure,
        "expected_claim_severity": claim_severity,
        "expected_pure_premium": premium,
        "expected_loss": premium * exposure,
    }, index=index)


def predict(policies, model):
    if model["schema_version"] != MODEL_VERSION:
        raise ValueError("Unsupported baseline model format")
    exposure = pd.to_numeric(policies["Exposure"]).to_numpy(dtype="float64")
    if not (np.isfinite(exposure) & (exposure > 0)).all():
        raise ValueError("Exposure must be positive and finite")
    bands = risk_bands(policies, model["features"])
    matrix = design_matrix(bands, model["features"])
    if list(matrix.columns) != model["design_columns"]:
        raise ValueError("The scoring design does not match the fitted model")

    annual_frequency = np.exp(matrix.to_numpy() @ np.asarray(model["coefficients"]["frequency"]))
    claim_severity = np.exp(matrix.to_numpy() @ np.asarray(model["coefficients"]["severity"]))
    predictions = expected_outcomes(exposure, annual_frequency, claim_severity, policies.index)
    values = predictions.to_numpy()
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("The saved model produced a nonpositive or nonfinite prediction")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Contract inputs in Parquet or CSV format")
    parser.add_argument("--output", type=Path, required=True, help="Contract predictions in Parquet or CSV format")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    if args.input.resolve() in (args.output.resolve(), args.model.resolve()):
        parser.error("Use distinct input, model and output files")
    if args.output.resolve() == args.model.resolve():
        parser.error("The prediction output must differ from the model file")
    if {args.input.suffix.lower(), args.output.suffix.lower()} - {".parquet", ".csv"}:
        parser.error("Use .parquet or .csv files for inputs and outputs")

    read_input = pd.read_parquet if args.input.suffix.lower() == ".parquet" else pd.read_csv
    policies = read_input(args.input)
    model = json.loads(args.model.read_text(encoding="utf-8"))
    predictions = predict(policies, model)
    if "IDpol" in policies:
        predictions.insert(0, "IDpol", policies["IDpol"])
    predictions.insert(int("IDpol" in policies), "Exposure", policies["Exposure"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".parquet":
        predictions.to_parquet(args.output, index=False)
    else:
        predictions.to_csv(args.output, index=False)
    print(f"Scored {len(predictions):,} contracts into {args.output}")


if __name__ == "__main__":
    main()
