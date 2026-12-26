"""Score a local CSV or Parquet of contracts with the saved actuarial rate table."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from credibility_rates import GROUPS, OUTPUT_DIR, RATE_METHODS, score_rate_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=["selected", *RATE_METHODS], default="selected")
    args = parser.parse_args()
    rate_path = OUTPUT_DIR / "rate_table.csv"
    metadata_path = OUTPUT_DIR / "validation.json"
    protected = {args.input.resolve(), rate_path.resolve(), metadata_path.resolve()}
    if args.output.resolve() in protected:
        parser.error("Use a separate output file for predictions")
    if {args.input.suffix.lower(), args.output.suffix.lower()} - {".csv", ".parquet"}:
        parser.error("Use CSV or Parquet for inputs and outputs")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata["primary_rate_table"] != metadata["best_primary_variant_by_internal_deviance"]
            or metadata.get("rate_table_sha256") != sha256(rate_path.read_bytes()).hexdigest()):
        raise ValueError("Inconsistent saved rate table or selection. Run run_credibility.py again.")
    table = pd.read_csv(rate_path, dtype={factor: "string" for factor in GROUPS}).set_index(GROUPS)
    method = metadata["primary_rate_table"] if args.method == "selected" else args.method
    read_input = pd.read_parquet if args.input.suffix.lower() == ".parquet" else pd.read_csv
    policies = read_input(args.input)
    exposure = pd.to_numeric(policies["Exposure"]).to_numpy(dtype="float64")
    if not (np.isfinite(exposure) & (exposure > 0)).all():
        raise ValueError("Exposure must be positive and finite")
    premium = score_rate_table(policies, table, metadata["rating_features"], [method])[method]
    scores = pd.DataFrame({
        "Exposure": exposure, "expected_pure_premium": premium, "expected_loss": exposure * premium,
    }, index=policies.index)
    if not (np.isfinite(scores["expected_loss"]) & (scores["expected_loss"] > 0)).all():
        raise ValueError("Expected loss must be positive and finite")
    if "IDpol" in policies:
        scores.insert(0, "IDpol", policies["IDpol"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".parquet":
        scores.to_parquet(args.output, index=False)
    else:
        scores.to_csv(args.output, index=False)
    print(f"Scored {len(scores):,} contracts with {method}")


if __name__ == "__main__":
    main()
