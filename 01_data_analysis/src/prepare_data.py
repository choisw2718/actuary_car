"""Create validated contract- and claim-level analysis data from the pinned release."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from audit_sample import bracket, read_data
from fetch_data import RAW_DIR


PROCESSED_DIR = RAW_DIR.parent / "processed"
POLICIES_PATH = PROCESSED_DIR / "policies.parquet"
CLAIMS_PATH = PROCESSED_DIR / "claims.parquet"
SHORT_EXPOSURE_YEARS = 30 / 365


def validate_integer_columns(data, columns):
    for column in columns:
        values = pd.to_numeric(data[column]).astype("float64")
        if not np.isfinite(values).all() or (values % 1 != 0).any():
            raise ValueError(f"{column} must contain complete, finite integer values")
        data[column] = values.astype("int64")


def prepare(policies, claims):
    policies = policies.copy()
    claims = claims.copy()
    validate_integer_columns(
        policies, ["IDpol", "ClaimNb", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
    )
    validate_integer_columns(claims, ["IDpol"])
    policies["Exposure"] = pd.to_numeric(policies["Exposure"]).astype("float64")
    claims["ClaimAmount"] = pd.to_numeric(claims["ClaimAmount"]).astype("float64")
    if not policies["IDpol"].is_unique or (policies["ClaimNb"] < 0).any():
        raise ValueError("Policy IDs must be unique and claim counts must be nonnegative")
    for values in (policies["Exposure"], claims["ClaimAmount"]):
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{values.name} must be finite and positive in this release")
    if policies.isna().any().any() or (policies["IDpol"] <= 0).any():
        raise ValueError("Policy characteristics and positive IDs must be present")
    if not claims["IDpol"].isin(policies["IDpol"]).all():
        raise ValueError("At least one claim has no matching contract")

    claim_totals = claims.groupby("IDpol")["ClaimAmount"].agg(
        LinkedClaimRows="size", ClaimAmountTotal="sum"
    )
    policies = policies.join(claim_totals, on="IDpol", validate="one_to_one")
    policies["LinkedClaimRows"] = policies["LinkedClaimRows"].fillna(0).astype("int64")
    if not policies["ClaimNb"].equals(policies["LinkedClaimRows"]):
        raise ValueError("Recorded claim counts disagree with the linked claim rows")
    policies["ClaimAmountTotal"] = policies["ClaimAmountTotal"].fillna(0.0)
    totals_match = np.isclose(
        policies["ClaimAmountTotal"].sum(), claims["ClaimAmount"].sum(), rtol=0, atol=1e-6
    )
    if policies["LinkedClaimRows"].sum() != len(claims) or not totals_match:
        raise ValueError("Claim counts or amounts changed during the contract-level aggregation")

    policies["QAExposureOverYear"] = policies["Exposure"] > 1
    policies["QAExposureLt30Days"] = policies["Exposure"] < SHORT_EXPOSURE_YEARS
    policies["DrivAgeBandBroad"] = bracket(policies["DrivAge"], [18, 35, 65, np.inf], ["18-34", "35-64", "65+"])
    claims.insert(0, "SourceClaimRow", np.arange(1, len(claims) + 1))
    claims["QARepeatedIDAmount"] = claims.duplicated(["IDpol", "ClaimAmount"], keep=False)
    return policies, claims


def write_parquet(data, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as file:
        temporary = Path(file.name)
    try:
        data.to_parquet(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    policies, _ = read_data("freMTPL2freq")
    claims, _ = read_data("freMTPL2sev")
    original_policy_count = len(policies)
    policies, claims = prepare(policies, claims)
    if len(policies) != original_policy_count:
        raise ValueError("Contract count changed during preparation")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_parquet(policies, POLICIES_PATH)
    write_parquet(claims, CLAIMS_PATH)
    print(f"{POLICIES_PATH.name}: {len(policies):,} rows; {CLAIMS_PATH.name}: {len(claims):,} rows")


if __name__ == "__main__":
    main()
