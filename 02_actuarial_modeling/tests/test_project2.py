"""Regression tests for rate construction and the two saved-model scoring commands."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

from baseline_evaluation import pure_premium_errors
from baseline_model import MODEL_PATH, predict, risk_bands
from credibility_rates import GROUPS, OUTPUT_DIR, RATE_METHODS, fit_rate_table, score_rate_table
from run_credibility import create_folds, training_counts


class PricingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((OUTPUT_DIR / "validation.json").read_text(encoding="utf-8"))
        cls.bands = cls.config["rating_features"]
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))

    def setUp(self):
        self.policies = pd.DataFrame({
            "IDpol": [21, 22, 23, 24, 25], "DrivAge": [18, 24, 25, 25, 75],
            "BonusMalus": [50, 50, 50, 50, 100], "Exposure": [0.5, 1, 1, 0.5, 1],
            "ClaimNb": [2, 0, 1, 0, 0], "ClaimAmountTotal": [1100, 0, 500, 0, 0],
        }, index=[9, 3, 42, 23, 6])
        self.claims = pd.DataFrame({"IDpol": [21, 21, 23], "ClaimAmount": [100, 1000, 500]})

    def test_cap_applies_to_each_claim_and_excludes_self_from_peers(self):
        table, details = fit_rate_table(self.policies, self.claims, self.bands)
        first = table.loc["18-24", "<=50"]
        cap = details["p999"]["claim_amount_cap"]
        self.assertAlmostEqual(first.p999_limited_loss, 100 + cap)
        self.assertAlmostEqual(first.p999_complement_rate, 500 / 1.5)
        self.assertAlmostEqual(first.p999_excess_rate, (1000 - cap) / 4)
        self.assertAlmostEqual(table.exposure_years.dot(table.limited_plus_excess_p999), 1600)
        self.assertEqual(table.loc[("75+", "100"), "full_loss_complement_source"], "portfolio")
        self.assertEqual(table.loc[("75+", "100"), "raw_experience"], 400)
        self.assertEqual(table.loc[("35-44", "<=50"), "p999_z"], 0)
        self.assertTrue((table[list(RATE_METHODS)] > 0).all().all())

    def test_incorrect_claim_linkage_fails_even_if_totals_match(self):
        swapped = self.claims.assign(IDpol=[21, 23, 21])
        with self.assertRaises(ValueError):
            fit_rate_table(self.policies, swapped, self.bands)

    def test_scoring_and_sparse_status_ignore_validation_outcomes(self):
        table, _ = fit_rate_table(self.policies, self.claims, self.bands)
        changed = self.policies.assign(ClaimNb=999, ClaimAmountTotal=10**9)
        np.testing.assert_array_equal(training_counts(changed, table, self.bands), [2, 2, 1, 1, 0])
        for frame in (self.policies, changed):
            result = score_rate_table(frame, table, self.bands, ["raw_experience"])
            np.testing.assert_allclose(result.iloc[:, 0], [1100/1.5, 1100/1.5, 500/1.5, 500/1.5, 400])
        pd.testing.assert_series_equal(create_folds(changed.iloc[::-1]), create_folds(self.policies))

    def test_boundaries_and_invalid_inputs(self):
        frame = self.policies.assign(BonusMalus=[50, 51, 75, 100, 101], VehAge=2, Density=100)
        bands = risk_bands(frame, self.bands)
        self.assertEqual(bands.bonus_malus.tolist(), ["<=50", "51-74", "75-99", "100", "101+"])
        self.assertEqual(bands.driver_age.tolist(), ["18-24", "18-24", "25-34", "25-34", "75+"])
        for invalid in ({"Exposure": 0}, {"Exposure": np.inf}, {"DrivAge": 17}, {"BonusMalus": np.nan}):
            with self.assertRaises(ValueError):
                predict(frame.assign(**invalid), self.model)

    def test_zero_loss_and_exact_rate(self):
        deviance, absolute = pure_premium_errors(np.array([0.5, 2]), np.array([0, 8]), np.array([4, 4]))
        np.testing.assert_allclose(deviance, [8, 0])
        np.testing.assert_allclose(absolute, [2, 0])

    def test_scoring_commands_match_saved_holdout_for_every_cell(self):
        data = PROJECT.parent / "01_data_analysis/data/processed"
        inputs = pd.read_parquet(data / "policies.parquet",
                                 columns=["IDpol", "Exposure", "DrivAge", "VehAge", "BonusMalus", "Density"])
        holdout = pd.read_parquet(OUTPUT_DIR / "holdout_rate_predictions.parquet").set_index("IDpol")
        contracts = inputs.set_index("IDpol").loc[holdout.index].reset_index()
        self.assertEqual(len(risk_bands(contracts, self.bands)[GROUPS].drop_duplicates()), 35)
        baseline = pd.read_parquet(PROJECT / "outputs/holdout_predictions.parquet").set_index("IDpol")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "contracts.parquet"
            contracts.to_parquet(source, index=False)
            for script, option, expected in (
                ("score_credibility.py", [], holdout["expected_pure_premium"]),
                ("score_credibility.py", ["--method", "credibility_plus_excess_p999"], holdout["credibility_plus_excess_p999"]),
                ("baseline_model.py", [], baseline["expected_pure_premium"]),
            ):
                target = Path(directory) / "result.csv"
                subprocess.run([sys.executable, SRC / script, "--input", source, "--output", target, *option],
                               check=True, capture_output=True)
                result = pd.read_csv(target).set_index("IDpol")
                pd.testing.assert_index_equal(result.index, expected.index)
                np.testing.assert_allclose(result.expected_pure_premium, expected, rtol=1e-11)
                np.testing.assert_allclose(result.expected_loss, expected * holdout.Exposure, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
