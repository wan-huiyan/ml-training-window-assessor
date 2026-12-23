"""Tests for the training-window scripts. Standard library only."""
import random
import subprocess
import sys
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "plugins/ml-training-window-assessor"
sys.path.insert(0, str(PLUGIN / "scripts"))
from psi import psi  # noqa: E402

VALID_MONTHS = PLUGIN / "scripts/valid_months.py"
EXAMPLE = ["--start", "2025-01-01", "--extended-start", "2023-01-01", "--labels-from", "2023-01-01",
           "--data-through", "2025-12-31", "--output", "upgrade=90", "--output", "renew=180",
           "--output", "cancel=270"]


def run(args):
    return subprocess.run([sys.executable, str(VALID_MONTHS), *args], capture_output=True, text=True)


class ValidMonthsTest(unittest.TestCase):
    def test_skill_table_is_the_script_output(self):
        done = run(EXAMPLE)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(done.stdout, (PLUGIN / "SKILL.md").read_text())

    def test_longest_lookforward_ends_earliest(self):
        out = run(EXAMPLE).stdout
        self.assertIn("| cancel | 270 | 2025-04-01 | 4 | 28 | +24 |", out)
        self.assertIn("| upgrade | 90 | 2025-10-01 | 10 | 34 | +24 |", out)

    def test_no_target_date_before_outcomes_were_recorded(self):
        out = run(["--start", "2024-01-01", "--labels-from", "2024-03-01",
                   "--data-through", "2024-12-31", "--output", "x=270"]).stdout
        # January and February are excluded; March and April have a whole recorded window
        self.assertIn("| x | 270 | 2024-04-01 | 2 |", out)

    def test_boundary_day_counts(self):
        out = run(["--start", "2025-01-01", "--labels-from", "2025-01-01",
                   "--data-through", "2025-01-31", "--output", "x=30"]).stdout
        self.assertIn("| x | 30 | 2025-01-01 | 1 |", out)

    def test_bad_input_cannot_be_checked(self):
        base = ["--start", "2025-01-01", "--labels-from", "2025-01-01", "--data-through", "2025-12-31"]
        for name, args in {
            "no outputs": base,
            "zero days": [*base, "--output", "x=0"],
            "no days": [*base, "--output", "x"],
            "days out of range": [*base, "--output", "x=99999999999"],
            "name that breaks the table": [*base, "--output", "a|b=30"],
            "same name twice": [*base, "--output", "x=1", "--output", "x=2"],
            "labels after cut-off": ["--start", "2025-01-01", "--labels-from", "2026-01-01",
                                     "--data-through", "2025-12-31", "--output", "x=1"],
        }.items():
            with self.subTest(name):
                self.assertEqual(run(args).returncode, 2)


class PsiTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.sample = [rng.gauss(0, 1) for _ in range(2000)]

    def test_same_data_scores_zero(self):
        self.assertAlmostEqual(psi(self.sample, self.sample), 0.0)

    def test_pure_shift_is_seen(self):
        self.assertGreater(psi(self.sample, [v + 100 for v in self.sample]), 0.25)

    def test_constant_column_that_changes_is_seen(self):
        self.assertGreater(psi([5] * 100, [9] * 100), 0.25)

    def test_mostly_zero_column_that_changes_is_seen(self):
        before = [0] * 950 + list(range(1, 51))
        after = [0] * 500 + list(range(1, 501))
        self.assertGreater(psi(before, after), 0.25)

    def test_missing_values_are_ignored_and_empty_input_raises(self):
        self.assertAlmostEqual(psi([1, 2, None], [1, 2, float("nan")]), 0.0)
        with self.assertRaises(ValueError):
            psi([None], [1])

    def test_nan_from_a_32_bit_column_is_ignored(self):
        class Float32NaN:  # like numpy.float32("nan"): not a Python float, not equal to itself
            __hash__ = object.__hash__

            def __eq__(self, other):
                return False

        self.assertAlmostEqual(psi([1, 2], [1, 2, Float32NaN()]), 0.0)


if __name__ == "__main__":
    unittest.main()
