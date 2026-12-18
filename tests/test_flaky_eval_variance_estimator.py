"""Unit tests for flaky-eval-variance-estimator."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from flaky_eval_variance_estimator import (
    EvalVarianceError,
    TaskTrialSummary,
    estimate_pass_at_k,
    estimate_pass_pow_k,
    estimate_suite_variance,
    summaries_from_dicts,
    wilson_confidence_interval,
)
from flaky_eval_variance_estimator.cli import main as cli_main


class TestFlakyEvalVarianceEstimator(unittest.TestCase):
    def test_unbiased_pass_at_k_chen_formula(self) -> None:
        # 1 - C(5-2, 2) / C(5, 2) = 1 - 3/10 = 0.7
        self.assertAlmostEqual(estimate_pass_at_k(5, 2, 2), 0.7, places=6)
        self.assertEqual(estimate_pass_at_k(5, 0, 3), 0.0)
        self.assertEqual(estimate_pass_at_k(5, 4, 2), 1.0)  # n - c < k => guaranteed pass

    def test_pass_pow_k_consistency_vs_unbiased(self) -> None:
        iid, unb = estimate_pass_pow_k(5, 3, 2)
        self.assertAlmostEqual(iid, 0.36, places=6)
        # C(3, 2) / C(5, 2) = 3 / 10 = 0.3
        self.assertAlmostEqual(unb, 0.3, places=6)
        iid0, unb0 = estimate_pass_pow_k(5, 1, 2)
        self.assertAlmostEqual(iid0, 0.04, places=6)
        self.assertEqual(unb0, 0.0)

    def test_wilson_confidence_interval_bounds(self) -> None:
        lo0, hi0 = wilson_confidence_interval(0, 10, 0.95)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        self.assertLess(hi0, 0.4)
        lo1, hi1 = wilson_confidence_interval(10, 10, 0.95)
        self.assertGreater(lo1, 0.6)
        self.assertEqual(hi1, 1.0)

    def test_suite_variance_and_flakiness_classification(self) -> None:
        raw = [
            {"task_id": "solid", "outcomes": [True, True, True, True, True]},
            {"task_id": "flaky", "outcomes": [True, False, True, False, True]},
            {"task_id": "broken", "outcomes": [False, False, False, False, False]},
        ]
        rep = estimate_suite_variance(summaries_from_dicts(raw), k_values=(1, 3))
        self.assertEqual(rep.flaky_task_count, 1)
        labels = {t.task_id: t.flakiness_label for t in rep.tasks}
        self.assertEqual(labels["solid"], "deterministic_pass")
        self.assertEqual(labels["flaky"], "flaky_high_variance")
        self.assertEqual(labels["broken"], "deterministic_fail")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(EvalVarianceError):
            TaskTrialSummary("bad", passes=6, trials=5)
        with self.assertRaises(EvalVarianceError):
            estimate_pass_at_k(4, 2, 5)
        with self.assertRaises(EvalVarianceError):
            estimate_suite_variance([])

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertEqual(parsed["report"]["task_count"], 4)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trials.json"
            p.write_text(
                json.dumps({"tasks": [{"task_id": "t1", "passes": 4, "trials": 5}], "k_values": [1, 2]}),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertAlmostEqual(json.loads(out.getvalue())["mean_pass_at_k"]["1"], 0.8)
