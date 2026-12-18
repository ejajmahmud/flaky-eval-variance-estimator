"""Flaky Eval Variance Estimator: unbiased pass@k, pass^k consistency, and Wilson confidence intervals."""
from .core import (
    EvalVarianceError,
    SuiteVarianceReport,
    TaskVarianceReport,
    TaskTrialSummary,
    estimate_pass_at_k,
    estimate_pass_pow_k,
    estimate_suite_variance,
    summaries_from_dicts,
    wilson_confidence_interval,
)

__version__ = "0.1.0"
__all__ = [
    "EvalVarianceError",
    "SuiteVarianceReport",
    "TaskVarianceReport",
    "TaskTrialSummary",
    "estimate_pass_at_k",
    "estimate_pass_pow_k",
    "estimate_suite_variance",
    "summaries_from_dicts",
    "wilson_confidence_interval",
]
