"""Statistical estimators for stochastic multi-trial agent evaluations."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


class EvalVarianceError(ValueError):
    """Raised when trial counts, k values, or confidence levels are invalid."""


Z_SCORES = {
    0.80: 1.281551565545,
    0.90: 1.644853626951,
    0.95: 1.959963984540,
    0.99: 2.575829303549,
}


@dataclass(frozen=True)
class TaskTrialSummary:
    """Pass and trial counts for a single evaluated task."""

    task_id: str
    passes: int
    trials: int

    def __post_init__(self) -> None:
        if self.trials < 1:
            raise EvalVarianceError(f"task '{self.task_id}' trials must be >= 1")
        if self.passes < 0 or self.passes > self.trials:
            raise EvalVarianceError(f"task '{self.task_id}' passes must satisfy 0 <= passes <= trials")


@dataclass(frozen=True)
class TaskVarianceReport:
    """Unbiased pass@k, pass^k, Wilson CI, and flakiness classification for one task."""

    task_id: str
    passes: int
    trials: int
    empirical_rate: float
    bernoulli_variance: float
    entropy_bits: float
    wilson_low: float
    wilson_high: float
    pass_at_k: Dict[int, float]
    pass_pow_k: Dict[int, float]
    pass_all_k_unbiased: Dict[int, float]
    flakiness_label: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passes": self.passes,
            "trials": self.trials,
            "empirical_rate": self.empirical_rate,
            "bernoulli_variance": self.bernoulli_variance,
            "entropy_bits": self.entropy_bits,
            "wilson_low": self.wilson_low,
            "wilson_high": self.wilson_high,
            "pass_at_k": {str(k): v for k, v in self.pass_at_k.items()},
            "pass_pow_k": {str(k): v for k, v in self.pass_pow_k.items()},
            "pass_all_k_unbiased": {str(k): v for k, v in self.pass_all_k_unbiased.items()},
            "flakiness_label": self.flakiness_label,
        }


@dataclass(frozen=True)
class SuiteVarianceReport:
    """Aggregate suite variance metrics across all evaluated tasks."""

    task_count: int
    total_trials: int
    total_passes: int
    confidence: float
    suite_pass_rate: float
    suite_wilson_low: float
    suite_wilson_high: float
    mean_pass_at_k: Dict[int, float]
    mean_pass_pow_k: Dict[int, float]
    flaky_task_count: int
    flaky_task_rate: float
    recommended_trials_for_5pct_margin: int
    tasks: Tuple[TaskVarianceReport, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_count": self.task_count,
            "total_trials": self.total_trials,
            "total_passes": self.total_passes,
            "confidence": self.confidence,
            "suite_pass_rate": self.suite_pass_rate,
            "suite_wilson_low": self.suite_wilson_low,
            "suite_wilson_high": self.suite_wilson_high,
            "mean_pass_at_k": {str(k): v for k, v in self.mean_pass_at_k.items()},
            "mean_pass_pow_k": {str(k): v for k, v in self.mean_pass_pow_k.items()},
            "flaky_task_count": self.flaky_task_count,
            "flaky_task_rate": self.flaky_task_rate,
            "recommended_trials_for_5pct_margin": self.recommended_trials_for_5pct_margin,
            "tasks": [t.to_dict() for t in self.tasks],
        }


def _z_for_confidence(confidence: float) -> float:
    if confidence in Z_SCORES:
        return Z_SCORES[confidence]
    if not (0.5 < confidence < 1.0):
        raise EvalVarianceError("confidence must be in (0.5, 1.0)")
    # Acklam-style rational approximation for inverse normal CDF at (1 + confidence)/2
    p = 0.5 + confidence / 2.0
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute unbiased Chen et al. pass@k = 1 - C(n - c, k) / C(n, k)."""
    if n < 1 or c < 0 or c > n or k < 1 or k > n:
        raise EvalVarianceError(f"invalid parameters n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / float(math.comb(n, k))), 8)


def estimate_pass_pow_k(n: int, c: int, k: int) -> Tuple[float, float]:
    """Return (iid_pass_pow_k, finite_sample_all_k_unbiased)."""
    if n < 1 or c < 0 or c > n or k < 1 or k > n:
        raise EvalVarianceError(f"invalid parameters n={n}, c={c}, k={k}")
    iid = round((c / float(n)) ** k, 8)
    unbiased = 0.0 if c < k else round(math.comb(c, k) / float(math.comb(n, k)), 8)
    return iid, unbiased


def wilson_confidence_interval(passes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Compute Wilson score confidence interval (low, high) clamped to [0.0, 1.0]."""
    if trials < 1 or passes < 0 or passes > trials:
        raise EvalVarianceError("invalid passes/trials for Wilson CI")
    z = _z_for_confidence(confidence)
    n = float(trials)
    p = passes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    return round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)


def _classify_flakiness(passes: int, trials: int) -> str:
    if passes == trials:
        return "deterministic_pass"
    if passes == 0:
        return "deterministic_fail"
    p = passes / float(trials)
    if 0.2 <= p <= 0.8:
        return "flaky_high_variance"
    return "mostly_passing" if p > 0.8 else "mostly_failing"


def summaries_from_dicts(raw_tasks: Sequence[Dict[str, Any]]) -> List[TaskTrialSummary]:
    """Convert raw JSON dicts ({task_id, passes, trials} or {task_id, outcomes}) to summaries."""
    if not isinstance(raw_tasks, Sequence) or isinstance(raw_tasks, (str, bytes)):
        raise EvalVarianceError("tasks must be a sequence")
    out: List[TaskTrialSummary] = []
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, dict) or "task_id" not in item:
            raise EvalVarianceError(f"task at index {idx} must be a dict with task_id")
        if "outcomes" in item:
            outcomes = [bool(x) for x in item["outcomes"]]
            passes = sum(1 for x in outcomes if x)
            trials = len(outcomes)
        else:
            passes = int(item["passes"])
            trials = int(item["trials"])
        out.append(TaskTrialSummary(task_id=str(item["task_id"]), passes=passes, trials=trials))
    return out


def estimate_suite_variance(
    tasks: Sequence[TaskTrialSummary],
    k_values: Sequence[int] = (1, 3, 5),
    confidence: float = 0.95,
) -> SuiteVarianceReport:
    """Compute per-task and suite-level pass@k, pass^k, Wilson CIs, and flakiness stats."""
    task_list = list(tasks)
    if not task_list:
        raise EvalVarianceError("tasks cannot be empty")
    ks = sorted({int(k) for k in k_values})
    if not ks or any(k < 1 for k in ks):
        raise EvalVarianceError("k_values must contain positive integers")

    task_reports: List[TaskVarianceReport] = []
    for t in task_list:
        p = t.passes / float(t.trials)
        var = round(p * (1.0 - p), 6)
        ent = 0.0 if p in (0.0, 1.0) else round(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)), 6)
        w_lo, w_hi = wilson_confidence_interval(t.passes, t.trials, confidence=confidence)
        pak: Dict[int, float] = {}
        ppk: Dict[int, float] = {}
        palk: Dict[int, float] = {}
        for k in ks:
            if k <= t.trials:
                pak[k] = estimate_pass_at_k(t.trials, t.passes, k)
                iid_k, unb_k = estimate_pass_pow_k(t.trials, t.passes, k)
                ppk[k] = iid_k
                palk[k] = unb_k
        task_reports.append(
            TaskVarianceReport(
                task_id=t.task_id,
                passes=t.passes,
                trials=t.trials,
                empirical_rate=round(p, 6),
                bernoulli_variance=var,
                entropy_bits=ent,
                wilson_low=w_lo,
                wilson_high=w_hi,
                pass_at_k=pak,
                pass_pow_k=ppk,
                pass_all_k_unbiased=palk,
                flakiness_label=_classify_flakiness(t.passes, t.trials),
            )
        )

    total_trials = sum(t.trials for t in task_list)
    total_passes = sum(t.passes for t in task_list)
    suite_rate = round(total_passes / float(total_trials), 6)
    s_lo, s_hi = wilson_confidence_interval(total_passes, total_trials, confidence=confidence)

    mean_pak: Dict[int, float] = {}
    mean_ppk: Dict[int, float] = {}
    for k in ks:
        eligible = [tr for tr in task_reports if k in tr.pass_at_k]
        if eligible:
            mean_pak[k] = round(sum(tr.pass_at_k[k] for tr in eligible) / float(len(eligible)), 6)
            mean_ppk[k] = round(sum(tr.pass_pow_k[k] for tr in eligible) / float(len(eligible)), 6)

    flaky_count = sum(1 for tr in task_reports if tr.flakiness_label not in ("deterministic_pass", "deterministic_fail"))
    max_var = max((tr.bernoulli_variance for tr in task_reports), default=0.25)
    z = _z_for_confidence(confidence)
    rec_n = max(1, int(math.ceil((z * z * max(max_var, 0.05)) / (0.05 * 0.05))))

    return SuiteVarianceReport(
        task_count=len(task_reports),
        total_trials=total_trials,
        total_passes=total_passes,
        confidence=confidence,
        suite_pass_rate=suite_rate,
        suite_wilson_low=s_lo,
        suite_wilson_high=s_hi,
        mean_pass_at_k=mean_pak,
        mean_pass_pow_k=mean_ppk,
        flaky_task_count=flaky_count,
        flaky_task_rate=round(flaky_count / float(len(task_reports)), 6),
        recommended_trials_for_5pct_margin=rec_n,
        tasks=tuple(task_reports),
    )
