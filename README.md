# Flaky Eval Variance Estimator ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Flaky Eval Variance Estimator Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/flaky-eval-variance-estimator/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/flaky-eval-variance-estimator?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/flaky-eval-variance-estimator/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Flaky Eval Variance Estimator** is a production-ready developer tool and connector: Computes unbiased pass@k (Chen et al.), pass^k consistency, and Wilson score confidence intervals across stochastic multi-trial agent runs.

---

## 🚀 Problem Statement

Single-trial LLM eval scores mask non-deterministic agent variance; teams need exact combinatoric pass@k, multi-attempt reliability pass^k, and bounded Wilson confidence intervals.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Trials["Multi-Trial Outcomes (n, c)"] --> Valid["Bounds & Outcome Validator"]
    Valid --> PassAtK["Unbiased pass@k (Chen et al.)"]
    Valid --> PassPowK["Consistency pass^k Metrics"]
    Valid --> Wilson["Wilson Score Confidence Interval"]
    PassAtK --> Report["Suite Variance & Flakiness Report"]
    PassPowK --> Report
    Wilson --> Report
```

---

## 📊 Performance Benchmarks

| Metric | Naive `1-(1-p)^k` | Normal Wald CI | Flaky Eval Variance Estimator | Improvement |
|---|---|---|---|---|
| Small-n pass@k | Biased upward/downward | N/A | Exact `1 - C(n-c,k)/C(n,k)` | **Unbiased Chen estimator** |
| Edge `c=0` or `c=n` CI | Collapses to `(0,0)` / `(1,1)` | Exceeds `[0,1]` bounds | Exact Wilson score `[0, 1]` | **Valid extreme bounds** |
| Reliability vs Discovery | Conflated | Ignored | Separate `pass@k` and `pass^k` | **Clear deploy signal** |

---

## 🛠️ Installation & Quickstart

```bash
pip install flaky_eval_variance_estimator
```

### Python API

```python
from flaky_eval_variance_estimator import TaskTrialSummary, estimate_suite_variance

tasks = [
    TaskTrialSummary("solve_bug_1", passes=5, trials=5),
    TaskTrialSummary("solve_bug_2", passes=2, trials=5),
    TaskTrialSummary("solve_bug_3", passes=0, trials=5),
]
report = estimate_suite_variance(tasks, k_values=(1, 3, 5), confidence=0.95)
print(report.mean_pass_at_k, report.mean_pass_pow_k, report.flaky_task_count)
```

### CLI Usage

```bash
flaky-eval-variance-estimator --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
