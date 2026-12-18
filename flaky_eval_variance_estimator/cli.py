"""CLI entrypoint for flaky-eval-variance-estimator."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import EvalVarianceError, estimate_suite_variance, summaries_from_dicts


def _demo_tasks() -> List[Dict[str, Any]]:
    return [
        {"task_id": "bugfix_auth", "passes": 5, "trials": 5},
        {"task_id": "sql_migration", "passes": 3, "trials": 5},
        {"task_id": "async_race", "passes": 2, "trials": 5},
        {"task_id": "legacy_parser", "passes": 0, "trials": 5},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="flaky-eval-variance-estimator", description="Compute unbiased pass@k, pass^k, and Wilson CIs.")
    parser.add_argument("--demo", action="store_true", help="Run built-in multi-trial stochastic eval demo")
    parser.add_argument("--input", type=str, help="Path to JSON {tasks: [...], k_values?: [...], confidence?: 0.95}")
    parser.add_argument("--confidence", type=float, default=0.95, help="Confidence level for Wilson score CI")
    args = parser.parse_args(argv)

    if args.demo:
        rep = estimate_suite_variance(summaries_from_dicts(_demo_tasks()), k_values=(1, 3, 5), confidence=args.confidence)
        print(json.dumps({"demo": True, "report": rep.to_dict()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        tasks = summaries_from_dicts(data["tasks"])
        ks = data.get("k_values", [1, 3, 5])
        conf = float(data.get("confidence", args.confidence))
        rep = estimate_suite_variance(tasks, k_values=ks, confidence=conf)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, EvalVarianceError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
