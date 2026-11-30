"""Run checks several times and collect the results."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .checks import MODEL, SERVER, Check, Problem
from .client import Client, HTTPProblem


@dataclass
class CheckResult:
    id: str
    title: str
    runs: int = 0
    passed: int = 0
    seconds: float = 0.0
    problems: Counter = field(default_factory=Counter)
    # Runs of the control request, and how many showed the behavior the check constrains.
    control_runs: int = 0
    control_positive: int = 0

    @property
    def status(self) -> str:
        if self.passed == self.runs:
            return "pass"
        return "fail" if self.passed == 0 else "flaky"

    @property
    def conclusive(self) -> bool | None:
        """Whether a pass shows enforcement: None without a control, else whether any control run discriminated."""
        if not self.control_runs:
            return None
        return self.control_positive > 0

    def kinds(self) -> set[str]:
        return {problem.kind for problem in self.problems}

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "runs": self.runs,
            "passed": self.passed,
            "seconds": round(self.seconds, 2),
            "problems": [
                {"kind": problem.kind, "text": problem.text, "count": count}
                for problem, count in self.problems.most_common()
            ],
        }
        if self.control_runs:
            data["control"] = {"runs": self.control_runs, "positive": self.control_positive}
        return data


def run_check(client: Client, check: Check, runs: int, controls: bool = False) -> CheckResult:
    result = CheckResult(check.id, check.title)
    start = time.monotonic()
    for _ in range(runs):
        client.label = check.id
        try:
            problems = check.run(client)
        except HTTPProblem as error:
            problems = [Problem(SERVER, f"request failed with {error}")]
        result.runs += 1
        if not problems:
            result.passed += 1
        # Count each distinct problem once per run.
        result.problems.update(set(problems))
        if controls and check.control:
            client.label = f"{check.id}.control"
            try:
                positive = check.control(client)
            except HTTPProblem:
                positive = False
            result.control_runs += 1
            result.control_positive += positive
    client.label = check.id
    result.seconds = time.monotonic() - start
    return result


def run_checks(
    client: Client,
    checks: Iterable[Check],
    runs: int,
    on_result: Callable[[CheckResult], None] | None = None,
    controls: bool = False,
) -> list[CheckResult]:
    results = []
    for check in checks:
        result = run_check(client, check, runs, controls)
        results.append(result)
        if on_result:
            on_result(result)
    return results


def summary(results: list[CheckResult]) -> dict:
    return {
        "checks": len(results),
        "passed": sum(r.status == "pass" for r in results),
        "server_problems": [r.id for r in results if SERVER in r.kinds()],
        "model_problems": [r.id for r in results if MODEL in r.kinds()],
        "inconclusive_passes": [r.id for r in results if r.status == "pass" and r.conclusive is False],
    }
