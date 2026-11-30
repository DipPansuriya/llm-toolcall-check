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

    @property
    def status(self) -> str:
        if self.passed == self.runs:
            return "pass"
        return "fail" if self.passed == 0 else "flaky"

    def kinds(self) -> set[str]:
        return {problem.kind for problem in self.problems}

    def to_dict(self) -> dict:
        return {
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


def run_check(client: Client, check: Check, runs: int) -> CheckResult:
    result = CheckResult(check.id, check.title)
    start = time.monotonic()
    for _ in range(runs):
        try:
            problems = check.run(client)
        except HTTPProblem as error:
            problems = [Problem(SERVER, f"request failed with {error}")]
        result.runs += 1
        if not problems:
            result.passed += 1
        # Count each distinct problem once per run.
        result.problems.update(set(problems))
    result.seconds = time.monotonic() - start
    return result


def run_checks(
    client: Client,
    checks: Iterable[Check],
    runs: int,
    on_result: Callable[[CheckResult], None] | None = None,
) -> list[CheckResult]:
    results = []
    for check in checks:
        client.label = check.id
        result = run_check(client, check, runs)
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
    }
