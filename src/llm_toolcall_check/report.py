"""Text and Markdown output."""

from __future__ import annotations

import os
import sys

from .runner import CheckResult, summary

ICONS = {"pass": "✔", "flaky": "~", "fail": "✖"}
COLORS = {"pass": "32", "flaky": "33", "fail": "31"}


def _color(stream) -> bool:
    return hasattr(stream, "isatty") and stream.isatty() and "NO_COLOR" not in os.environ


def header(model: str, base_url: str, runs: int) -> str:
    return f"Checking {model} at {base_url} ({runs} run{'s' if runs != 1 else ''} per check)\n\n"


def line(result: CheckResult, stream=sys.stdout) -> str:
    icon = ICONS[result.status]
    if _color(stream):
        icon = f"\033[{COLORS[result.status]}m{icon}\033[0m"
    text = f"  {icon} {result.id:<19} {result.passed}/{result.runs}  {result.title}\n"
    for problem, count in result.problems.most_common():
        times = f" ({count}x)" if result.runs > 1 else ""
        text += f"      {problem.kind}: {problem.text}{times}\n"
    if result.status == "pass" and result.conclusive is False:
        text += (
            f"      note: not conclusive; without the constraint the model behaved the same "
            f"(control 0/{result.control_runs})\n"
        )
    return text


def footer(results: list[CheckResult]) -> str:
    s = summary(results)
    text = f"\nPassed {s['passed']} of {s['checks']} checks.\n"
    if s["server_problems"]:
        text += f"Server problems in: {', '.join(s['server_problems'])}. These are bugs to report to the server.\n"
    if s["model_problems"]:
        text += f"Model problems in: {', '.join(s['model_problems'])}. The server worked; the model chose badly.\n"
    if s["inconclusive_passes"]:
        text += f"Passes not conclusive (the model complied even without the constraint): {', '.join(s['inconclusive_passes'])}.\n"
    if not s["server_problems"] and not s["model_problems"]:
        text += "No problems found.\n"
    return text


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def markdown(results: list[CheckResult], model: str, base_url: str, runs: int, version: str) -> str:
    rows = [
        f"**Model:** `{model}`  ",
        f"**Endpoint:** `{base_url}`  ",
        f"**Runs per check:** {runs}  ",
        f"**Tool:** [llm-toolcall-check](https://github.com/DipPansuriya/llm-toolcall-check) {version}",
        "",
        "| Check | Passed | Problems |",
        "| --- | --- | --- |",
    ]
    for result in results:
        problems = "<br>".join(
            f"{problem.kind}: {_cell(problem.text)} ({count}x)" for problem, count in result.problems.most_common()
        )
        rows.append(f"| {ICONS[result.status]} {result.title} | {result.passed}/{result.runs} | {problems} |")
    return "\n".join(rows) + "\n"
