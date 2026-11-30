"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .checks import CHECKS, MODEL, SERVER
from .client import Client, HTTPProblem, Unreachable
from .report import footer, header, line, markdown
from .runner import run_checks, summary

SERVERS = {
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
    "sglang": "http://localhost:30000/v1",
    "llama.cpp": "http://localhost:8080/v1",
    "lmstudio": "http://localhost:1234/v1",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-toolcall-check",
        description="Check whether an OpenAI-compatible LLM server handles tool calling correctly.",
        epilog="Example: llm-toolcall-check --server ollama --model qwen3:4b",
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--base-url", help="API base URL, e.g. http://localhost:8000/v1 (default: $OPENAI_BASE_URL)")
    where.add_argument("--server", choices=sorted(SERVERS), help="use the default local URL of a known server")
    parser.add_argument("-m", "--model", help="model name (default: the only model the server lists)")
    parser.add_argument("--api-key", help="API key (default: $LLM_TOOLCALL_CHECK_API_KEY or $OPENAI_API_KEY)")
    parser.add_argument("-n", "--runs", type=int, default=3, help="runs per check (default: 3)")
    parser.add_argument(
        "--controls",
        action="store_true",
        help="also send each constraint check without its constraint, to tell enforcement from a model that complies anyway",
    )
    parser.add_argument("--only", help="comma-separated check ids to run")
    parser.add_argument("--skip", help="comma-separated check ids to skip")
    parser.add_argument("--timeout", type=float, default=120, help="seconds per request (default: 120)")
    parser.add_argument(
        "--max-tokens", type=int, default=4096, help="max_tokens sent with each request (default: 4096)"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print JSON")
    output.add_argument("--markdown", action="store_true", help="print a Markdown table for bug reports")
    parser.add_argument("--save-exchanges", metavar="DIR", help="save every request and reply as DIR/<check>.json")
    parser.add_argument("--fail-on-model", action="store_true", help="also exit 1 on model problems")
    parser.add_argument("--list", action="store_true", help="list the checks and exit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def save_exchanges(directory: str, exchanges: list[dict]) -> None:
    by_check: dict[str, list[dict]] = {}
    for exchange in exchanges:
        by_check.setdefault(exchange.pop("check") or "setup", []).append(exchange)
    os.makedirs(directory, exist_ok=True)
    for check_id, items in by_check.items():
        with open(os.path.join(directory, f"{check_id}.json"), "w", encoding="utf-8") as file:
            json.dump(items, file, indent=2, ensure_ascii=False)
            file.write("\n")


def _ids(value: str | None) -> set[str]:
    return {part.strip() for part in (value or "").split(",") if part.strip()}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout

    if args.list:
        for check in CHECKS:
            out.write(f"{check.id:<19} {check.title}\n")
        return 0

    known = {check.id for check in CHECKS}
    unknown = (_ids(args.only) | _ids(args.skip)) - known
    if unknown:
        sys.stderr.write(f"llm-toolcall-check: unknown check(s): {', '.join(sorted(unknown))}. See --list.\n")
        return 2
    checks = [c for c in CHECKS if (not args.only or c.id in _ids(args.only)) and c.id not in _ids(args.skip)]
    if args.runs < 1:
        sys.stderr.write("llm-toolcall-check: --runs must be at least 1\n")
        return 2

    base_url = SERVERS[args.server] if args.server else args.base_url or os.environ.get("OPENAI_BASE_URL")
    base_url = base_url or SERVERS["ollama"]
    api_key = args.api_key or os.environ.get("LLM_TOOLCALL_CHECK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    client = Client(base_url, args.model or "", api_key=api_key, timeout=args.timeout, max_tokens=args.max_tokens)
    if args.save_exchanges:
        client.exchanges = []

    try:
        if not args.model:
            models = client.models()
            if len(models) != 1:
                listed = f": {', '.join(models[:20])}" if models else ""
                sys.stderr.write(f"llm-toolcall-check: pass --model; the server lists {len(models)} model(s){listed}\n")
                return 2
            client.model = models[0]

        if not args.json and not args.markdown:
            out.write(header(client.model, client.base_url, args.runs))
            out.flush()

        def progress(result):
            if args.json or args.markdown:
                sys.stderr.write(".")
                sys.stderr.flush()
            else:
                out.write(line(result, out))
                out.flush()

        results = run_checks(client, checks, args.runs, on_result=progress, controls=args.controls)
    except Unreachable as error:
        sys.stderr.write(f"\ntoolcall-check: {error}\n")
        return 2
    except HTTPProblem as error:
        sys.stderr.write(f"\ntoolcall-check: could not list models: {error}\n")
        return 2
    except KeyboardInterrupt:
        sys.stderr.write("\ntoolcall-check: interrupted\n")
        return 130

    if args.save_exchanges:
        save_exchanges(args.save_exchanges, client.exchanges)
    if args.json or args.markdown:
        sys.stderr.write("\n")
    s = summary(results)
    if args.json:
        report = {
            "tool": {"name": "llm-toolcall-check", "version": __version__},
            "model": client.model,
            "base_url": client.base_url,
            "runs": args.runs,
            "controls": args.controls,
            "request_adjustments": client.adjustments(),
            "summary": s,
            "results": [r.to_dict() for r in results],
        }
        out.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    elif args.markdown:
        out.write(markdown(results, client.model, client.base_url, args.runs, __version__))
    else:
        out.write(footer(results))

    failing = {SERVER} | ({MODEL} if args.fail_on_model else set())
    return 1 if any(r.kinds() & failing for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
