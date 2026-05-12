"""CLI: `python -m src.cli <file>` or pipe code via `--stdin`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .reviewer import Review, review_code

log = logging.getLogger("gpu-reviewer")


def _setup_logging() -> None:
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _render_markdown(report: Review) -> str:
    """Render a :class:`Review` as a human-readable Markdown report."""
    lines = [f"# GPU Code Review — score {report.overall_score}/10", "", report.summary, ""]
    for i, issue in enumerate(report.issues, 1):
        lines += [
            f"## {i}. [{issue.severity.upper()}] {issue.category} (lines {issue.line_range})",
            issue.description,
            "",
            f"**Suggestion:** {issue.suggestion}",
            "",
        ]
    return "\n".join(lines)


def _read_code(args: argparse.Namespace) -> str:
    if args.stdin:
        data = sys.stdin.read()
        if not data.strip():
            raise ValueError("--stdin was given but no code was piped in")
        return data
    if not args.path:
        raise ValueError("Provide a path or --stdin")
    p = Path(args.path)
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")
    return p.read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Parse args, run the review chain, and print the report. Returns a process exit code."""
    _setup_logging()
    parser = argparse.ArgumentParser(prog="gpu-reviewer", description="Review a PyTorch / CUDA snippet.")
    parser.add_argument("path", nargs="?", help="Path to a .py or .cu file. Omit with --stdin.")
    parser.add_argument("--stdin", action="store_true", help="Read code from stdin")
    parser.add_argument("--format", choices=["json", "md"], default="md")
    args = parser.parse_args(argv)

    try:
        code = _read_code(args)
        report = review_code(code)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        log.error("%s", exc)
        return 2
    except Exception as exc:
        log.exception("review failed: %s", exc)
        return 1

    if args.format == "json":
        sys.stdout.write(json.dumps(report.model_dump(), indent=2) + "\n")
    else:
        sys.stdout.write(_render_markdown(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
