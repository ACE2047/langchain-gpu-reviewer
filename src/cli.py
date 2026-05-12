"""CLI: `python -m src.cli review <file>` or pipe code via `--stdin`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .reviewer import review_code


def _render_markdown(report) -> str:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-reviewer")
    parser.add_argument("path", nargs="?", help="Path to a .py / .cu file. Omit with --stdin to read from stdin.")
    parser.add_argument("--stdin", action="store_true", help="Read code from stdin")
    parser.add_argument("--format", choices=["json", "md"], default="md")
    args = parser.parse_args(argv)

    if args.stdin:
        code = sys.stdin.read()
    elif args.path:
        code = Path(args.path).read_text()
    else:
        parser.error("Provide a path or --stdin")

    report = review_code(code)
    if args.format == "json":
        print(json.dumps(report.model_dump(), indent=2))
    else:
        print(_render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
