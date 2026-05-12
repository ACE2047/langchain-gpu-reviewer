"""Smoke tests for the review chain + CLI rendering. No API key required."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.cli import _render_markdown
from src.reviewer import Issue, Review, build_chain, review_code

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_examples_exist():
    names = {p.name for p in EXAMPLES.iterdir()}
    assert {"pytorch_bad_loop.py", "cuda_uncoalesced.cu", "pytorch_slow_dataloader.py"} <= names


def test_review_schema_validates():
    r = Review(
        overall_score=7,
        issues=[
            Issue(
                severity="warning",
                category="Memory Management",
                line_range="3-5",
                description="d",
                suggestion="s",
            )
        ],
        summary="ok",
    )
    assert r.overall_score == 7
    assert r.issues[0].category == "Memory Management"


def test_score_bounds():
    with pytest.raises(ValidationError):
        Review(overall_score=11, issues=[], summary="x")


def test_chain_runs_offline(fake_llm):
    code = (EXAMPLES / "pytorch_bad_loop.py").read_text()
    report = build_chain(fake_llm).invoke({"code": code})
    assert isinstance(report, Review)
    assert len(report.issues) >= 3
    assert any("Memory" in i.category for i in report.issues)


def test_review_code_helper(fake_llm):
    report = review_code("x = 1", llm=fake_llm)
    assert report.overall_score == 4


def test_markdown_render(fake_llm):
    report = review_code("x = 1", llm=fake_llm)
    md = _render_markdown(report)
    assert "GPU Code Review" in md
    assert "WARNING" in md
    assert "Suggestion" in md
