"""Fake chat model so tests run with no API key."""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from src.reviewer import Classification, Review


class FakeReviewerLLM(FakeListChatModel):
    """Returns a canned classification via with_structured_output and a scripted
    JSON Review via normal invocation, so the full chain runs offline."""

    _classification: Classification = Classification(language="python", kind="training")

    def with_structured_output(self, schema, **_):
        if schema is not Classification:
            raise NotImplementedError(
                f"FakeReviewerLLM only scripts the Classification schema; got {schema!r}"
            )
        cls = self._classification
        return RunnableLambda(lambda _msg: schema(**cls.model_dump()))


def _fake_review_json() -> str:
    return json.dumps(
        {
            "overall_score": 4,
            "issues": [
                {
                    "severity": "warning",
                    "category": "Memory Management",
                    "line_range": "12-18",
                    "description": "Tensor accumulated on GPU without .item().",
                    "suggestion": "Use total += loss.item() to release the graph.",
                },
                {
                    "severity": "warning",
                    "category": "Mixed Precision",
                    "line_range": "9-22",
                    "description": "No autocast.",
                    "suggestion": "Wrap forward+loss in torch.autocast and use GradScaler.",
                },
                {
                    "severity": "info",
                    "category": "Memory Management",
                    "line_range": "20",
                    "description": "losses.append(loss) keeps autograd graphs alive.",
                    "suggestion": "Append loss.item() instead.",
                },
            ],
            "summary": "Three GPU-memory issues in this training loop.",
        }
    )


@pytest.fixture
def fake_llm():
    return FakeReviewerLLM(responses=[_fake_review_json()])


# Re-export so test modules can import a shared Review symbol if needed.
__all__ = ["FakeReviewerLLM", "Review", "fake_llm"]
