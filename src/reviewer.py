"""GPU code review chain: classify language/kind, apply domain prompt, emit JSON report."""

from __future__ import annotations

import logging
import os
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

load_dotenv()
logger = logging.getLogger(__name__)

CHAT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

Language = Literal["python", "cuda"]
Kind = Literal["training", "inference", "kernel", "dataloader", "other"]
Severity = Literal["info", "warning", "critical"]


class Classification(BaseModel):
    language: Language = Field(description="python (PyTorch/TF) or cuda (C/C++ kernel)")
    kind: Kind = Field(description="training | inference | kernel | dataloader | other")


class Issue(BaseModel):
    severity: Severity
    category: str = Field(description="e.g. Memory Management, Mixed Precision, Memory Access, Kernel Launch")
    line_range: str = Field(description="e.g. '12-18' or '7'")
    description: str
    suggestion: str


class Review(BaseModel):
    overall_score: int = Field(ge=1, le=10, description="1=many critical issues, 10=clean")
    issues: list[Issue]
    summary: str


_PY_RULES = """You are reviewing Python GPU code (PyTorch/TF). Look for:
- Memory: unnecessary .cpu()/.cuda()/.to() transfers, loss/tensor accumulation without .item() or .detach(),
  missing torch.no_grad() in eval/inference, in-place ops that break autograd.
- Mixed Precision: opportunities for torch.autocast / GradScaler on fp32-heavy training.
- Data Loading: DataLoader with num_workers=0, missing pin_memory, missing persistent_workers, CPU transforms
  that should be on GPU.
- Anti-patterns: synchronous .item()/.cpu() inside hot loops, repeated tensor allocation in loops."""

_CUDA_RULES = """You are reviewing CUDA C/C++ code. Look for:
- Memory Access: uncoalesced global reads (e.g. column-major access on row-major arrays, stride > 1),
  shared-memory bank conflicts, missing __restrict__ / const qualifiers.
- Kernel Launch: poor block/grid dims (not multiples of warp size = 32), low occupancy, hardcoded sizes.
- Synchronization: missing __syncthreads() before shared-memory reads, unnecessary syncs, race conditions.
- Misc: divergent branches inside warps, atomic contention, host-device transfers inside loops."""


def _classifier(llm: BaseChatModel) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Classify the code. Return JSON only."),
            ("human", "{code}"),
        ]
    )
    return prompt | llm.with_structured_output(Classification)


def _reviewer(llm: BaseChatModel) -> Runnable:
    parser = PydanticOutputParser(pydantic_object=Review)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "{rules}\n\nReturn a JSON report. Be specific, cite line numbers, do not invent issues.\n{format}",
            ),
            ("human", "Code ({language}, {kind}):\n```\n{code}\n```"),
        ]
    ).partial(format=parser.get_format_instructions())
    return prompt | llm | parser


def _pick_rules(language: Language) -> str:
    return _CUDA_RULES if language == "cuda" else _PY_RULES


def build_chain(llm: BaseChatModel | None = None) -> Runnable:
    """Build the classify → route → review chain.

    Pass ``llm`` for offline testing; when omitted, a live ``ChatAnthropic`` is
    constructed and ``ANTHROPIC_API_KEY`` is required.

    Returns a Runnable that maps ``{"code": str}`` → :class:`Review`.
    """
    if llm is None:
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set; copy .env.example to .env and add your key.")
        llm = ChatAnthropic(model=CHAT_MODEL, temperature=0)
    classify = _classifier(llm)
    review = _reviewer(llm)

    def route(inputs: dict) -> dict:
        code = inputs["code"]
        cls: Classification = classify.invoke({"code": code})
        logger.info("classified as language=%s kind=%s", cls.language, cls.kind)
        return {"code": code, "language": cls.language, "kind": cls.kind, "rules": _pick_rules(cls.language)}

    return RunnableLambda(route) | review


def review_code(code: str, llm: BaseChatModel | None = None) -> Review:
    """One-shot helper: classify + review a snippet, return the structured :class:`Review`."""
    return build_chain(llm).invoke({"code": code})
