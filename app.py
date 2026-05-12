"""Streamlit UI for the GPU code reviewer: paste code, get a structured review."""

from __future__ import annotations

import logging
import os

import streamlit as st

from src.cli import _render_markdown
from src.reviewer import review_code

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("gpu-reviewer.ui")

st.set_page_config(page_title="GPU Code Reviewer", layout="wide")
st.title("GPU Code Reviewer")
st.caption("LangChain + Claude Sonnet. Paste PyTorch / CUDA code; get a structured review.")

left, right = st.columns(2)

with left:
    st.subheader("Code")
    code = st.text_area(
        "Paste a PyTorch training loop, inference snippet, or CUDA kernel:",
        height=500,
        placeholder="# e.g. for x, y in loader:\n#     loss = model(x).mean()\n#     loss.backward()",
    )
    run = st.button("Review", type="primary", disabled=not code.strip())

with right:
    st.subheader("Review")
    if run:
        with st.spinner("Reviewing…"):
            try:
                report = review_code(code)
            except RuntimeError as exc:
                st.error(str(exc))
            except Exception as exc:
                log.exception("review failed")
                st.error(f"Review failed: {exc}")
            else:
                score = report.overall_score
                color = "#1f883d" if score >= 8 else "#bf8700" if score >= 5 else "#cf222e"
                st.markdown(
                    f"<h2 style='color:{color}'>Score {score}/10</h2>",
                    unsafe_allow_html=True,
                )
                st.markdown(_render_markdown(report))
                with st.expander("Raw JSON"):
                    st.json(report.model_dump())
    else:
        st.info("Paste code on the left and click **Review**.")
