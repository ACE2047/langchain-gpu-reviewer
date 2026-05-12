# langchain-gpu-reviewer

LangChain-powered code review agent that flags GPU performance anti-patterns in PyTorch / CUDA snippets and returns a structured JSON report, powered by **Anthropic Claude**.

```
code → language/kind classifier → domain-specific reviewer (Claude Sonnet) → Pydantic-validated JSON
```

## Quick start

```bash
git clone https://github.com/ACE2047/langchain-gpu-reviewer
cd langchain-gpu-reviewer
python -m venv .venv && .venv\Scripts\activate    # Windows
pip install -r requirements.txt
cp .env.example .env                              # add ANTHROPIC_API_KEY

python -m src.cli examples/pytorch_bad_loop.py
python -m src.cli examples/cuda_uncoalesced.cu --format json
cat my_kernel.cu | python -m src.cli --stdin
```

## Multi-step chain

The reviewer is a deliberate two-step LangChain chain, not a monolithic prompt — separating classification from review lets each step use a tighter prompt and lets a future version swap in different reviewers per code type.

| Step | What it does | LangChain primitive |
|---|---|---|
| 1. Classify | Detect language (Python / CUDA) and kind (training / inference / kernel / dataloader) | `llm.with_structured_output(Classification)` |
| 2. Review   | Apply the matching review-rule system prompt and emit JSON | `ChatPromptTemplate` → `llm` → `PydanticOutputParser` |
| 3. Validate | Pydantic enforces score range, severity enum, required fields | `Review` model |

The two-step chain is wired with `RunnableLambda` + LCEL composition in [src/reviewer.py:build_chain](src/reviewer.py).

## Review categories

| Category | Issues flagged | Applies to |
|---|---|---|
| Memory Management | unneeded `.cpu()`/`.cuda()`, tensor accumulation, missing `no_grad` / `.item()` | Python |
| Mixed Precision | missing `autocast` / `GradScaler` | Python |
| Data Loading | `num_workers=0`, missing `pin_memory`, CPU-bound transforms | Python |
| Memory Access | uncoalesced reads, bank conflicts | CUDA |
| Kernel Launch | bad block/grid dims, low occupancy | CUDA |
| Synchronization | missing / unnecessary `__syncthreads` | CUDA |

## Output schema

```json
{
  "overall_score": 4,
  "issues": [
    {"severity": "warning", "category": "Memory Management",
     "line_range": "12-18",
     "description": "loss tensor accumulated on GPU without .item()",
     "suggestion": "use total += loss.item()"}
  ],
  "summary": "Three GPU-memory issues in this training loop."
}
```

## Example output (markdown)

Running `python -m src.cli examples/pytorch_bad_loop.py` against Claude produces something like:

```
# GPU Code Review — score 4/10

Three GPU-memory issues in this training loop.

## 1. [WARNING] Memory Management (lines 12-18)
Tensor accumulated on GPU without .item().
**Suggestion:** Use total += loss.item() to release the graph.
...
```

## Built-in test snippets

| File | Anti-patterns |
|---|---|
| `examples/pytorch_bad_loop.py` | tensor accumulation, no `autocast`, no `.item()`, list of live grad tensors |
| `examples/cuda_uncoalesced.cu` | column-major reads on row-major data, missing `__syncthreads`, non-warp block dim |
| `examples/pytorch_slow_dataloader.py` | `num_workers=0`, no `pin_memory`, CPU PIL transforms |

## Streamlit UI

```bash
streamlit run app.py
```

Two-pane layout: paste code on the left, get a color-coded score plus the structured Markdown report (and raw JSON in an expander) on the right.

## Tests

```bash
pytest -q
```

Tests use a `FakeListChatModel` and run with **no API key**. They cover schema validation, chain wiring, and CLI rendering.

## Configuration

| Env var | Default |
|---|---|
| `ANTHROPIC_API_KEY` | _(required for live reviews)_ |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` |

## License

MIT
