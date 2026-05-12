# langchain-gpu-reviewer

LangChain-powered code review agent that flags GPU performance anti-patterns in
PyTorch / CUDA snippets and returns a Pydantic-validated JSON report — powered
by **Anthropic Claude Sonnet**.

```
code → language/kind classifier → domain-specific reviewer → JSON report
```

## Architecture

```mermaid
flowchart LR
    Code["snippet<br/>(.py / .cu / stdin)"] --> Classify["Stage 1: classify<br/>llm.with_structured_output(Classification)"]
    Classify -->|"language, kind"| Route["RunnableLambda<br/>pick rules"]
    Route -->|"_PY_RULES"| Review["Stage 2: review<br/>ChatPromptTemplate → Claude → PydanticOutputParser"]
    Route -->|"_CUDA_RULES"| Review
    Review --> Validate["Stage 3: validate<br/>Pydantic Review model"]
    Validate --> Out["overall_score · issues[] · summary"]
```

The chain is intentionally a deliberate two-step LCEL composition (not a
monolithic prompt). Each step uses a tighter prompt, and future versions can
swap reviewer prompts per code type without touching the classifier.

## Quick start

```powershell
git clone https://github.com/ACE2047/langchain-gpu-reviewer
cd langchain-gpu-reviewer

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

Copy-Item .env.example .env       # add ANTHROPIC_API_KEY

python -m src.cli examples/pytorch_bad_loop.py
python -m src.cli examples/cuda_uncoalesced.cu --format json
Get-Content my_kernel.cu | python -m src.cli --stdin
```

POSIX shells: swap `Copy-Item` for `cp`, `Get-Content` for `cat`, and use
`source .venv/bin/activate`.

## CLI

| Command | Description |
|---|---|
| `python -m src.cli <file>` | Review one snippet, render Markdown. |
| `python -m src.cli <file> --format json` | Same review, raw JSON. |
| `... --stdin` | Read code from stdin instead of a file. |

Exit codes: `0` success, `1` unexpected error, `2` user error (missing key,
bad path, empty stdin).

## Review categories

| Category | Issues flagged | Applies to |
|---|---|---|
| Memory Management | unneeded `.cpu()` / `.cuda()`, tensor accumulation, missing `no_grad` / `.item()` | Python |
| Mixed Precision | missing `autocast` / `GradScaler` | Python |
| Data Loading | `num_workers=0`, missing `pin_memory`, CPU-bound transforms | Python |
| Memory Access | uncoalesced reads, bank conflicts, missing `__restrict__` | CUDA |
| Kernel Launch | bad block/grid dims, low occupancy | CUDA |
| Synchronization | missing / unnecessary `__syncthreads` | CUDA |

## Output schema

```json
{
  "overall_score": 4,
  "issues": [
    {
      "severity": "warning",
      "category": "Memory Management",
      "line_range": "12-18",
      "description": "loss tensor accumulated on GPU without .item()",
      "suggestion": "use total += loss.item()"
    }
  ],
  "summary": "Three GPU-memory issues in this training loop."
}
```

Validated by Pydantic: `overall_score` is bounded `1..10`, `severity ∈ {info, warning, critical}`, `language ∈ {python, cuda}`.

## Sample input / output

Input — `examples/pytorch_bad_loop.py`:

```python
def train(model, loader, epochs=3):
    optim = torch.optim.SGD(model.parameters(), lr=1e-3)
    losses = []
    for epoch in range(epochs):
        total = torch.tensor(0.0, device="cuda")
        for x, y in loader:
            x = x.cuda(); y = y.cuda()
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward(); optim.step(); optim.zero_grad()
            total = total + loss
            losses.append(loss)
    return losses
```

Output (Markdown form):

```text
# GPU Code Review — score 4/10

Three GPU-memory issues in this training loop.

## 1. [WARNING] Memory Management (lines 12-18)
Tensor accumulated on GPU without .item().
**Suggestion:** Use total += loss.item() to release the graph.

## 2. [WARNING] Mixed Precision (lines 9-22)
No autocast.
**Suggestion:** Wrap forward+loss in torch.autocast and use GradScaler.

## 3. [INFO] Memory Management (lines 20)
losses.append(loss) keeps autograd graphs alive.
**Suggestion:** Append loss.item() instead.
```

## Built-in test snippets

| File | Anti-patterns |
|---|---|
| `examples/pytorch_bad_loop.py` | tensor accumulation, no `autocast`, no `.item()`, list of live grad tensors |
| `examples/cuda_uncoalesced.cu` | column-major reads on row-major data, missing `__syncthreads`, non-warp block dim |
| `examples/pytorch_slow_dataloader.py` | `num_workers=0`, no `pin_memory`, CPU PIL transforms |

## Streamlit UI

```powershell
streamlit run app.py
```

Two-pane layout: paste code on the left, get a color-coded score plus the
structured Markdown report (and raw JSON in an expander) on the right.

## How it works

1. **Classify (`src/reviewer.py:_classifier`)** — a small prompt asks Claude to
   return a `Classification(language, kind)` via
   `llm.with_structured_output(Classification)`. Pydantic + Claude's native
   tool-calling guarantee the shape; no JSON-parsing failure modes.
2. **Route (`build_chain.route`)** — a `RunnableLambda` picks either
   `_PY_RULES` or `_CUDA_RULES`, and passes them plus the original code into
   the reviewer prompt as template variables.
3. **Review (`_reviewer`)** — a `ChatPromptTemplate → llm →
   PydanticOutputParser` pipeline produces a `Review` object. The parser's
   `get_format_instructions()` is embedded in the system prompt so Claude
   emits valid JSON on the first try.
4. **Validate** — Pydantic enforces `overall_score ∈ [1, 10]`,
   `severity ∈ {info, warning, critical}`, and the `Issue` shape. The chain
   raises a clear `ValidationError` if Claude ever drifts.

## Design Decisions

- **Two-stage chain over one monolithic prompt.** Splitting *what is this*
  from *what's wrong with it* lets each step use a focused prompt and bounded
  output. The classifier prompt is tiny and uses native structured output;
  the reviewer prompt is long and language-specific. Adding a new language
  becomes a 3-line change (extend `Literal`, add a `_*_RULES` block, wire
  `_pick_rules`) rather than a giant-prompt rewrite.
- **`with_structured_output` for classification, `PydanticOutputParser` for
  the review.** The classification is small and fits Claude's native tool
  schema perfectly. The review is bigger and benefits from explicit format
  instructions surfaced in the system prompt — `PydanticOutputParser`'s
  `get_format_instructions()` is the cleanest way to do that.
- **Pydantic validation on the way out.** Bounded `overall_score`,
  enum-checked `severity`, required fields. A drifting model produces a
  loud `ValidationError` instead of a silently wrong JSON blob.
- **Claude Sonnet 4.6.** Best price/quality point in the current Claude
  lineup for structured-output tasks; cheap enough for an interactive UI,
  accurate enough that the parser almost never has to retry.
- **Heuristic-free language detection.** The model classifies, not a
  regex over `.cu` extensions or `#include` directives. This means
  in-memory snippets, mixed files, and `--stdin` input all work without
  any path-based fallback.
- **CLI prints to stdout; logging goes to stderr.** Lets you pipe the JSON
  or Markdown into another tool without log noise polluting it
  (`python -m src.cli k.cu --format json | jq .overall_score`).

## Tests

```powershell
pytest -q
```

Tests use `FakeReviewerLLM` (a `FakeListChatModel` subclass that overrides
`with_structured_output`) and run with **no API key**. Coverage:

- Schema validation (`overall_score` bounds, required fields).
- Examples are present and well-formed.
- The full chain composes without an API key.
- The `review_code` helper returns a populated `Review`.
- Markdown rendering matches the expected sections.

## Make targets

```powershell
make setup     # python -m venv .venv && pip install -r requirements.txt
make test      # pytest -q
make lint      # ruff check . && ruff format --check .
make run       # streamlit run app.py
```

Windows without `make`: use `./make.ps1 <target>` — same targets.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(required for live reviews)_ | Tests run without it. |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-6` | Any tool-calling Claude works. |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR`. |

## License

MIT
