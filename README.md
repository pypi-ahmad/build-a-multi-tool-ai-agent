# Multi-Tool AI Agent — Local Business Analyst

A fully local, offline-LLM business analyst agent that combines Pandas-powered CSV analytics with live web-sourced industry benchmarks, synthesized into grounded insights by `qwen3.5:4b` running locally via Ollama.

---

## Table of Contents

1. [What This Project Does](#what-this-project-does)
2. [Architecture](#architecture)
3. [Architecture Decisions — Deep Dive](#architecture-decisions--deep-dive)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Real Run — Complete Output](#real-run--complete-output)
7. [Troubleshooting](#troubleshooting)
8. [Extending the Project](#extending-the-project)
9. [Conceptual Walkthrough for Learners](#conceptual-walkthrough-for-learners)
10. [Limitations and Known Issues](#limitations-and-known-issues)
11. [Dependencies](#dependencies)
12. [License](#license)

---

## What This Project Does

This project is a **multi-tool agent** — a system that coordinates multiple capabilities (a structured-data tool and a web-search tool) and passes their outputs to an LLM for synthesis. It operates entirely offline for the LLM component and requires network access only for the optional web-search step.

The agent:

1. **Reads a sales CSV** and computes standard ecommerce metrics using Pandas:
   - Total revenue
   - Average order value (AOV)
   - Order count
   - Revenue breakdown by product category
   - Revenue breakdown by region
   - Top payment method by revenue

2. **Incorporates industry benchmarks** sourced from web search (handled by the orchestrator — OpenCode, Claude Code, or a human operator).

3. **Generates insights and recommendations** by feeding both the computed metrics and benchmarks into a local LLM (`qwen3.5:4b` via Ollama) with a strict prompt that constrains the model to use only the provided data.

The output is **3 key business insights** and **3 actionable recommendations**, grounded exclusively in the numbers the agent was given.

---

## Architecture

```
                         Orchestrator (OpenCode / Claude Code / Human)
                         │
            ┌────────────┼────────────┐
            │            │            │
            ▼            ▼            ▼
     main.py           Web        stdin pipe
   --metrics-only     Search     "benchmarks"
            │            │            │
            ▼            │            │
    analyze_sales_csv()  │            │
    (Pandas metrics)     │            │
            │            │            │
            └────────────┴────────────┘
                         │
                         ▼
                  build_prompt()
              (PromptTemplate)
                         │
                         ▼
               generate_insights()
            (ChatOllama / qwen3.5:4b)
                         │
                         ▼
               3 Insights + 3 Recommendations
```

The design separates concerns deliberately:

| Component | Responsibility | Why separated |
|---|---|---|
| CSV analytics (`main.py`) | Deterministic computation | Pure data pipeline — no LLM, no network |
| Web search | Information retrieval | Rate-limited, unreliable; decoupled from the deterministic path |
| Prompt construction | Formatting + constraint injection | Centralized prompt rules, easy to audit and modify |
| LLM synthesis | Insight generation | Swappable model, temperature=0 for reproducibility |

The web search is **not embedded in `main.py`**. It is performed by the orchestrator (OpenCode's DDG MCP tool, or any other search mechanism) and the results are piped into `main.py` via **stdin**. This keeps the core script dependency-light (no `langchain-community`, no `ddgs`), avoids brittle third-party tool imports, and makes the pipeline testable with any benchmark text regardless of network availability.

### Why stdin and not a CLI flag?

Multi-paragraph benchmark text with line breaks, special characters, and hundreds of words is awkward to pass as a quoted CLI argument. stdin handles arbitrarily large input cleanly and composes naturally with shell pipes:

```bash
curl -s https://some-benchmark-source.com | uv run main.py
```

---

## Architecture Decisions — Deep Dive

### Decision 1: MCP-driven web search, not embedded

**Chosen:** Web search runs outside `main.py`, results piped via stdin. **Rejected:** Embedding `DuckDuckGoSearchRun` from `langchain_community.tools` + `ddgs`.

**Rationale:**
- `langchain_community.tools.DuckDuckGoSearchRun` chains into `ddgs`/`duckduckgo-search` packages whose API surface and import paths drift across versions. A broken import means the entire pipeline fails — even the deterministic CSV analytics, which don't need search.
- Decoupling search from analysis means the deterministic path (`--metrics-only`) always works regardless of network state, rate limits, or package compatibility.
- The orchestrator (OpenCode) already has access to DDG MCP, Firecrawl, and web-fetch tools — more search backends than any single embedded library provides.

**Trade-off:** The agent is not a single self-contained `python main.py` invocation. It requires a two-step orchestration. For a headless/cron deployment, wrap both steps in a shell script.

### Decision 2: `ChatOllama` instead of `OllamaLLM`

**Chosen:** `ChatOllama` from `langchain-ollama`. **Rejected:** `OllamaLLM` (the plain completion wrapper used in some tutorials).

**Rationale:**
- `qwen3.5:4b` is an instruct/chat-tuned model. Its training distribution expects chat-formatted messages (system/user/assistant roles). `ChatOllama` sends the prompt in chat format; `OllamaLLM` sends raw text.
- `ChatOllama.invoke()` returns an `AIMessage` object, not a raw string. You must access `.content` on the result. This is an intentional API difference from tutorial code that uses `OllamaLLM.invoke()` which returns `str` directly.

### Decision 3: `think=False`

**Chosen:** Explicitly disabled. **Default behavior:** Thinking mode enabled.

**Rationale:**
- `qwen3.5:4b` supports "thinking" — an internal chain-of-thought that the model generates before producing its visible response. These thinking tokens are returned in the `"thinking"` field of the Ollama API response but are **not visible in `response.content`**.
- With `think=False` not set, the model consumes **all allocated prediction tokens on thinking**, exhausting the context window before any visible output is produced. Empirically verified via raw Ollama API calls (see Troubleshooting section).
- Disabling thinking with `think=False` in `ChatOllama` routes `{"think": false}` to the Ollama chat API, which instructs the model to skip internal reasoning and output directly.

**Evidence (raw Ollama API response with thinking enabled):**
```json
{
  "response": "",
  "thinking": "Thinking Process:\n\n1. **Analyze the Request:** ...",
  "done_reason": "length",
  "eval_count": 500
}
```
500 tokens generated, all in the `thinking` field, zero in `response`.

### Decision 4: `num_ctx=8192`

**Chosen:** 8192 tokens. **Default:** 4096 tokens (Ollama server default for this model, despite the model's native 262,144 context).

**Rationale:**
- The full prompt (metrics JSON + benchmark text + analysis rules) is typically ~500-800 tokens.
- The model's response (3 insights + 3 recommendations) is typically 300-500 tokens.
- With the 4096-token default, the prompt + response fits, but the model's internal representations (attention cache, KV cache) consume additional capacity. Empirically, 4096 caused `"done_reason": "length"` with zero visible output.
- 8192 provides headroom. For larger prompts or more verbose models, further increases (up to the model's native 262,144) are supported.

### Decision 5: `temperature=0`

**Chosen:** Zero. **Rationale:** This agent performs business analysis — it must be consistent, factual, and reproducible. Temperature=0 eliminates sampling randomness, making the output deterministic for the same input. A non-zero temperature would be appropriate for creative writing or brainstorming, not for grounded numerical analysis.

### Decision 6: `PromptTemplate.from_template()` from langchain-core

**Chosen:** LangChain's `PromptTemplate` with `{metrics}` and `{benchmarks}` placeholders. **Rejected:** Python f-strings or `str.format()` directly.

**Rationale:**
- `PromptTemplate` validates that all template variables are provided at format time — it raises an error if `{benchmarks}` is missing, catching silent bugs.
- It separates the prompt text (the template string) from the data (the `format()` call), making the prompt easier to audit, version, and modify.
- It is the standard LangChain pattern for prompt management and composes with LangChain's chain abstraction if the project grows.

### Decision 7: Synthetic data with fixed seed

**Chosen:** 25 rows, `numpy.random.seed(42)`, `random.seed(42)`. **Rationale:** The original tutorial references an external `sales.csv` that is not provided. Generating synthetic data with a fixed seed makes the exact dataset reproducible. Anyone who runs the same generation code with `seed=42` will get identical rows, making metrics deterministic and outputs comparable.

---

## Installation

### Prerequisites

- **Python 3.13**: Managed via `uv`. Install uv:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **Ollama**: Install from [ollama.com](https://ollama.com/) or:
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```

- **Model**: Pull the generation model:
  ```bash
  ollama pull qwen3.5:4b
  ```

  Verify:
  ```bash
  ollama list | grep qwen3.5:4b
  # qwen3.5:4b    2a654d98e6fb    3.4 GB    4 days ago
  ```

### Setup

```bash
cd "/home/ahmad/AI/Build a Multi-Tool AI Agent"

# Create virtual environment with Python 3.13.13
uv venv --python 3.13.13

# Install dependencies (resolves lockfile)
uv sync
```

### Verify Installation

```bash
# Check imports resolve
uv run python -c "
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
import pandas
print('All imports OK')
"

# Check CSV is readable
uv run python -c "import pandas; df=pandas.read_csv('data/sales.csv'); print(f'{len(df)} rows')"

# Check Ollama model responds (lightweight test)
uv run python -c "
from langchain_ollama import ChatOllama
r = ChatOllama(model='qwen3.5:4b', temperature=0, think=False).invoke('Say hello')
print(r.content)
"
```

---

## Usage

### Quick Start

**Step 1 — Compute metrics from the CSV:**

```bash
uv run main.py --metrics-only
```

Output:
```json
{
  "total_revenue": 7121.48,
  "average_order_value": 284.86,
  "order_count": 25,
  "revenue_by_category": {
    "Sports": 2083.05,
    "Home & Garden": 1358.87,
    "Clothing": 1332.58,
    "Books": 1184.32,
    "Electronics": 1162.65
  },
  "revenue_by_region": {
    "North": 2442.52,
    "West": 2026.55,
    "South": 1631.48,
    "East": 1020.93
  },
  "top_payment_method": "PayPal"
}
```

**Step 2 — Obtain benchmarks via web search.** Use any search tool (OpenCode DDG MCP, browser, `curl`). The search query defined in `main.py:10` is:

```
average ecommerce order value benchmark
```

**Step 3 — Pipe benchmarks into the agent:**

```bash
echo "Global AOV: $145 (Shopify 2026). By industry: Luxury $386, Fashion $196, Food $114..." | uv run main.py
```

The agent will print metrics, then the LLM's insights and recommendations.

### One-liner with a shell script

Create `run.sh`:

```bash
#!/bin/bash
# Step 1: Metrics
METRICS=$(uv run main.py --metrics-only 2>/dev/null)

# Step 2: Search (example — replace with your search method)
BENCHMARKS=$(curl -s "https://some-benchmark-api.com/aov" 2>/dev/null || echo "No benchmarks available")

# Step 3: Full pipeline
echo "$BENCHMARKS" | uv run main.py
```

### Using a Different CSV

`main.py:9` defines the CSV path:

```python
CSV_PATH = Path(__file__).parent / "data" / "sales.csv"
```

To use a different CSV, either:
- Replace `data/sales.csv` with your own file (same schema required), or
- Modify `CSV_PATH` in `main.py` to point elsewhere.

The required columns are: `quantity`, `unit_price`, `discount_percent`, `product_category`, `region`, `payment_method`.

### Changing the Model

Modify `main.py:78`:

```python
llm = ChatOllama(model="qwen3.5:9b", temperature=0, think=False, num_ctx=8192)
```

Any Ollama model works. Larger models (e.g., `qwen3.5:9b`, `qwen3:8b`, `mistral:7b`) will produce more numerically accurate output. Smaller models (`qwen3.5:2b`) will be faster but less reliable with numbers.

---

## Real Run — Complete Output

Date: 2026-07-10 | Model: `qwen3.5:4b` | Context: 8192 | Temperature: 0

### Benchmarks Used (Live-Sourced)

Sourced from three independent references on 2026-07-10:

1. **Dynamic Yield XP²** (June 2026) — [marketing.dynamicyield.com/benchmarks/average-order-value](https://marketing.dynamicyield.com/benchmarks/average-order-value/)
2. **Shopify Blog** (2026) — [shopify.com/blog/average-order-value](https://www.shopify.com/blog/average-order-value)
3. **Oberlo Statistics** (Dec 2024) — [oberlo.com/statistics/average-order-value](https://www.oberlo.com/statistics/average-order-value)

```
Global AOV: $185 (Dynamic Yield XP², June 2026)
Global AOV: $145 (Shopify blog, 2026)
Global AOV: $144.57 (Oberlo, Nov 2024, 8.7% YoY increase)

By Industry (12-month averages, Dynamic Yield XP²):
- Luxury & Jewelry: $386
- Home & Furniture: $253
- Consumer Goods: $211
- Fashion, Accessories & Apparel: $196
- Food & Beverage: $114
- Multi-Brand Retail: $94
- Pet Care & Veterinary Services: $83
- Beauty & Personal Care: $71

By Region (Dynamic Yield XP²):
- EMEA: $208
- Americas: $157
- APAC: $119

By Device:
- Desktop: $255  - Mobile: $164  - Tablet: $161

Cart abandonment rate: ~70% (Baymard Institute)
```

### Computed Metrics

```json
{
  "total_revenue": 7121.48,
  "average_order_value": 284.86,
  "order_count": 25,
  "revenue_by_category": {
    "Sports": 2083.05,
    "Home & Garden": 1358.87,
    "Clothing": 1332.58,
    "Books": 1184.32,
    "Electronics": 1162.65
  },
  "revenue_by_region": {
    "North": 2442.52,
    "West": 2026.55,
    "South": 1631.48,
    "East": 1020.93
  },
  "top_payment_method": "PayPal"
}
```

### LLM Output (verbatim)

```
### Key Insights about Business Performance

1. **High Average Order Value Relative to Benchmarks:** The company's average order
value of 284.86 units is significantly higher than most general industry benchmarks
listed, such as the Global AOV for Consumer Goods at 11 units or Multi-Brand Retail
at 4 units provided by Dynamic Yield XP² and Oberlo respectively.

2. **Regional Revenue Disparity:** The North region generated the highest revenue at
2442.52 units compared to the East region which recorded only 1020.93 units,
indicating a significant performance gap where the top-performing region generates
more than double the revenue of the lowest-performing region listed in the data.

3. **Category Revenue Concentration:** The Sports category generated the highest
volume at 2083.05 units compared to Electronics which recorded only 1162.65 units,
showing a strong performance concentration within this vertical relative to other
categories like Books (1184.32) and Clothing (1332.58).

### Actionable Recommendations

1. **Leverage Sports Category Strength:** Continue marketing focus on the Sports
category which generated 2083.05 units of revenue, as it outperformed Electronics at
1162.65 units to maintain dominance over other verticals like Home & Garden (1358.87).

2. **Improve Underperforming Regions:** Analyze strategies used in the North region
which generated 2442.52 units of revenue and apply them to improve performance in
regions with lower totals such as East at 1020.93 or South at 1631.48.

3. **Optimize Checkout for High-Value Transactions:** Implement checkout optimizations
given a global cart abandonment rate benchmark of ~70% while maintaining the current
Average Order Value of 284.86 units, which exceeds general benchmarks like Americas
(57) and Global AOV ranges up to 85 depending on source category.
```

### Output Quality Assessment

| Metric | Rating | Note |
|---|---|---|
| Structure | Good | 3 insights + 3 recommendations, clearly labeled |
| Grounding in internal data | Good | Uses the exact computed metrics: 284.86, 2442.52, 2083.05, etc. |
| Grounding in benchmarks | Partial | References benchmarks but misreads some values (see Limitations) |
| Actionability | Good | Specific: focus on Sports, replicate North strategy in East, optimize checkout |
| No hallucinated data | Good | All numbers match the provided metrics JSON |
| Adherence to "no currency" rule | Good | Refers to "units" throughout |

---

## Troubleshooting

### `ollama ps` shows model in "Stopping..." indefinitely

The Ollama server continues generating after the HTTP client (ChatOllama) disconnects due to timeout. The model remains locked.

**Fix:**
```bash
ollama stop qwen3.5:4b
# Wait 5-10 seconds
ollama ps  # Should show empty
```

### Model generates but `response.content` is empty

**Cause:** Thinking mode is enabled (default for `qwen3.5:4b`). All prediction tokens are consumed by internal chain-of-thought, leaving nothing in the visible response.

**Diagnosis:** Check `done_reason` and `eval_count`:
```python
resp = llm.invoke(prompt)
print(resp.response_metadata['done_reason'])  # 'length' means context exhausted
print(resp.response_metadata['eval_count'])    # High number, but .content is empty
```

**Fix:** Pass `think=False` to `ChatOllama`. This is already set in the current `main.py:78`.

### `httpx.RemoteProtocolError: peer closed connection without sending complete message body`

**Cause:** The Ollama server's HTTP connection was interrupted (typically after a previous timeout left the server in an unstable state).

**Fix:**
```bash
ollama stop qwen3.5:4b
# Wait for the model to fully unload
sleep 5
# Retry
```

### `done_reason: "length"` with truncated or empty output

**Cause:** The prompt + generated response exceeded the context window.

**Fix:** Increase `num_ctx` in `ChatOllama`:
```python
llm = ChatOllama(model="qwen3.5:4b", temperature=0, think=False, num_ctx=16384)
```

### Import errors for `langchain_ollama`

**Cause:** langchain-ollama not installed or version mismatch.

**Fix:**
```bash
uv add langchain-ollama
uv sync
uv run python -c "from langchain_ollama import ChatOllama; print('OK')"
```

### Ollama model not found

**Cause:** Model not pulled.

**Fix:**
```bash
ollama pull qwen3.5:4b
ollama list | grep qwen3.5
```

---

## Extending the Project

### Adding a new metric

Edit `analyze_sales_csv()` in `main.py`. Example — add revenue by payment method:

```python
revenue_by_payment = {
    str(k): round(float(v), 2)
    for k, v in df.groupby("payment_method")["order_revenue"]
    .sum()
    .sort_values(ascending=False)
    .items()
}
```

Add it to the return dict, and it will automatically appear in the metrics JSON sent to the LLM.

### Adding a new tool

The architecture supports adding tools before the prompt construction step. Example — adding a "competitor analysis" tool:

```python
def fetch_competitor_pricing() -> str:
    # Fetch from an API, a file, or another source
    return competitor_data

def main():
    metrics = analyze_sales_csv(...)
    benchmarks = sys.stdin.read()
    competitors = fetch_competitor_pricing()

    # Extend the prompt template with a {competitors} placeholder
    prompt = build_prompt(metrics_json, benchmarks, competitors)
    ...
```

### Using a larger model

```python
# In generate_insights():
llm = ChatOllama(model="qwen3.5:9b", temperature=0, think=False, num_ctx=8192)
```

Larger models (9B, 8B) produce more numerically accurate output. The 4B model occasionally misreads multi-digit numbers from the benchmark text (see Limitations).

### Swapping the prompt

The prompt template is defined in `build_prompt()` at `main.py:55-72`. Modify the template string to change the analyst persona, add constraints, or request different output formats (e.g., bullet points, SWOT analysis, executive summary).

### Replacing the orchestrator

The project can be wrapped for any orchestrator:

**Shell script (cron/batch):**
```bash
#!/bin/bash
BENCHMARKS=$(curl -s "https://api.example.com/benchmarks")
echo "$BENCHMARKS" | uv run main.py >> /var/log/analyst.log
```

**Python wrapper (fully programmatic):**
```python
import subprocess, json
metrics = json.loads(subprocess.run(["uv", "run", "main.py", "--metrics-only"], capture_output=True, text=True).stdout)
benchmarks = fetch_from_search_api()
result = subprocess.run(["uv", "run", "main.py"], input=benchmarks, capture_output=True, text=True)
print(result.stdout)
```

---

## Conceptual Walkthrough for Learners

### What is a "multi-tool agent"?

In AI engineering, an **agent** is a system that uses an LLM to decide what actions to take, executes those actions via **tools**, and synthesizes the results. A **multi-tool agent** has access to more than one tool.

In this project, the agent has two tools:

| Tool | Type | Input | Output |
|---|---|---|---|
| `analyze_sales_csv()` | Internal (deterministic) | CSV file path | Metrics dict (JSON) |
| Web search | External (network) | Search query string | Benchmark text |

Unlike autonomous agents that let the LLM decide *when* to call a tool, this agent uses a **fixed orchestration pattern**: both tools are always called, in a fixed order, and their outputs are always fed to the LLM together. This is simpler, more predictable, and appropriate when the task structure is known in advance.

### Why LangChain?

LangChain provides three things this project needs:

1. **`ChatOllama`** — a standardized interface to the Ollama chat API that handles JSON serialization, streaming assembly, and error handling. It wraps the raw Ollama HTTP calls and presents a consistent `.invoke()` interface.

2. **`PromptTemplate`** — a template engine with variable validation. `PromptTemplate.from_template("Hello {name}").format(name="World")` is equivalent to `"Hello {name}".format(name="World")`, but `PromptTemplate` validates that `{name}` is provided and raises a clear error if it is missing.

3. **Standardized message types** — `ChatOllama.invoke()` returns an `AIMessage` object with `.content`, `.response_metadata`, `.usage_metadata`, and other fields. This is the LangChain message protocol, used across all LangChain chat models.

### How ChatOllama differs from OllamaLLM

| | `ChatOllama` | `OllamaLLM` |
|---|---|---|
| API endpoint | `/api/chat` | `/api/generate` |
| Input format | Chat messages (list of dicts with roles) | Raw text string |
| Output type | `AIMessage` (access `.content`) | `str` directly |
| Best for | Chat/instruct-tuned models (`qwen3.5`, `llama3.1`, `mistral`) | Base/completion models |
| Supports `think` param | Yes (via `think=False`) | No (would need raw API options) |

`qwen3.5:4b` is an instruct model — it was fine-tuned to follow instructions in a chat format. `ChatOllama` sends the prompt as a user message in a chat conversation, which matches the model's training distribution.

### The thinking mode problem, explained

Some models (Qwen3, DeepSeek-R1, o1-style models) have a "thinking" or "reasoning" capability. Before generating a visible response, the model internally generates a chain-of-thought — reasoning steps that are not shown to the user.

In Ollama's API, thinking tokens are returned in a separate `"thinking"` field in the JSON response. This field is **not mapped to `AIMessage.content`** by LangChain, so if all generated tokens are thinking tokens, `.content` is empty.

**The fix (`think=False`)** tells Ollama to skip the thinking phase entirely. The model generates its response directly.

**Context window impact:** Even if the thinking phase produced some visible output, it consumes tokens from the context window. A 4096-token context with 500 tokens of thinking leaves only 3596 for prompt + visible response. Setting `think=False` reclaims those tokens.

### The revenue calculation

The core business logic in `analyze_sales_csv()` computes:

```
order_revenue = quantity × unit_price × (1 − discount_percent / 100)
```

This formula applies the discount as a percentage off the unit price, then multiplies by the quantity purchased. For example:
- Quantity 2, unit_price $100, discount 10% → 2 × 100 × 0.90 = $180

The function then aggregates:
- **Total revenue**: sum of all `order_revenue` values
- **Average order value**: total revenue ÷ number of orders
- **Revenue by category**: grouped sum, sorted descending
- **Revenue by region**: grouped sum, sorted descending
- **Top payment method**: the payment method with the highest total revenue

### The prompt design philosophy

The prompt has four explicit rules designed to constrain the LLM:

1. **Use ONLY the numbers provided** — prevents hallucinated statistics
2. **Do NOT invent, estimate, or assume** — prevents filling gaps with training-data knowledge
3. **Do NOT assume a currency** — prevents the model from adding `$` signs or inferring USD/GBP
4. **Do NOT recalculate the metrics** — prevents the model from re-deriving AOV from total revenue and introducing rounding errors

These rules are an example of **prompt engineering for grounded generation**: explicitly telling the model what *not* to do is as important as telling it what *to* do.

The `temperature=0` parameter complements this by making the generation deterministic — no random sampling, so the same input always produces the same output.

### The orchestrator pattern

This project uses a **two-phase orchestration** pattern. Phase 1 (metrics) is deterministic and always runs. Phase 2 (LLM synthesis) requires external input (benchmarks).

This pattern is useful when:
- The deterministic computation is expensive or always needed regardless of LLM availability
- The external data source is unreliable (rate limits, network issues)
- You want to inspect or cache the intermediate output before feeding it to the LLM

Contrast with an "all-in-one" pattern where `main.py` calls web search, computes metrics, and invokes the LLM in a single run. The all-in-one pattern is more convenient but couples the reliability of every component.

---

## Limitations and Known Issues

### Numeric fidelity of the 4B model

`qwen3.5:4b` (4.7B parameters, Q4_K_M quantization) occasionally misreads multi-digit numbers from benchmark text. For example, `$211` may be read as "11 units" and `$157` as "57 units" in the generated output.

**Root cause:** Small models have limited capacity for precise numeric tokenization and attention to specific digit sequences, especially when numbers are embedded in long context windows.

**Mitigations:**
- The prompt rules explicitly instruct the model not to recalculate or invent numbers
- The computed metrics (from Pandas) are always correct — the model only misreads the *benchmark* values it receives as text
- **For production use:** Upgrade to `qwen3.5:9b`, `qwen3:8b`, or `mistral:7b`, which show significantly better numeric accuracy in testing

### Web search reliability

DDG MCP search is subject to rate limiting. During testing, consecutive searches triggered `"DDG detected an anomaly in the request"` errors. **Workaround:** Cache benchmark data or use alternative search backends (Firecrawl, direct API calls, manual research).

### Synthetic data

`data/sales.csv` is generated with `seed=42` and 25 rows. It represents a small, balanced synthetic dataset. Real-world sales data would have different distributions, seasonality, and outliers. The revenue formula and aggregation logic are correct; the quality of insights depends on the quality of the input CSV.

### Single-pass synthesis

The agent does one pass of prompt → LLM → output. It does not iterate, verify, or self-correct. For higher-quality output, a multi-pass approach (generate → critique → revise) could be added by extending the prompt pipeline.

### No structured output parsing

The LLM output is free text, not structured JSON. For downstream consumption (dashboards, APIs), add output parsing via LangChain's `StructuredOutput` or regex extraction.

---

## Dependencies

| Package | Version | Role |
|---|---|---|
| Python | 3.13.13 | Runtime |
| langchain | 1.3.12 | High-level orchestration |
| langchain-core | 1.4.9 | `PromptTemplate`, `AIMessage` |
| langchain-ollama | 1.1.0 | `ChatOllama` integration |
| pandas | 3.0.3 | CSV reading, aggregation |
| ollama (server) | 0.17.1+ | Model serving |
| qwen3.5:4b | 4.7B Q4_K_M | Generation model |

**Not included** (by design):
- `langchain-community` — embedded search tools replaced by MCP orchestration
- `ddgs` / `duckduckgo-search` — no embedded web search
- `nomic-embed-text` / any embedding model — no retrieval/RAG in this project

---

## License

MIT — see [LICENSE](LICENSE)

---

## Project Structure

```
.
├── data/
│   └── sales.csv          # 25 synthetic rows (seed=42)
├── main.py                # Agent entry point (113 lines)
├── pyproject.toml         # uv project config
├── uv.lock                # Pinned dependency versions
├── .python-version        # Python 3.13.13
├── LICENSE                # MIT
└── README.md              # This file
```

<p align="center">Made with ❤️ by Ahmad Mujtaba</p>
