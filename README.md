# Agentic AI Research Assistant

A multi-agent autonomous research and report generation system built with **LangGraph**, **LangChain**, **Streamlit**, and pluggable **local (Ollama) / cloud (OpenAI-compatible)** LLMs. Given a research topic, specialized agents decompose the request into research questions, retrieve and extract web + academic evidence, detect evidence gaps for adaptive follow-up search, synthesize findings, generate a structured report, and run deterministic + LLM quality and groundedness checks.

---

## Architecture

```mermaid
flowchart TD
    START([User Topic]) --> Planner[Planner Agent]
    Planner --> Researcher[Researcher Agent<br/>DDGS + OpenAlex / arXiv / Wikipedia<br/>+ Concurrent HTML Extraction]
    Researcher --> Analyst[Analyst Agent<br/>Synthesis & Gap Detection]
    Analyst -->|Evidence Gap Found & retries < 1| Adaptive[Adaptive Re-Search Agent]
    Adaptive -->|New Sources Added| Analyst
    Adaptive -->|No New Sources| Writer[Writer Agent]
    Analyst -->|Evidence Sufficient| Writer
    Writer --> Reviewer[Reviewer Gate<br/>Deterministic Validator +<br/>Groundedness + 5-Point Rubric]
    Reviewer -->|Approved or retry >= 2| END([Verified Report + JSON Trace])
    Reviewer -->|Revision Needed| Writer
```

---

## Key Engineering Features

- **Multi-Agent LangGraph Orchestration ([`graph.py`](src/research_assistant/graph.py)):** Separates planning, retrieval, synthesis, adaptive re-search, writing, and quality review with bounded conditional loops (`research_retries < 1`, `retry_count < 2`) and live node streaming via `stream_research()`.
- **Resilient Multi-Source Retrieval ([`agents.py`](src/research_assistant/agents.py)):** Queries DuckDuckGo/Brave/Yahoo/Mojeek backends while filtering out redirect-only paths and paid-ad URLs (`bing.com/aclick`, `duckduckgo.com/y.js`), and automatically falls back to zero-key public APIs (**OpenAlex**, **arXiv**, and **Wikipedia**) if web search engines rate-limit or return unusable links.
- **Concurrent Full-Page Extraction & Sanitization ([`extractor.py`](src/research_assistant/extractor.py)):** Fetches up to 4 URLs concurrently via `httpx` + `lxml.html`, strips navigation/boilerplate, blocks localhost/private IPs and binary extensions, sanitizes prompt-injection patterns, and selects query-relevant passages (`select_relevant_excerpts`) with graceful snippet fallback.
- **Adaptive Evidence-Gap Re-Search:** `analyst_agent` emits structured `evidence_gaps` and a targeted `follow_up_query` when one of the four research questions lacks evidence, triggering `adaptive_researcher_node` automatically before drafting.
- **Deterministic Quality Gates & Groundedness Verification ([`utils.py`](src/research_assistant/utils.py)):**
  - `validate_report()` enforces all 8 sections (numbered or unnumbered), non-empty section bodies, minimum word counts, complete `Conclusion`, valid `[S#]` syntax, and a **>= 75% citation coverage** floor (listing exact missing `[S#]` IDs on rejection).
  - `normalize_citations()` standardizes Unicode (`【S1】`) and grouped (`[S1, S2]`) citation markers.
  - `evaluate_citation_groundedness()` performs fast sentence-level keyword and percentage alignment checks between each cited claim and its retrieved source text.
  - `with_verified_sources()` deterministically attaches verified clickable URLs for `# 8. Sources`.
- **Pluggable LLM Backend & Telemetry ([`llm_provider.py`](src/research_assistant/llm_provider.py)):** Supports local **Ollama** and OpenAI-compatible cloud endpoints (**Groq**, **Google Gemini**, **OpenAI**, or custom base URLs) with live `/models` discovery, `json_schema -> function_calling -> json_mode` structured output fallbacks, and per-agent latency + token telemetry exported as JSON.
- **Live Streaming Streamlit UI ([`app.py`](app.py)):** Displays real-time step progress (`st.status`), a 5-metric Evaluation Dashboard (`Sources Retrieved`, `Review Score`, `Citation Coverage`, `Groundedness`, `Execution Time`), a `Retrieved Evidence Inspector`, downloadable Markdown reports, and downloadable JSON run traces.

---

## Observed Run Progression

Measured across real executions on the topic *"Impact of generative AI on software engineering productivity, developer skills, and security"* and *"RAG vs. fine-tuning on enterprise LLM accuracy, cost, and latency"*:

| Configuration | Sources Retrieved | Citation Coverage | Groundedness | Review Score | Execution Time |
| --- | --- | --- | --- | --- | --- |
| Baseline (Local Ollama `qwen2.5:3b` CPU) | 2 | 0.0% | — | 2/5 (Not approved) | 17m 52s |
| Upgraded Pipeline (Local Ollama `qwen2.5:3b` CPU) | 8 (3 full-page) | 100.0% | 100.0% | 5/5 (Approved) | 7m 5s |
| Upgraded Pipeline (Groq `openai/gpt-oss-120b`) | 10 (5 full-page, adaptive re-search 8 → 10) | 100.0% | 100.0% | 5/5 (Approved) | 1m 24s |

---

## Project Structure

```text
agentic-ai-research-assistant/
├── app.py                              # Streamlit UI, sidebar provider config, streaming & downloads
├── evals/
│   ├── topics.json                     # 6-topic multi-domain evaluation benchmark
│   └── run_evals.py                    # Offline regression suite & live benchmark runner
├── src/research_assistant/
│   ├── agents.py                       # Planner, Researcher, Adaptive Researcher, Analyst, Writer, Reviewer
│   ├── extractor.py                    # Concurrent HTML fetcher, sanitizer, and passage ranker
│   ├── graph.py                        # LangGraph StateGraph, conditional routers, streaming & telemetry
│   ├── llm_provider.py                 # Ollama & OpenAI-compatible factory, model discovery, usage tracking
│   └── utils.py                        # Validation gates, citation normalization, groundedness, report export
├── tests/
│   ├── test_evals.py
│   ├── test_extractor.py
│   ├── test_llm_provider.py
│   ├── test_utils.py
│   └── test_workflow.py
├── pyproject.toml                      # Pytest pythonpath & testpaths configuration
├── requirements.txt
└── .env.example
```

---

## Setup & Usage

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and set your preferred backend:
```powershell
Copy-Item .env.example .env
```
- **Local mode (default):** Ensure [Ollama](https://ollama.com) is running with `ollama pull qwen2.5:3b`.
- **Cloud mode (optional):** Set `LLM_PROVIDER=groq` (or `gemini` / `openai` / `openai_compatible`) and your API key in `.env`, or paste it directly into the Streamlit sidebar and click **Refresh Available Models**.

### 3. Launch the App
```powershell
python -m streamlit run app.py
```

---

## Testing & Evaluation

Run the unit test suite (41 mocked/deterministic tests, no network or API key required):
```powershell
python -m pytest -v
```

Run the deterministic offline evaluation checks:
```powershell
python evals/run_evals.py --offline
```

Run live benchmarks across `evals/topics.json`:
```powershell
python evals/run_evals.py --provider groq --model openai/gpt-oss-120b --limit 3
```

---

## Design Trade-Offs & Known Limitations

- **Lexical Groundedness vs. NLI Judge:** `evaluate_citation_groundedness()` uses fast token-overlap and percentage matching so it runs in milliseconds on CPU-only laptops without adding another LLM pass; it catches fabricated percentages and off-topic citations, though subtle semantic misinterpretations using shared keywords would require a dedicated NLI/LLM claim verifier.
- **Public HTML Search Rate Limits:** Free web search backends (`ddgs`) occasionally return redirect links or rate-limit repeated runs; the OpenAlex/arXiv/Wikipedia API fallbacks maintain retrieval reliability at the cost of leaning more academic when web scrapers throttle.
- **CPU Inference Latency:** Local 3B models on CPU-only laptops take ~7 minutes per full run due to sequential token generation, whereas switching to an OpenAI-compatible API backend in the sidebar reduces end-to-end runtime to ~1–1.5 minutes.
