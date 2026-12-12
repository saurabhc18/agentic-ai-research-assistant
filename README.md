# Agentic AI Research Assistant

An AI research assistant where multiple specialized agents collaborate to turn any topic into a structured, cited Markdown report. Instead of relying on a single prompt, the system plans research questions, gathers real web and academic sources, checks for missing evidence, writes the report, and verifies citations and quality before showing the final result.

---

## How It Works

```mermaid
flowchart LR
    User([Research Topic]) --> Planner[1. Planner<br/>4 Questions & Queries]
    Planner --> Researcher[2. Researcher<br/>Web & Paper Search]
    Researcher --> Analyst[3. Analyst<br/>Synthesizes Findings]
    Analyst -->|Missing Evidence?| Adaptive[Follow-Up Search]
    Adaptive --> Analyst
    Analyst --> Writer[4. Writer<br/>Drafts 8-Section Report]
    Writer --> Reviewer[5. Reviewer<br/>Checks Quality & Citations]
    Reviewer -->|Needs Fix| Writer
    Reviewer -->|Approved| Output([Final Report + Trace])
```

| Agent | Role |
| --- | --- |
| **Planner** | Breaks the topic into 4 focused research questions and search queries. |
| **Researcher** | Searches the web (`ddgs`) with free OpenAlex, arXiv, and Wikipedia fallbacks, then extracts article text. |
| **Analyst** | Summarizes key findings, compares viewpoints, and triggers a follow-up search if a question lacks evidence. |
| **Writer** | Writes an 8-section Markdown report with inline `[S1]`, `[S2]` citations. |
| **Reviewer** | Runs automated completeness/citation/groundedness checks plus a 5-point AI review before approving. |

---

## Key Features

- **Local or Cloud LLMs:** Run free locally with **Ollama** (`qwen2.5:3b`) or switch in the sidebar to **Groq**, **Google Gemini**, **OpenAI**, or any OpenAI-compatible API.
- **Reliable Source Retrieval:** Filters out ad links and broken redirects, extracts full-page content concurrently, and falls back to academic APIs if web search is throttled.
- **Built-In Quality & Groundedness Checks:** Enforces all 8 sections, at least 75% citation coverage, and sentence-level alignment between claims and retrieved sources.
- **Live Progress & Export:** Streams each agent's progress in Streamlit and lets you download both the final Markdown report and a JSON run trace (`research_run_trace.json`).

---

## Benchmark Results

Measured on real runs in this project:

| Setup | Sources | Citation Coverage | Groundedness | Review Score | Time |
| --- | --- | --- | --- | --- | --- |
| Initial Baseline (`qwen2.5:3b` CPU) | 2 | 0.0% | — | 2/5 (Not approved) | 17m 52s |
| Upgraded Pipeline (`qwen2.5:3b` CPU) | 8 | 100.0% | 100.0% | 5/5 (Approved) | 7m 5s |
| Upgraded Pipeline (Groq `openai/gpt-oss-120b`) | 10 | 100.0% | 100.0% | 5/5 (Approved) | 1m 24s |

---

## Quick Start

### 1. Create a virtual environment and install packages
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure your model
```powershell
Copy-Item .env.example .env
```
- **Local (free, offline LLM):** Install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:3b`.
- **Cloud (faster):** Select **Groq**, **Gemini**, or **OpenAI** in the Streamlit sidebar, paste your API key, and click **Refresh Available Models**.

### 3. Run the app
```powershell
python -m streamlit run app.py
```

---

## Tests & Evaluations

```powershell
# Run unit tests (41 tests, offline)
python -m pytest -v

# Run offline regression evaluation checks
python evals/run_evals.py --offline

# Run live benchmark topics (optional)
python evals/run_evals.py --provider groq --model openai/gpt-oss-120b --limit 3
```

---

## Project Structure

- `app.py` — Streamlit UI, sidebar provider selector, live progress, report & trace downloads
- `src/research_assistant/agents.py` — Planner, Researcher, Adaptive Researcher, Analyst, Writer, Reviewer
- `src/research_assistant/extractor.py` — Concurrent HTML fetcher, text cleaner, and prompt-injection filter
- `src/research_assistant/graph.py` — LangGraph workflow, routing rules, streaming, and telemetry
- `src/research_assistant/llm_provider.py` — Ollama and OpenAI-compatible model factory + live model listing
- `src/research_assistant/utils.py` — Report validator, citation coverage, groundedness check, and Markdown builder
- `evals/` — Benchmark topics (`topics.json`) and evaluation script (`run_evals.py`)
- `tests/` — Unit and workflow test suite
