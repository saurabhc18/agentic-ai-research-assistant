import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from research_assistant import graph  # noqa: E402
from research_assistant.agents import AnalysisResult, ResearchPlan, ReviewResult  # noqa: E402
from research_assistant.llm_provider import LLMConfig  # noqa: E402
from research_assistant.utils import (  # noqa: E402
    citation_coverage,
    evaluate_citation_groundedness,
    validate_report,
)


DEFAULT_TOPICS_PATH = ROOT_DIR / "evals" / "topics.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "evals" / "results" / "latest_eval.json"


def load_topics(path: Path = DEFAULT_TOPICS_PATH, limit: int | None = None) -> list[dict]:
    """Load benchmark topics from JSON."""
    topics = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        return topics[:limit]
    return topics


def evaluate_run_result(topic_entry: dict, result: dict, duration_s: float) -> dict:
    """Compute standardized evaluation metrics for a single research run."""

    report = result.get("report", "")
    sources = result.get("sources", [])
    coverage = citation_coverage(report, sources)
    groundedness = evaluate_citation_groundedness(report, sources)
    validation = validate_report(report, sources)
    telemetry = graph.summarize_telemetry(result)

    extracted_count = sum(
        1 for src in sources if src.get("extraction_status") == "extracted"
    )
    adaptive_triggered = any(
        step.get("node") == "adaptive_researcher"
        for step in result.get("step_events", [])
    )

    return {
        "id": topic_entry.get("id", "unknown"),
        "category": topic_entry.get("category", "General"),
        "topic": topic_entry.get("topic", ""),
        "approved": bool(result.get("approved", False)),
        "validation_passed": bool(validation["valid"]),
        "review_score": int(result.get("review_score", 0)),
        "citation_coverage": round(coverage * 100, 1),
        "groundedness_score": round(groundedness["score"] * 100, 1),
        "ungrounded_claim_count": len(groundedness["ungrounded_claims"]),
        "source_count": len(sources),
        "extracted_count": extracted_count,
        "adaptive_research_triggered": adaptive_triggered,
        "retry_count": int(result.get("retry_count", 0)),
        "total_tokens": int(telemetry["total_tokens"]),
        "duration_s": round(duration_s, 2),
    }


def aggregate_metrics(rows: list[dict]) -> dict:
    """Aggregate summary statistics across evaluated benchmark runs."""

    if not rows:
        return {
            "total_runs": 0,
            "approval_rate_pct": 0.0,
            "avg_review_score": 0.0,
            "avg_citation_coverage_pct": 0.0,
            "avg_groundedness_pct": 0.0,
            "avg_sources": 0.0,
            "avg_duration_s": 0.0,
            "total_tokens": 0,
        }

    count = len(rows)
    return {
        "total_runs": count,
        "approval_rate_pct": round(
            sum(1 for r in rows if r["approved"]) / count * 100, 1
        ),
        "avg_review_score": round(
            sum(r["review_score"] for r in rows) / count, 2
        ),
        "avg_citation_coverage_pct": round(
            sum(r["citation_coverage"] for r in rows) / count, 1
        ),
        "avg_groundedness_pct": round(
            sum(r["groundedness_score"] for r in rows) / count, 1
        ),
        "avg_sources": round(sum(r["source_count"] for r in rows) / count, 1),
        "avg_duration_s": round(sum(r["duration_s"] for r in rows) / count, 2),
        "total_tokens": sum(r["total_tokens"] for r in rows),
    }


def run_offline_suite() -> dict:
    """
    Run deterministic offline quality-gate and workflow checks without
    network calls or live LLM APIs (suitable for CI and quick verification).
    """

    sample_sources = [
        {
            "source_id": "S1",
            "title": "Enterprise RAG Evaluation",
            "url": "https://example.com/rag-eval",
            "content": "Retrieval-augmented generation improves factual accuracy by 24% on dynamic enterprise benchmarks.",
            "extraction_status": "extracted",
        },
        {
            "source_id": "S2",
            "title": "Fine-Tuning Cost and Latency",
            "url": "https://example.com/ft-cost",
            "content": "Fine-tuning reduces per-query latency and enforces strict output formatting for classification tasks.",
            "extraction_status": "extracted",
        },
    ]

    valid_report = """
# 1. Executive Summary
Retrieval-augmented generation improves factual accuracy by 24% on dynamic enterprise benchmarks [S1], while fine-tuning enforces strict formatting and lower latency across real-time inference services [S2].

# 2. Introduction
Organizations choosing between retrieval-augmented generation and fine-tuning must carefully balance answer accuracy, infrastructure cost, serving latency, and data freshness across continuously evolving proprietary knowledge bases [S1][S2].

# 3. Research Questions
1. How does retrieval-augmented generation compare to fine-tuning on enterprise answer accuracy?
2. What are the infrastructure and maintenance cost trade-offs between both approaches?
3. How does end-to-end inference latency compare under real-time enterprise traffic?
4. How do scalability and data freshness differ as knowledge bases evolve?

# 4. Key Findings
- Retrieval-augmented generation improves factual accuracy by 24% on dynamic enterprise knowledge benchmarks [S1].
- Fine-tuning reduces per-query serving latency and enforces strict output formatting for constrained classification tasks [S2].

# 5. Detailed Analysis
Empirical evaluations demonstrate that retrieval-augmented generation improves factual accuracy by 24% when enterprise documents and operational policies change frequently [S1]. Conversely, fine-tuning eliminates external retrieval overhead, lowers per-query latency, and produces consistent output formatting on narrow classification and domain-style workloads [S2]. Combining retrieval with targeted fine-tuning offers a practical hybrid architecture for latency-sensitive enterprise workflows [S2].

# 6. Limitations
Available enterprise benchmarks cover narrow evaluation tasks and omit full multi-year licensing, vector-store maintenance, and engineering staffing cost breakdowns across industries [S1][S2].

# 7. Conclusion
Enterprises should adopt retrieval-augmented generation for rapidly evolving knowledge bases where factual accuracy matters most, and pair it with fine-tuning when low serving latency and deterministic output formatting are critical across production workloads.

# 8. Sources
1. [S1] [Enterprise RAG Evaluation](https://example.com/rag-eval)
2. [S2] [Fine-Tuning Cost and Latency](https://example.com/ft-cost)
""".strip()

    uncited_draft = valid_report.replace("[S1]", "").replace("[S2]", "")
    unicode_draft = valid_report.replace("[S1]", "【S1】").replace("[S2]", "【S2】")
    hallucinated_draft = valid_report.replace("24%", "89%")

    with (
        patch.object(
            graph,
            "planner_agent",
            return_value=ResearchPlan(
                questions=["Q1", "Q2", "Q3", "Q4"],
                search_queries=["q1", "q2", "q3", "q4"],
            ),
        ),
        patch.object(
            graph,
            "researcher_agent",
            return_value=[dict(src) for src in sample_sources],
        ),
        patch.object(
            graph,
            "analyst_agent",
            side_effect=[
                AnalysisResult(
                    analysis="Initial analysis [S1].",
                    evidence_gaps=["Latency comparison thin"],
                    follow_up_query="rag vs fine tuning latency",
                ),
                AnalysisResult(
                    analysis="Combined synthesis [S1][S2].",
                    evidence_gaps=[],
                    follow_up_query="",
                ),
            ],
        ),
        patch.object(graph, "adaptive_research_agent", return_value=[]),
        patch.object(graph, "writer_agent", side_effect=[uncited_draft, unicode_draft]),
        patch.object(
            graph,
            "reviewer_agent",
            return_value=ReviewResult(approved=True, score=5, feedback="Passed all checks."),
        ),
    ):
        t0 = time.perf_counter()
        workflow_result = graph.stream_research("RAG vs fine-tuning enterprise benchmarks")
        elapsed = time.perf_counter() - t0

    row = evaluate_run_result(
        {"id": "offline-smoke", "category": "Regression", "topic": "RAG vs fine-tuning"},
        workflow_result,
        elapsed,
    )

    hallucination_check = evaluate_citation_groundedness(hallucinated_draft, sample_sources)
    low_cov_check = validate_report(valid_report.replace("[S2]", "[S1]"), sample_sources)

    checks = {
        "revision_recovered_from_uncited_draft": row["approved"] and row["retry_count"] == 1,
        "unicode_citations_normalized_to_100_pct": row["citation_coverage"] == 100.0,
        "groundedness_passed_for_supported_claims": row["groundedness_score"] == 100.0,
        "hallucinated_stat_flagged": len(hallucination_check["ungrounded_claims"]) == 3,
        "low_citation_coverage_rejected": low_cov_check["valid"] is False,
    }

    return {
        "mode": "offline",
        "all_checks_passed": all(checks.values()),
        "checks": checks,
        "summary": aggregate_metrics([row]),
        "runs": [row],
    }


def run_live_evals(
    topics: list[dict],
    llm_config: LLMConfig,
) -> dict:
    """Execute the full research pipeline across benchmark topics."""

    rows = []
    cfg_dict = llm_config.model_dump()

    for entry in topics:
        print(f"[Eval] Running ({entry['id']}): {entry['topic']}", flush=True)
        t0 = time.perf_counter()
        result = graph.stream_research(entry["topic"], llm_config=cfg_dict)
        elapsed = time.perf_counter() - t0
        row = evaluate_run_result(entry, result, elapsed)
        rows.append(row)
        print(
            f"[Eval] {entry['id']}: approved={row['approved']} score={row['review_score']}/5 "
            f"coverage={row['citation_coverage']}% grounded={row['groundedness_score']}% "
            f"time={row['duration_s']}s",
            flush=True,
        )

    return {
        "mode": "live",
        "backend": llm_config.public_summary(),
        "summary": aggregate_metrics(rows),
        "runs": rows,
    }


def format_markdown_summary(payload: dict) -> str:
    """Render evaluation results as a readable Markdown table."""

    summary = payload["summary"]
    lines = [
        f"Mode: {payload['mode']} | Runs: {summary['total_runs']} | "
        f"Approval: {summary['approval_rate_pct']}% | "
        f"Avg Score: {summary['avg_review_score']}/5 | "
        f"Avg Coverage: {summary['avg_citation_coverage_pct']}% | "
        f"Avg Groundedness: {summary['avg_groundedness_pct']}%",
        "",
        "| ID | Approved | Score | Coverage | Groundedness | Sources | Adaptive | Time (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in payload["runs"]:
        lines.append(
            f"| {row['id']} | {row['approved']} | {row['review_score']}/5 | "
            f"{row['citation_coverage']}% | {row['groundedness_score']}% | "
            f"{row['source_count']} ({row['extracted_count']} ext) | "
            f"{row['adaptive_research_triggered']} | {row['duration_s']} |"
        )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run benchmark evaluations for Agentic AI Research Assistant."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline regression checks without network or LLM calls.",
    )
    parser.add_argument("--provider", default="ollama", help="LLM provider (ollama, groq, gemini, openai).")
    parser.add_argument("--model", default="", help="Model name override.")
    parser.add_argument("--limit", type=int, default=3, help="Number of benchmark topics to run.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="JSON output path.")
    args = parser.parse_args()

    if args.offline:
        payload = run_offline_suite()
    else:
        topics = load_topics(limit=args.limit)
        cfg = LLMConfig(provider=args.provider, model=args.model)
        payload = run_live_evals(topics, cfg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(format_markdown_summary(payload))
    print(f"\nSaved eval report to: {args.output}")

    if args.offline and not payload["all_checks_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
