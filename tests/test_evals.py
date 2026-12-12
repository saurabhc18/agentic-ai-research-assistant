from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evals.run_evals import (  # noqa: E402
    aggregate_metrics,
    format_markdown_summary,
    load_topics,
    run_offline_suite,
)


def test_load_topics_respects_limit():

    topics = load_topics(limit=3)
    assert len(topics) == 3
    assert all("id" in t and "topic" in t for t in topics)


def test_offline_eval_suite_passes_all_regression_checks():

    payload = run_offline_suite()
    assert payload["mode"] == "offline"
    assert payload["all_checks_passed"] is True
    assert all(payload["checks"].values())

    summary_md = format_markdown_summary(payload)
    assert "| offline-smoke |" in summary_md


def test_aggregate_metrics_handles_empty_and_multiple_runs():

    empty = aggregate_metrics([])
    assert empty["total_runs"] == 0

    agg = aggregate_metrics([
        {
            "approved": True,
            "review_score": 5,
            "citation_coverage": 100.0,
            "groundedness_score": 100.0,
            "source_count": 8,
            "duration_s": 40.0,
            "total_tokens": 1000,
        },
        {
            "approved": False,
            "review_score": 2,
            "citation_coverage": 50.0,
            "groundedness_score": 75.0,
            "source_count": 6,
            "duration_s": 60.0,
            "total_tokens": 2000,
        },
    ])
    assert agg["total_runs"] == 2
    assert agg["approval_rate_pct"] == 50.0
    assert agg["avg_review_score"] == 3.5
    assert agg["avg_citation_coverage_pct"] == 75.0
    assert agg["total_tokens"] == 3000
