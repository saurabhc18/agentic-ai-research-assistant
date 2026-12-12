
from research_assistant.utils import (
    build_download_report,
    evaluate_citation_groundedness,
    format_source_references,
    format_sources,
    citation_coverage,
    normalize_citations,
    validate_report,
    with_verified_sources,
)


VALID_REPORT = """
# 1. Executive Summary
Generative AI improves coding speed for boilerplate and documentation tasks across software engineering teams [S1], while introducing code review, verification, and security governance responsibilities that must be managed carefully [S2].

# 2. Introduction
Software engineering organizations increasingly integrate generative AI coding assistants into daily development workflows to accelerate delivery and reduce repetitive work [S1]. Understanding how these tools influence productivity, required developer skills, software security, and ethical risk is essential for sustainable engineering adoption across teams [S2].

# 3. Research Questions
1. How does generative AI affect software engineering productivity?
2. What skills do developers need to work effectively with generative AI?
3. How does generative AI impact the security posture of software projects?
4. What ethical considerations and risks arise in software engineering?

# 4. Key Findings
- Boilerplate code and documentation generation accelerate delivery on routine development tasks [S1].
- Developers must build prompt design, critical code review, and security verification skills [S2].
- Unreviewed AI-generated code can introduce subtle defects and security vulnerabilities into production systems [S2].

# 5. Detailed Analysis
#### Productivity and Workflows
Generative AI streamlines routine coding, test scaffolding, and technical documentation [S1], allowing engineers to spend more time on architecture and complex problem solving.

#### Developer Skills, Security, and Ethics
Effective adoption requires developers to verify generated logic, recognize security pitfalls, and mitigate risks from harmful or misleading model outputs [S2]. Teams must combine automation with structured peer review and clear governance policies [S2].

# 6. Limitations
Available evidence relies on limited literature and early case studies and does not capture every industry context or long-term organizational effect equally [S2].

# 7. Conclusion
Generative AI offers measurable software engineering productivity benefits when paired with rigorous human code review, continuous developer skill growth, and explicit security and ethical governance across software projects and delivery teams.

# 8. Sources
1. [S1] [Source One](https://example.com/one)
2. [S2] [Source Two](https://example.com/two)
""".strip()


def test_format_sources():

    sources = [
        {
            "title": "AI Research",
            "url": "https://example.com/ai",
            "content": "AI improves productivity."
        }
    ]

    result = format_sources(sources)

    assert "[S1]" in result
    assert "AI Research" in result
    assert "https://example.com/ai" in result


def test_citation_coverage():

    sources = [
        {"title": "A", "url": "a", "content": "x"},
        {"title": "B", "url": "b", "content": "y"},
        {"title": "C", "url": "c", "content": "z"},
    ]

    report = "Finding one [S1]. Finding two [S2]."

    coverage = citation_coverage(report, sources)

    assert coverage == 2 / 3


def test_empty_sources():

    assert citation_coverage("Some report", []) == 0.0


def test_validate_report_passes_for_complete_report():

    sources = [
        {"source_id": "S1", "title": "One", "url": "https://example.com/one"},
        {"source_id": "S2", "title": "Two", "url": "https://example.com/two"},
    ]

    result = validate_report(VALID_REPORT, sources)

    assert result["valid"] is True
    assert result["errors"] == []


def test_validate_report_catches_empty_section():

    sources = [
        {"source_id": "S1", "title": "One", "url": "https://example.com/one"},
        {"source_id": "S2", "title": "Two", "url": "https://example.com/two"},
    ]

    report_with_empty_limitations = VALID_REPORT.replace(
        "Available evidence relies on limited literature and early case studies and does not capture every industry context or long-term organizational effect equally [S2].",
        "TBD"
    )

    result = validate_report(report_with_empty_limitations, sources)

    assert result["valid"] is False
    assert any("6. Limitations" in err for err in result["errors"])


def test_validate_report_catches_missing_citations():

    sources = [
        {"source_id": "S1", "title": "One", "url": "https://example.com/one"},
    ]

    uncited = VALID_REPORT.replace("[S1]", "").replace("[S2]", "")

    result = validate_report(uncited, sources)

    assert result["valid"] is False
    assert any("does not contain any source citations" in err for err in result["errors"])


def test_build_download_report_replaces_sources_without_duplicate_section():

    downloaded = build_download_report(
        report=VALID_REPORT,
        result={
            "approved": True,
            "review_score": 4,
            "sources": [
                {"title": "Verified One", "url": "https://example.com/v1"},
            ],
        },
        coverage_percentage=100.0,
        execution_display="1m 10s",
    )

    assert downloaded.count("# 8. Sources") == 1
    assert "# 10. Research Sources" not in downloaded
    assert "[Verified One](https://example.com/v1)" in downloaded
    assert "- **Reviewer Status:** Approved" in downloaded
    assert "- **Quality Score:** 4/5" in downloaded


def test_with_verified_sources_replaces_truncated_bibliography():

    truncated = VALID_REPORT.rsplit("2. [S2]", 1)[0] + "2. [S2] [Source Two](https://exam"

    repaired = with_verified_sources(
        truncated,
        [
            {"title": "Source One", "url": "https://example.com/one"},
            {"title": "Source Two", "url": "https://example.com/two"},
        ],
    )

    assert "https://exam\n" not in repaired
    assert "[Source Two](https://example.com/two)" in repaired
    assert repaired.count("# 8. Sources") == 1


def test_validate_report_accepts_unnumbered_markdown_headings():

    unnumbered = (
        VALID_REPORT
        .replace("# 1. Executive Summary", "### Executive Summary")
        .replace("# 2. Introduction", "### Introduction")
        .replace("# 3. Research Questions", "### Research Questions")
        .replace("# 4. Key Findings", "### Key Findings")
        .replace("# 5. Detailed Analysis", "### Detailed Analysis")
        .replace("# 6. Limitations", "### Limitations")
        .replace("# 7. Conclusion", "### Conclusion")
        .replace("# 8. Sources", "### Sources")
    )

    sources = [
        {"source_id": "S1", "title": "One", "url": "https://example.com/one"},
        {"source_id": "S2", "title": "Two", "url": "https://example.com/two"},
    ]

    result = validate_report(unnumbered, sources)
    assert result["valid"] is True
    assert result["errors"] == []

    body = with_verified_sources(unnumbered, sources)
    assert body.count("# 8. Sources") == 1
    assert "### Sources" not in body


def test_validate_report_rejects_low_citation_coverage_and_lists_missing_ids():

    sources = [
        {"source_id": "S1", "title": "One", "url": "https://example.com/1"},
        {"source_id": "S2", "title": "Two", "url": "https://example.com/2"},
        {"source_id": "S3", "title": "Three", "url": "https://example.com/3"},
        {"source_id": "S4", "title": "Four", "url": "https://example.com/4"},
    ]

    only_s1_report = VALID_REPORT.replace("[S2]", "[S1]")
    result = validate_report(only_s1_report, sources)

    assert result["valid"] is False
    assert any("S2, S3, S4" in err for err in result["errors"])


def test_evaluate_citation_groundedness_flags_invented_percentage_and_mismatch():

    sources = [
        {
            "source_id": "S1",
            "title": "AI Testing Productivity",
            "content": "Automated regression testing improved throughput by 24% across pilot teams.",
        },
        {
            "source_id": "S2",
            "title": "Security Governance",
            "content": "Static analysis and secret scanning prevent leaked credentials.",
        },
    ]

    grounded_report = (
        "# 1. Executive Summary\n"
        "Automated regression testing improved throughput by 24% across pilot teams [S1]. "
        "Static analysis and secret scanning help prevent leaked credentials [S2].\n"
        "# 8. Sources\n1. [S1] AI Testing Productivity"
    )
    ok_res = evaluate_citation_groundedness(grounded_report, sources)
    assert ok_res["score"] == 1.0
    assert ok_res["ungrounded_claims"] == []

    hallucinated_report = (
        "# 1. Executive Summary\n"
        "Automated testing improved velocity by 79% in enterprise teams [S1]. "
        "Quantum blockchain compilers eliminate latency [S2].\n"
        "# 8. Sources\n1. [S1] AI Testing Productivity"
    )
    bad_res = evaluate_citation_groundedness(hallucinated_report, sources)
    assert bad_res["score"] == 0.0
    assert len(bad_res["ungrounded_claims"]) == 2
    assert "79%" in bad_res["ungrounded_claims"][0]["reason"]


def test_normalize_citations_handles_unicode_and_grouped_brackets():

    raw = "RAG improves accuracy 【S1】【S2】 and lowers cost ［S3, S4］."
    normalized = normalize_citations(raw)
    assert normalized == "RAG improves accuracy [S1][S2] and lowers cost [S3], [S4]."

    sources = [
        {"source_id": "S1", "title": "RAG", "content": "RAG improves accuracy."},
        {"source_id": "S2", "title": "Enterprise", "content": "Accuracy in enterprise."},
        {"source_id": "S3", "title": "Cost", "content": "Lowers cost."},
        {"source_id": "S4", "title": "TCO", "content": "Cost savings."},
    ]
    assert citation_coverage(raw, sources) == 1.0
    assert evaluate_citation_groundedness(raw, sources)["score"] == 1.0

    unicode_report = VALID_REPORT.replace("[S1]", "【S1】").replace("[S2]", "【S2】")
    assert validate_report(unicode_report, sources[:2])["valid"] is True


def test_format_source_references_compacts_overlong_urls():

    long_url = "https://example.com/article?" + ("a=1&" * 60)
    refs = format_source_references([
        {"source_id": "S1", "title": "Long URL Article", "url": long_url}
    ])

    assert "[S1] Long URL Article" in refs
    assert "..." in refs
    assert len(refs) < 200
