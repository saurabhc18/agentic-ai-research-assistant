
from research_assistant.utils import (
    build_download_report,
    format_sources,
    citation_coverage,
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
