
import re


def assign_source_ids(sources: list[dict]) -> list[dict]:
    """
    Assign stable IDs (S1, S2, S3...) to retrieved sources.
    """

    for index, source in enumerate(sources, start=1):
        source["source_id"] = f"S{index}"

    return sources


def format_sources(sources: list[dict]) -> str:
    """
    Format retrieved sources as evidence for the Analyst.
    """

    formatted = []

    for index, source in enumerate(sources, start=1):

        source_id = source.get("source_id", f"S{index}")

        formatted.append(
            f"""
[{source_id}]
Title: {source.get('title', 'Unknown title')}
URL: {source.get('url', 'No URL available')}
Evidence: {source.get('content', '')}
"""
        )

    return "\n".join(formatted)


def format_source_references(sources: list[dict]) -> str:
    """
    Format source titles and URLs for the Writer.
    """

    references = []

    for index, source in enumerate(sources, start=1):

        source_id = source.get("source_id", f"S{index}")
        title = source.get("title", "Unknown title")
        url = source.get("url", "")

        references.append(
            f"[{source_id}] {title}\nURL: {url or 'Unavailable'}"
        )

    return "\n\n".join(references)


def get_report_body(report: str) -> str:
    """
    Remove the bibliography before checking citations.
    """

    sources_heading = re.search(
        r"(?im)^\s*\**\s*#{1,6}\s*8\.\s*Sources\b.*$",
        report
    )

    if sources_heading:
        return report[:sources_heading.start()].strip()

    return report.strip()


def citation_coverage(report: str, sources: list[dict]) -> float:
    """
    Calculate the percentage of retrieved sources cited
    in the actual report body.

    Bibliography entries do not count as citations.
    """

    if not sources:
        return 0.0

    report_body = get_report_body(report)

    cited_sources = set()

    for index, source in enumerate(sources, start=1):

        source_id = source.get("source_id", f"S{index}")

        pattern = rf"\[{re.escape(source_id)}\]"

        if re.search(pattern, report_body):
            cited_sources.add(source_id)

    return len(cited_sources) / len(sources)


def validate_report(report: str, sources: list[dict]) -> dict:
    """
    Perform deterministic checks before a report can
    be approved by the Reviewer.

    This does not evaluate factual accuracy.
    It checks report structure and basic completeness.
    """

    errors = []

    if not report or not report.strip():

        return {
            "valid": False,
            "errors": ["The generated report is empty."]
        }

    # Required report sections
    required_sections = [
        "1. Executive Summary",
        "2. Introduction",
        "3. Research Questions",
        "4. Key Findings",
        "5. Detailed Analysis",
        "6. Limitations",
        "7. Conclusion",
        "8. Sources",
    ]

    section_matches = []

    for section in required_sections:

        section_pattern = (
            r"(?im)^\s*\**\s*#{1,6}\s*"
            + re.escape(section)
            + r"\b.*$"
        )

        match = re.search(section_pattern, report)

        if not match:

            errors.append(
                f"Missing required section: {section}"
            )

        else:

            section_matches.append((section, match))

    # Ensure present sections are not empty headings
    ordered_matches = sorted(
        section_matches,
        key=lambda item: item[1].start()
    )

    for index, (section, match) in enumerate(ordered_matches):

        content_start = match.end()

        if index + 1 < len(ordered_matches):
            content_end = ordered_matches[index + 1][1].start()
        else:
            content_end = len(report)

        section_body = report[content_start:content_end].strip()

        min_words = 2 if section.startswith("8.") else 5

        if len(section_body.split()) < min_words:

            errors.append(
                f"Section is empty or too short: {section}"
            )

    # Basic minimum length check
    word_count = len(report.split())

    if word_count < 250:

        errors.append(
            f"The report is too short ({word_count} words). "
            "A complete report should contain at least 250 words."
        )

    # Extract the Conclusion section
    conclusion_match = re.search(
        r"(?ims)^\s*\**\s*#{1,6}\s*7\.\s*Conclusion\b.*?\n"
        r"(.*?)"
        r"(?=^\s*\**\s*#{1,6}\s*8\.\s*Sources\b|\Z)",
        report
    )

    if conclusion_match:

        conclusion = conclusion_match.group(1).strip()

        conclusion_words = len(conclusion.split())

        if conclusion_words < 25:

            errors.append(
                "The Conclusion is too short. "
                "It should provide a meaningful summary."
            )

        # Remove common Markdown closing characters
        ending = conclusion.rstrip()

        while ending and ending[-1] in "*_`\"' ":
            ending = ending[:-1]

        # Check whether the final sentence is complete
        if not ending or ending[-1] not in ".!?":

            errors.append(
                "The Conclusion appears incomplete or ends "
                "without proper sentence punctuation."
            )

    # Verify that the report body contains actual citations
    report_body = get_report_body(report)

    valid_source_ids = {
        source.get("source_id", f"S{index}")
        for index, source in enumerate(sources, start=1)
    }

    cited_ids = set(
        re.findall(r"\[(S\d+)\]", report_body)
    )

    if not cited_ids:

        errors.append(
            "The report does not contain any source citations."
        )

    unknown_ids = cited_ids - valid_source_ids

    if unknown_ids:

        errors.append(
            "The report contains unknown citation IDs: "
            + ", ".join(sorted(unknown_ids))
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
    }


def format_bibliography(sources: list[dict]) -> str:
    """
    Format retrieved source records into a numbered Markdown bibliography.
    """

    source_entries = []

    for index, source in enumerate(sources, start=1):

        title = source.get("title", "Unknown title")
        url = source.get("url", "")

        if url.startswith(("http://", "https://")):
            source_entries.append(
                f"{index}. [S{index}] [{title}]({url})"
            )
        else:
            source_entries.append(
                f"{index}. [S{index}] {title}\n"
                f"   URL: {url or 'Unavailable'}"
            )

    if source_entries:
        return "\n\n".join(source_entries)

    return "No sources were retrieved."


def with_verified_sources(report: str, sources: list[dict]) -> str:
    """
    Replace any AI-generated Sources section with the complete
    verified bibliography built from retrieved source records.
    """

    report_body = get_report_body(report)
    source_section = format_bibliography(sources)

    return f"{report_body}\n\n---\n\n# 8. Sources\n\n{source_section}".strip()


def build_download_report(
    report: str,
    result: dict,
    coverage_percentage: float,
    execution_display: str,
) -> str:
    """
    Build a complete downloadable research report containing the
    AI-generated body, verified source list, and reviewer results.
    """

    verified_report = with_verified_sources(
        report=report,
        sources=result.get("sources", []),
    )

    if result.get("approved", False):
        review_status = "Approved"
    else:
        review_status = "Not approved - revision limit reached"

    complete_report = f"""
{verified_report}

---

# 9. Review Results

- **Reviewer Status:** {review_status}
- **Quality Score:** {result.get('review_score', 0)}/5
- **Citation Coverage:** {coverage_percentage:.1f}%
- **Execution Time:** {execution_display}
"""

    return complete_report.strip()
