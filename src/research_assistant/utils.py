
import re


def assign_source_ids(sources: list[dict]) -> list[dict]:
    """
    Assign stable IDs (S1, S2, S3...) to retrieved sources.
    """

    for index, source in enumerate(sources, start=1):
        source["source_id"] = f"S{index}"

    return sources


def _compact_url(url: str, max_len: int = 120) -> str:
    """Shorten overly long tracking URLs in LLM prompts."""

    if len(url) <= max_len:
        return url
    return url[:max_len] + "..."


def format_sources(sources: list[dict]) -> str:
    """
    Format retrieved sources as evidence for the Analyst.
    """

    formatted = []

    for index, source in enumerate(sources, start=1):

        source_id = source.get("source_id", f"S{index}")
        url = _compact_url(source.get("url", "No URL available"))

        formatted.append(
            f"""
[{source_id}]
Title: {source.get('title', 'Unknown title')}
URL: {url}
Evidence: {source.get('content', '')}
"""
        )

    return "\n".join(formatted)


def format_source_references(sources: list[dict]) -> str:
    """
    Format compact source references for the Writer and Reviewer.
    """

    references = []

    for index, source in enumerate(sources, start=1):

        source_id = source.get("source_id", f"S{index}")
        title = source.get("title", "Unknown title")
        url = _compact_url(source.get("url", ""))

        references.append(
            f"[{source_id}] {title} ({url or 'Unavailable'})"
        )

    return "\n".join(references)


def _section_heading_regex(section_num: int, title: str) -> str:
    """Match a Markdown heading with optional section numbering."""

    return (
        rf"^\s*\**\s*#{{1,6}}\s*(?:{section_num}\.\s*)?"
        + re.escape(title)
        + r"\b.*$"
    )


def normalize_citations(text: str) -> str:
    """
    Normalize Unicode citation brackets (e.g. 【S1】 or ［S1］) and
    comma-separated brackets (e.g. [S1, S2]) into standard [S1] markers.
    """

    if not text:
        return text

    normalized = text.replace("【", "[").replace("】", "]")
    normalized = normalized.replace("［", "[").replace("］", "]")

    def _expand_group(match: re.Match) -> str:
        ids = re.findall(r"S\d+", match.group(0))
        return ", ".join(f"[{sid}]" for sid in ids)

    return re.sub(r"\[(?:\s*S\d+\s*,)+\s*S\d+\s*\]", _expand_group, normalized)


def get_report_body(report: str) -> str:
    """
    Remove the bibliography before checking citations.
    """

    cleaned_report = normalize_citations(report)
    sources_heading = re.search(
        rf"(?im){_section_heading_regex(8, 'Sources')}",
        cleaned_report
    )

    if sources_heading:
        return cleaned_report[:sources_heading.start()].strip()

    return cleaned_report.strip()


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


def _source_sort_key(source_id: str) -> tuple[int, str]:

    if source_id.startswith("S") and source_id[1:].isdigit():
        return (0, f"{int(source_id[1:]):06d}")
    return (1, source_id)


def validate_report(
    report: str,
    sources: list[dict],
    min_citation_coverage: float = 0.75,
) -> dict:
    """
    Perform deterministic checks before a report can
    be approved by the Reviewer.

    Checks structure, completeness, valid citation IDs,
    and minimum citation coverage across retrieved sources.
    """

    errors = []

    if not report or not report.strip():

        return {
            "valid": False,
            "errors": ["The generated report is empty."]
        }

    report = normalize_citations(report)

    # Required report sections
    required_sections = [
        (1, "Executive Summary"),
        (2, "Introduction"),
        (3, "Research Questions"),
        (4, "Key Findings"),
        (5, "Detailed Analysis"),
        (6, "Limitations"),
        (7, "Conclusion"),
        (8, "Sources"),
    ]

    section_matches = []

    for section_num, title in required_sections:

        label = f"{section_num}. {title}"
        section_pattern = rf"(?im){_section_heading_regex(section_num, title)}"

        match = re.search(section_pattern, report)

        if not match:

            errors.append(
                f"Missing required section: {label}"
            )

        else:

            section_matches.append((label, match))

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
        r"(?ims)^\s*\**\s*#{1,6}\s*(?:7\.\s*)?Conclusion\b.*?\n"
        r"(.*?)"
        r"(?=^\s*\**\s*#{1,6}\s*(?:8\.\s*)?Sources\b|\Z)",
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
            + ", ".join(sorted(unknown_ids, key=_source_sort_key))
        )

    if cited_ids and valid_source_ids and min_citation_coverage > 0:

        matched_ids = cited_ids & valid_source_ids
        coverage = len(matched_ids) / len(valid_source_ids)

        if coverage < min_citation_coverage:
            uncited_ids = sorted(
                valid_source_ids - matched_ids,
                key=_source_sort_key,
            )
            errors.append(
                f"Citation coverage is too low ({coverage * 100:.0f}%, "
                f"minimum {min_citation_coverage * 100:.0f}%). "
                f"Cite these missing sources in the body: {', '.join(uncited_ids)}."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
    }


GROUNDEDNESS_STOPWORDS = {
    "about", "according", "across", "also", "although", "analysis",
    "based", "because", "been", "being", "between", "both", "could",
    "demonstrates", "details", "discuss", "discusses", "does", "during",
    "each", "effective", "effectively", "emphasize", "emphasizes",
    "ensure", "ensuring", "evidence", "findings", "focus", "focuses",
    "from", "further", "have", "having", "highlight", "highlights",
    "however", "impact", "important", "include", "including", "indicate",
    "indicates", "into", "literature", "many", "more", "most", "must",
    "need", "needs", "note", "notes", "only", "other", "overall",
    "paper", "papers", "potential", "potentially", "present", "provide",
    "provides", "report", "reported", "research", "results", "section",
    "several", "should", "show", "shows", "significant", "significantly",
    "some", "source", "sources", "states", "studies", "study", "such",
    "suggest", "suggests", "that", "their", "them", "there", "these",
    "they", "this", "those", "through", "toward", "towards", "underscore",
    "underscores", "using", "various", "well", "were", "what", "when",
    "where", "which", "while", "with", "within", "would",
}


def evaluate_citation_groundedness(
    report: str,
    sources: list[dict],
) -> dict:
    """
    Verify sentence-level alignment between cited claims and retrieved
    source text, catching invented percentages or unrelated citations.
    """

    if not report or not sources:
        return {
            "score": 0.0,
            "cited_sentences": 0,
            "supported_sentences": 0,
            "ungrounded_claims": [],
        }

    source_lookup: dict[str, str] = {}
    for index, source in enumerate(sources, start=1):
        source_id = source.get("source_id", f"S{index}")
        combined = " ".join([
            source.get("title", ""),
            source.get("content", ""),
            source.get("snippet", ""),
        ]).lower()
        source_lookup[source_id] = combined

    report_body = get_report_body(report)
    sentences = [
        segment.strip()
        for segment in re.split(r"(?<=[.!?])\s+|\n+", report_body)
        if segment.strip()
    ]

    cited_sentences = 0
    supported_sentences = 0
    ungrounded_claims = []

    for sentence in sentences:
        cited_ids = re.findall(r"\[(S\d+)\]", sentence)
        if not cited_ids:
            continue

        # Skip pure reference list lines if any leaked before Sources
        if re.match(r"^\d+\.\s*\[S\d+\]", sentence):
            continue

        cited_sentences += 1
        cited_texts = [
            source_lookup[sid]
            for sid in cited_ids
            if sid in source_lookup
        ]
        if not cited_texts:
            ungrounded_claims.append({
                "sentence": sentence[:180],
                "cited_ids": cited_ids,
                "reason": "Unknown citation ID.",
            })
            continue

        combined_source_text = " ".join(cited_texts)

        # Check explicit percentages cited in the claim
        percentages = re.findall(r"\b\d+(?:\.\d+)?%", sentence)
        missing_pct = [
            pct for pct in percentages
            if pct not in combined_source_text
        ]
        if missing_pct:
            ungrounded_claims.append({
                "sentence": sentence[:180],
                "cited_ids": cited_ids,
                "reason": f"Percentage {', '.join(missing_pct)} not found in {', '.join(cited_ids)}.",
            })
            continue

        claim_text = re.sub(r"\[S\d+\]", " ", sentence).lower()
        tokens = [
            word for word in re.findall(r"[a-z]{4,}", claim_text)
            if word not in GROUNDEDNESS_STOPWORDS
        ]

        if not tokens:
            supported_sentences += 1
            continue

        source_words = set(re.findall(r"[a-z]{4,}", combined_source_text))
        overlap = [tok for tok in tokens if tok in source_words]

        if overlap:
            supported_sentences += 1
        else:
            ungrounded_claims.append({
                "sentence": sentence[:180],
                "cited_ids": cited_ids,
                "reason": f"No key terms matched in {', '.join(cited_ids)}.",
            })

    score = (
        supported_sentences / cited_sentences
        if cited_sentences > 0
        else 0.0
    )

    return {
        "score": score,
        "cited_sentences": cited_sentences,
        "supported_sentences": supported_sentences,
        "ungrounded_claims": ungrounded_claims,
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
    groundedness_percentage: float | None = None,
) -> str:
    """
    Build a complete downloadable research report containing the
    AI-generated body, verified source list, and reviewer results.
    """

    sources = result.get("sources", [])
    normalized_report = normalize_citations(report)
    verified_report = with_verified_sources(
        report=normalized_report,
        sources=sources,
    )

    if groundedness_percentage is None:
        groundedness = evaluate_citation_groundedness(report, sources)
        groundedness_percentage = groundedness["score"] * 100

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
- **Groundedness Score:** {groundedness_percentage:.1f}%
- **Execution Time:** {execution_display}
"""

    return complete_report.strip()
