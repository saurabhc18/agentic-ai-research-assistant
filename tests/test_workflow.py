
from unittest.mock import MagicMock, patch

import pytest

from research_assistant import agents, graph
from research_assistant.agents import ReviewResult, ResearchPlan


def test_simplify_search_query_strips_punctuation_and_stopwords():

    simplified = agents.simplify_search_query(
        "Generative AI and software security: A review of the literature"
    )

    assert simplified == "Generative AI software security"


def test_researcher_agent_skips_invalid_urls_and_uses_fallback():

    mock_ddgs = MagicMock()

    def fake_text(query, max_results=8):
        if "review of the literature" in query:
            raise RuntimeError("No results found.")
        if query == "Generative AI software security":
            return [
                {
                    "title": "Security Risks",
                    "href": "https://example.com/security",
                    "body": "Security risks of generated code.",
                }
            ]
        return [
            {
                "title": "Redirect 1",
                "href": "/go/v1/abc",
                "body": "Redirect",
            },
            {
                "title": "Redirect 2",
                "href": "/go/v1/def",
                "body": "Redirect",
            },
            {
                "title": "Valid Productivity Study",
                "href": "https://example.com/productivity",
                "body": "Productivity gains in software engineering.",
            },
        ]

    mock_ddgs.text.side_effect = fake_text

    with patch.object(agents, "DDGS", return_value=mock_ddgs):
        sources = agents.researcher_agent([
            "Impact of generative AI on productivity",
            "Generative AI and software security: A review of the literature",
        ])

    urls = [item["url"] for item in sources]
    assert urls == [
        "https://example.com/productivity",
        "https://example.com/security",
    ]
    assert mock_ddgs.text.call_args_list[0].kwargs["max_results"] == 8


def test_researcher_agent_deduplicates_across_queries_before_capping():

    mock_ddgs = MagicMock()
    mock_ddgs.text.side_effect = [
        [
            {"title": "Shared", "href": "https://example.com/shared", "body": "a"},
            {"title": "First", "href": "https://example.com/first", "body": "b"},
        ],
        [
            {"title": "Shared", "href": "https://example.com/shared", "body": "a"},
            {"title": "Second", "href": "https://example.com/second", "body": "c"},
            {"title": "Third", "href": "https://example.com/third", "body": "d"},
        ],
    ]

    with patch.object(agents, "DDGS", return_value=mock_ddgs):
        sources = agents.researcher_agent(
            ["query one", "query two"],
            max_valid_per_query=2,
        )

    assert [s["url"] for s in sources] == [
        "https://example.com/shared",
        "https://example.com/first",
        "https://example.com/second",
        "https://example.com/third",
    ]


def test_researcher_agent_raises_when_no_valid_urls():

    mock_ddgs = MagicMock()
    mock_ddgs.text.return_value = [
        {"title": "Bad", "href": "/go/v1/xyz", "body": "bad"}
    ]

    with patch.object(agents, "DDGS", return_value=mock_ddgs):
        with pytest.raises(RuntimeError, match="No valid public source URLs"):
            agents.researcher_agent(["query one"])


def test_revision_routes_directly_to_writer_and_preserves_findings():

    complete_body = """
# 1. Executive Summary
Generative AI boosts developer throughput on routine coding and documentation tasks [S1], while requiring strong engineering oversight and verification practices across teams.

# 2. Introduction
Engineering teams increasingly adopt generative AI coding tools in modern software development lifecycles [S1]. Evaluating their combined impact on productivity, developer skills, security, and ethics helps organizations establish reliable engineering standards.

# 3. Research Questions
1. How does generative AI affect software engineering productivity?
2. What skills do developers need to utilize generative AI?
3. How does generative AI affect software project security?
4. What ethical risks arise in software engineering?

# 4. Key Findings
- Boilerplate coding and documentation tasks speed up significantly when assisted by generative AI tools [S1].
- Teams still require human code review, testing discipline, and security checks before deploying generated code [S1].

# 5. Detailed Analysis
Generative AI helps automate repetitive tasks, unit test scaffolding, and documentation across software workflows [S1], freeing developers for system design and architectural planning. However, relying on unverified outputs creates long-term maintenance, compliance, and security risks, meaning developers need stronger code review, testing, and verification skills [S1].

# 6. Limitations
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries [S1].

# 7. Conclusion
Generative AI shows substantial promise for software engineering workflows, provided teams enforce strict human code review, invest in developer verification skills, and validate all generated outputs before production deployment.

# 8. Sources
1. [S1] [Study](https://example.com/study)
""".strip()

    uncited_draft = complete_body.replace("[S1]", "")

    mock_analyst = MagicMock(return_value="Analyzed finding [S1].")
    mock_writer = MagicMock(side_effect=[uncited_draft, complete_body])
    mock_reviewer = MagicMock(
        return_value=ReviewResult(
            approved=True,
            score=4,
            feedback="Good revised report.",
        )
    )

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
            return_value=[
                {
                    "title": "Study",
                    "url": "https://example.com/study",
                    "content": "Evidence snippet.",
                }
            ],
        ),
        patch.object(graph, "analyst_agent", mock_analyst),
        patch.object(graph, "writer_agent", mock_writer),
        patch.object(graph, "reviewer_agent", mock_reviewer),
    ):
        result = graph.run_research("Generative AI in software engineering")

    # Analyst runs once; revision goes straight to writer with previous draft.
    assert mock_analyst.call_count == 1
    assert mock_writer.call_count == 2
    second_writer_kwargs = mock_writer.call_args_list[1].kwargs
    assert second_writer_kwargs["previous_report"] == uncited_draft
    assert "does not contain any source citations" in second_writer_kwargs["feedback"]
    assert result["approved"] is True
    assert result["review_score"] == 4
    assert result["retry_count"] == 1
