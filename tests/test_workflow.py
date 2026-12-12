
from unittest.mock import MagicMock, patch

import pytest

from research_assistant import agents, graph
from research_assistant.agents import AnalysisResult, ReviewResult, ResearchPlan


def test_simplify_search_query_strips_punctuation_and_stopwords():

    simplified = agents.simplify_search_query(
        "Generative AI and software security: A review of the literature"
    )

    assert simplified == "Generative AI software security"


def test_is_valid_public_url_rejects_ad_and_relative_urls():

    assert agents.is_valid_public_url("https://example.com/article") is True
    assert agents.is_valid_public_url("/go/v1/abc") is False
    assert agents.is_valid_public_url("https://www.bing.com/aclick?ld=xyz") is False
    assert agents.is_valid_public_url("https://duckduckgo.com/y.js?ad=1") is False


def test_researcher_agent_skips_invalid_urls_and_uses_fallback():

    mock_ddgs = MagicMock()

    def fake_text(query, max_results=8, backend="auto"):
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
        sources = agents.researcher_agent(
            [
                "Impact of generative AI on productivity",
                "Generative AI and software security: A review of the literature",
            ],
            extract_content=False,
        )

    urls = [item["url"] for item in sources]
    assert urls == [
        "https://example.com/productivity",
        "https://example.com/security",
    ]
    first_call_kwargs = mock_ddgs.text.call_args_list[0].kwargs
    assert first_call_kwargs["max_results"] == 15
    assert "startpage" not in first_call_kwargs["backend"]


def test_researcher_agent_falls_back_to_next_backend_when_only_redirects():

    mock_ddgs = MagicMock()

    def fake_text(query, max_results=8, backend="auto"):
        if backend == agents.SEARCH_BACKENDS[0]:
            return [
                {"title": "Redirect", "href": "/go/v1/xyz", "body": "redirect"}
            ]
        return [
            {
                "title": "Direct Public Article",
                "href": "https://example.com/direct",
                "body": "Valid public article.",
            }
        ]

    mock_ddgs.text.side_effect = fake_text

    with patch.object(agents, "DDGS", return_value=mock_ddgs):
        sources = agents.researcher_agent(
            ["Generative AI software testing"],
            extract_content=False,
        )

    assert [item["url"] for item in sources] == ["https://example.com/direct"]
    called_backends = [call.kwargs["backend"] for call in mock_ddgs.text.call_args_list]
    assert called_backends == [agents.SEARCH_BACKENDS[0], agents.SEARCH_BACKENDS[1]]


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
            extract_content=False,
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

    with (
        patch.object(agents, "DDGS", return_value=mock_ddgs),
        patch.object(agents, "_search_public_api_fallbacks", return_value=[]),
    ):
        with pytest.raises(RuntimeError, match="No valid public source URLs"):
            agents.researcher_agent(["query one"], extract_content=False)


def test_researcher_agent_falls_back_to_openalex_and_wikipedia_when_ddgs_fails():

    mock_ddgs = MagicMock()
    mock_ddgs.text.side_effect = RuntimeError("No results found.")

    def fake_get(url, params=None):
        resp = MagicMock()
        resp.status_code = 200
        if "api.openalex.org" in url:
            resp.json.return_value = {
                "results": [
                    {
                        "title": "Empirical Study of GenAI Testing",
                        "primary_location": {
                            "landing_page_url": "https://example.com/openalex-paper"
                        },
                        "abstract_inverted_index": {
                            "Generative": [0],
                            "AI": [1],
                            "improves": [2],
                            "testing.": [3],
                        },
                    }
                ]
            }
            return resp
        if "export.arxiv.org" in url:
            resp.text = (
                "<feed xmlns='http://www.w3.org/2005/Atom'>"
                "<entry>"
                "<title>GenAI Testing Survey</title>"
                "<id>https://arxiv.org/abs/2501.00001</id>"
                "<summary>Survey of generative AI in software testing.</summary>"
                "</entry>"
                "</feed>"
            )
            return resp
        resp.json.return_value = {
            "query": {
                "search": [
                    {
                        "title": "Software testing",
                        "snippet": "<span>Software testing</span> verifies code quality.",
                    }
                ]
            }
        }
        return resp

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.get.side_effect = fake_get

    with (
        patch.object(agents, "DDGS", return_value=mock_ddgs),
        patch.object(agents.httpx, "Client", return_value=mock_client),
    ):
        sources = agents.researcher_agent(
            ["Generative AI software testing"],
            extract_content=False,
        )

    assert len(sources) == 2
    assert sources[0]["url"] == "https://example.com/openalex-paper"
    assert "Generative AI improves testing." in sources[0]["content"]
    assert sources[1]["url"] == "https://arxiv.org/abs/2501.00001"
    assert "Survey of generative AI in software testing." in sources[1]["content"]


def test_researcher_agent_enriches_sources_when_extract_content_enabled():

    mock_ddgs = MagicMock()
    mock_ddgs.text.return_value = [
        {
            "title": "Empirical AI Study",
            "href": "https://example.com/study",
            "body": "Short snippet.",
        }
    ]

    with (
        patch.object(agents, "DDGS", return_value=mock_ddgs),
        patch.object(
            agents,
            "enrich_sources_with_content",
            return_value=[
                {
                    "title": "Empirical AI Study",
                    "url": "https://example.com/study",
                    "content": "Extracted full article body.",
                    "query": "ai productivity",
                    "extraction_status": "extracted",
                }
            ],
        ) as mock_enrich,
    ):
        sources = agents.researcher_agent(["ai productivity"])

    mock_enrich.assert_called_once()
    assert sources[0]["extraction_status"] == "extracted"
    assert sources[0]["content"] == "Extracted full article body."


def test_planner_and_researcher_cap_queries_and_sources():

    oversized_plan = ResearchPlan(
        questions=[f"Q{i}" for i in range(1, 9)],
        search_queries=[f"query {i}" for i in range(1, 9)],
    )
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = oversized_plan
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    with patch.object(agents, "llm", mock_llm):
        plan = agents.planner_agent("Generative AI")

    assert len(plan.questions) == 4
    assert len(plan.search_queries) == 4

    mock_ddgs = MagicMock()
    mock_ddgs.text.side_effect = [
        [
            {
                "title": "A" * 150,
                "href": f"https://example.com/{idx}-a",
                "body": "Body a",
            },
            {
                "title": "Valid Title",
                "href": f"https://example.com/{idx}-b",
                "body": "Body b",
            },
        ]
        for idx in range(8)
    ]

    with patch.object(agents, "DDGS", return_value=mock_ddgs):
        sources = agents.researcher_agent(
            [f"query {i}" for i in range(8)],
            extract_content=False,
        )

    assert len(sources) == 8
    assert mock_ddgs.text.call_count == 4
    assert len(sources[0]["title"]) == 100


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
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries and global regions [S1].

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


def test_stream_research_emits_step_events():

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
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries and global regions [S1].

# 7. Conclusion
Generative AI shows substantial promise for software engineering workflows, provided teams enforce strict human code review, invest in developer verification skills, and validate all generated outputs before production deployment.

# 8. Sources
1. [S1] [Study](https://example.com/study)
""".strip()

    events = []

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
        patch.object(graph, "analyst_agent", return_value="Analyzed finding [S1]."),
        patch.object(graph, "writer_agent", return_value=complete_body),
        patch.object(
            graph,
            "reviewer_agent",
            return_value=ReviewResult(
                approved=True,
                score=4,
                feedback="Strong report.",
            ),
        ),
    ):
        result = graph.stream_research(
            "Generative AI in software engineering",
            on_step=events.append,
        )

    assert [event["node"] for event in events] == [
        "planner",
        "researcher",
        "analyst",
        "writer",
        "reviewer",
    ]
    assert [event["next_node"] for event in events] == [
        "researcher",
        "analyst",
        "writer",
        "reviewer",
        None,
    ]
    assert result["step_events"] == events
    assert result["approved"] is True
    assert result["review_score"] == 4


def test_adaptive_research_triggers_on_evidence_gap_and_reanalyzes():

    report_with_two_sources = """
# 1. Executive Summary
Generative AI boosts testing throughput on routine tasks [S1], while security validation remains essential [S2].

# 2. Introduction
Engineering teams increasingly adopt generative AI coding tools in modern software development lifecycles [S1]. Evaluating productivity, developer skills, security, and ethics helps organizations establish reliable engineering standards [S2].

# 3. Research Questions
1. How does generative AI affect software engineering productivity?
2. What skills do developers need to utilize generative AI?
3. How does generative AI affect software project security?
4. What ethical risks arise in software engineering?

# 4. Key Findings
- Boilerplate coding and documentation tasks speed up significantly when assisted by generative AI tools [S1].
- Static analysis and review mitigate security vulnerabilities in generated code [S2].

# 5. Detailed Analysis
Generative AI helps automate repetitive tasks, unit test scaffolding, and documentation across software workflows [S1], freeing developers for system design, architectural planning, and cross-team coordination. However, relying on unverified outputs creates security vulnerabilities, dependency risks, and compliance gaps that require automated static analysis and rigorous peer review [S2].

# 6. Limitations
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries and global regions [S1].

# 7. Conclusion
Generative AI shows substantial promise for software engineering workflows, provided teams enforce strict human code review, invest in developer verification skills, and validate all generated outputs before production deployment.

# 8. Sources
1. [S1] [Study](https://example.com/study)
2. [S2] [Security](https://example.com/security)
""".strip()

    mock_analyst = MagicMock(
        side_effect=[
            AnalysisResult(
                analysis="Initial productivity analysis [S1].",
                evidence_gaps=["Security evidence missing"],
                follow_up_query="generative AI software security",
            ),
            AnalysisResult(
                analysis="Complete synthesis [S1] [S2].",
                evidence_gaps=[],
                follow_up_query="",
            ),
        ]
    )
    mock_adaptive = MagicMock(
        return_value=[
            {
                "title": "Security",
                "url": "https://example.com/security",
                "content": "Static analysis mitigates security vulnerabilities in generated code.",
                "query": "generative AI software security",
            }
        ]
    )

    events = []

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
                    "content": "Generative AI boosts testing throughput and documentation across engineering teams in limited peer-reviewed studies.",
                }
            ],
        ),
        patch.object(graph, "analyst_agent", mock_analyst),
        patch.object(graph, "adaptive_research_agent", mock_adaptive),
        patch.object(graph, "writer_agent", return_value=report_with_two_sources),
        patch.object(
            graph,
            "reviewer_agent",
            return_value=ReviewResult(
                approved=True,
                score=4,
                feedback="Well grounded across both sources.",
            ),
        ),
    ):
        result = graph.stream_research(
            "Generative AI in software engineering",
            on_step=events.append,
        )

    assert [event["node"] for event in events] == [
        "planner",
        "researcher",
        "analyst",
        "adaptive_researcher",
        "analyst",
        "writer",
        "reviewer",
    ]
    assert mock_analyst.call_count == 2
    assert mock_adaptive.call_count == 1
    assert [s["source_id"] for s in result["sources"]] == ["S1", "S2"]
    assert result["groundedness_score"] == 1.0
    assert result["approved"] is True


def test_adaptive_research_skips_reanalysis_when_no_new_sources_found():

    report_one_source = """
# 1. Executive Summary
Generative AI boosts testing throughput on routine tasks [S1], while requiring strong engineering oversight and verification practices across teams.

# 2. Introduction
Engineering teams increasingly adopt generative AI coding tools in modern software development lifecycles [S1]. Evaluating productivity, developer skills, security, and ethics helps organizations establish reliable engineering standards.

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
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries and global regions [S1].

# 7. Conclusion
Generative AI shows substantial promise for software engineering workflows, provided teams enforce strict human code review, invest in developer verification skills, and validate all generated outputs before production deployment.

# 8. Sources
1. [S1] [Study](https://example.com/study)
""".strip()

    mock_analyst = MagicMock(
        return_value=AnalysisResult(
            analysis="Initial analysis [S1].",
            evidence_gaps=["Security gap"],
            follow_up_query="generative AI security",
        )
    )
    mock_adaptive = MagicMock(return_value=[])
    events = []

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
                    "content": "Generative AI boosts testing throughput and documentation across engineering teams in limited peer-reviewed studies.",
                }
            ],
        ),
        patch.object(graph, "analyst_agent", mock_analyst),
        patch.object(graph, "adaptive_research_agent", mock_adaptive),
        patch.object(graph, "writer_agent", return_value=report_one_source),
        patch.object(
            graph,
            "reviewer_agent",
            return_value=ReviewResult(
                approved=True,
                score=3,
                feedback="Acceptable.",
            ),
        ),
    ):
        result = graph.stream_research(
            "Generative AI in software engineering",
            on_step=events.append,
        )

    assert [event["node"] for event in events] == [
        "planner",
        "researcher",
        "analyst",
        "adaptive_researcher",
        "writer",
        "reviewer",
    ]
    assert mock_analyst.call_count == 1
    assert result["approved"] is True


def test_stream_research_collects_telemetry_and_scrubs_api_key():

    complete_body = """
# 1. Executive Summary
Generative AI boosts developer throughput on routine coding and documentation tasks [S1], while requiring strong engineering oversight and verification practices across teams.

# 2. Introduction
Engineering teams increasingly adopt generative AI coding tools in modern software development lifecycles [S1]. Evaluating productivity, developer skills, security, and ethics helps organizations establish reliable engineering standards.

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
Only limited peer-reviewed studies are represented in this dataset, so findings do not capture every engineering domain, team structure, regulatory constraint, or long-term enterprise maintenance environment equally across industries and global regions [S1].

# 7. Conclusion
Generative AI shows substantial promise for software engineering workflows, provided teams enforce strict human code review, invest in developer verification skills, and validate all generated outputs before production deployment.

# 8. Sources
1. [S1] [Study](https://example.com/study)
""".strip()

    def fake_planner(topic, llm_client=None, usage_sink=None):
        if usage_sink is not None:
            usage_sink.update({"input_tokens": 100, "output_tokens": 40, "total_tokens": 140})
        return ResearchPlan(
            questions=["Q1", "Q2", "Q3", "Q4"],
            search_queries=["q1", "q2", "q3", "q4"],
        )

    def fake_writer(**kwargs):
        sink = kwargs.get("usage_sink")
        if sink is not None:
            sink.update({"input_tokens": 300, "output_tokens": 200, "total_tokens": 500})
        return complete_body

    fake_fast = MagicMock()
    fake_writer_client = MagicMock()

    with (
        patch.object(graph, "_resolve_run_llms", return_value=(fake_fast, fake_writer_client)),
        patch.object(graph, "planner_agent", side_effect=fake_planner),
        patch.object(
            graph,
            "researcher_agent",
            return_value=[
                {
                    "title": "Study",
                    "url": "https://example.com/study",
                    "content": "Generative AI boosts developer throughput and documentation.",
                }
            ],
        ),
        patch.object(graph, "analyst_agent", return_value="Synthesis [S1]."),
        patch.object(graph, "writer_agent", side_effect=fake_writer),
        patch.object(
            graph,
            "reviewer_agent",
            return_value=ReviewResult(approved=True, score=4, feedback="Good."),
        ),
    ):
        result = graph.stream_research(
            "Generative AI",
            llm_config={"provider": "groq", "model": "llama-3.3-70b-versatile", "api_key": "secret-key"},
        )

    assert "api_key" not in result["llm_config"]
    summary = graph.summarize_telemetry(result)
    assert summary["provider"] == "groq"
    assert summary["total_input_tokens"] == 400
    assert summary["total_output_tokens"] == 240
    assert summary["total_tokens"] == 640
