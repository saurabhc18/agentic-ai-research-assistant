import time
from typing import Callable, TypedDict

from langgraph.graph import StateGraph, START, END

from research_assistant.agents import (
    AnalysisResult,
    adaptive_research_agent,
    planner_agent,
    researcher_agent,
    analyst_agent,
    writer_agent,
    reviewer_agent,
)

from research_assistant.utils import (
    assign_source_ids,
    citation_coverage,
    evaluate_citation_groundedness,
    validate_report,
)


# ---------------------------------
# RESEARCH STATE
# ---------------------------------

class ResearchState(TypedDict):

    topic: str

    questions: list[str]
    queries: list[str]

    sources: list[dict]

    findings: str
    evidence_gaps: list[str]
    follow_up_query: str
    research_retries: int
    new_sources_added: bool
    report: str

    approved: bool
    review_score: int
    review_feedback: str

    retry_count: int

    validation_errors: list[str]
    groundedness_score: float
    ungrounded_claims: list[dict]
    step_events: list[dict]


# ---------------------------------
# NODE 1: PLANNER
# ---------------------------------

def planner_node(state: ResearchState):

    start = time.perf_counter()

    print("[Planner] Started...", flush=True)

    plan = planner_agent(state["topic"])

    print(
        f"[Planner] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    return {
        "questions": plan.questions,
        "queries": plan.search_queries,
    }


# ---------------------------------
# NODE 2: RESEARCHER
# ---------------------------------

def researcher_node(state: ResearchState):

    start = time.perf_counter()

    print("[Researcher] Started web searches...", flush=True)

    sources = researcher_agent(state["queries"])

    # Assign stable source IDs once
    sources = assign_source_ids(sources)

    print(
        f"[Researcher] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    return {
        "sources": sources,
    }


# ---------------------------------
# NODE 3: ANALYST
# ---------------------------------

def analyst_node(state: ResearchState):

    start = time.perf_counter()

    print("[Analyst] Started analyzing evidence...", flush=True)

    result = analyst_agent(
        topic=state["topic"],
        questions=state["questions"],
        sources=state["sources"],
        feedback=state.get("review_feedback", ""),
    )

    if isinstance(result, AnalysisResult):
        findings = result.analysis
        evidence_gaps = result.evidence_gaps
        follow_up_query = result.follow_up_query
    elif isinstance(result, dict):
        findings = result.get("analysis", "")
        evidence_gaps = result.get("evidence_gaps", [])
        follow_up_query = result.get("follow_up_query", "")
    else:
        findings = str(result)
        evidence_gaps = []
        follow_up_query = ""

    print(
        f"[Analyst] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    return {
        "findings": findings,
        "evidence_gaps": evidence_gaps,
        "follow_up_query": follow_up_query,
    }


def adaptive_researcher_node(state: ResearchState):

    start = time.perf_counter()

    follow_up_query = state.get("follow_up_query", "").strip()
    existing_sources = list(state.get("sources", []))

    new_sources = adaptive_research_agent(
        follow_up_query=follow_up_query,
        existing_sources=existing_sources,
    )

    merged_sources = assign_source_ids(existing_sources + new_sources)

    print(
        f"[Adaptive Researcher] Added {len(new_sources)} new source(s) in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True,
    )

    return {
        "sources": merged_sources,
        "follow_up_query": "",
        "research_retries": state.get("research_retries", 0) + 1,
        "new_sources_added": len(new_sources) > 0,
    }


# ---------------------------------
# NODE 4: WRITER
# ---------------------------------

def writer_node(state: ResearchState):

    start = time.perf_counter()

    print("[Writer] Started generating research report...", flush=True)

    report = writer_agent(
        topic=state["topic"],
        analysis=state["findings"],
        questions=state["questions"],
        sources=state["sources"],
        feedback=state.get("review_feedback", ""),
        previous_report=state.get("report", ""),
    )

    print(
        f"[Writer] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    print(
        f"[Writer] Report characters: {len(report)}",
        flush=True
    )

    return {
        "report": report,
    }


# ---------------------------------
# NODE 5: QUALITY REVIEW
# ---------------------------------

def reviewer_node(state: ResearchState):

    start = time.perf_counter()

    print("[Reviewer] Started reviewing report...", flush=True)

    report = state["report"]
    sources = state["sources"]

    groundedness = evaluate_citation_groundedness(
        report=report,
        sources=sources,
    )
    coverage = citation_coverage(
        report=report,
        sources=sources,
    )

    # First perform deterministic validation
    validation = validate_report(
        report=report,
        sources=sources,
    )

    validation_errors = validation["errors"]

    if not validation["valid"]:

        print(
            "[Validator] Report is incomplete.",
            flush=True
        )

        for error in validation_errors:

            print(
                f"[Validator] {error}",
                flush=True
            )

        retry_count = state.get("retry_count", 0) + 1

        feedback = (
            "The report failed the automatic completeness checks. "
            "Please correct the following issues:\n"
            + "\n".join(
                f"- {error}" for error in validation_errors
            )
        )

        print(
            f"[Reviewer] Rejected before AI review. "
            f"Revision attempt: {retry_count}",
            flush=True
        )

        print(
            f"[Reviewer] Completed in "
            f"{time.perf_counter() - start:.1f}s",
            flush=True
        )

        return {
            "approved": False,
            "review_score": 2,
            "review_feedback": feedback,
            "retry_count": retry_count,
            "validation_errors": validation_errors,
            "groundedness_score": groundedness["score"],
            "ungrounded_claims": groundedness["ungrounded_claims"],
        }

    # Only complete reports reach the AI Reviewer
    print(
        "[Validator] Report passed completeness checks.",
        flush=True
    )

    result = reviewer_agent(
        topic=state["topic"],
        report=report,
        questions=state["questions"],
        sources=sources,
        coverage=coverage,
        groundedness=groundedness,
    )

    retry_count = state.get("retry_count", 0)

    if not result.approved or result.score < 3:

        retry_count += 1

    print(
        f"[Reviewer] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    return {
        "approved": result.approved and result.score >= 3,
        "review_score": result.score,
        "review_feedback": result.feedback,
        "retry_count": retry_count,
        "validation_errors": [],
        "groundedness_score": groundedness["score"],
        "ungrounded_claims": groundedness["ungrounded_claims"],
    }


# ---------------------------------
# CONDITIONAL ROUTING
# ---------------------------------

def analyst_router(state: ResearchState):

    follow_up_query = state.get("follow_up_query", "").strip()
    if follow_up_query and state.get("research_retries", 0) < 1:
        print(
            f"[Graph] Evidence gap detected. Running follow-up search: {follow_up_query}",
            flush=True,
        )
        return "research_more"

    return "write"


def adaptive_research_router(state: ResearchState):

    if state.get("new_sources_added", False):
        return "analyze"

    return "write"

def review_router(state: ResearchState):

    if state["approved"]:

        print(
            "[Graph] Report approved. Finishing workflow.",
            flush=True
        )

        return "finish"

    if state["retry_count"] >= 2:

        print(
            "[Graph] Maximum revision attempts reached.",
            flush=True
        )

        return "finish"

    print(
        "[Graph] Sending report back for revision.",
        flush=True
    )

    return "revise"


# ---------------------------------
# BUILD LANGGRAPH WORKFLOW
# ---------------------------------

def build_graph():

    workflow = StateGraph(ResearchState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("adaptive_researcher", adaptive_researcher_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("reviewer", reviewer_node)

    workflow.add_edge(START, "planner")

    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_conditional_edges(
        "analyst",
        analyst_router,
        {
            "research_more": "adaptive_researcher",
            "write": "writer",
        },
    )
    workflow.add_conditional_edges(
        "adaptive_researcher",
        adaptive_research_router,
        {
            "analyze": "analyst",
            "write": "writer",
        },
    )
    workflow.add_edge("writer", "reviewer")

    workflow.add_conditional_edges(
        "reviewer",
        review_router,
        {
            "revise": "writer",
            "finish": END,
        },
    )

    return workflow.compile()


research_graph = build_graph()


# ---------------------------------
# RUN RESEARCH
# ---------------------------------

def create_initial_state(topic: str) -> ResearchState:

    return {
        "topic": topic,

        "questions": [],
        "queries": [],

        "sources": [],

        "findings": "",
        "evidence_gaps": [],
        "follow_up_query": "",
        "research_retries": 0,
        "new_sources_added": False,
        "report": "",

        "approved": False,
        "review_score": 0,
        "review_feedback": "",

        "retry_count": 0,

        "validation_errors": [],
        "groundedness_score": 0.0,
        "ungrounded_claims": [],
        "step_events": [],
    }


def _summarize_node_event(
    node_name: str,
    updates: dict,
) -> str:

    if node_name == "planner":
        q_count = len(updates.get("questions", []))
        query_count = len(updates.get("queries", []))
        return f"Generated {q_count} research questions and {query_count} search queries."

    if node_name == "researcher":
        sources = updates.get("sources", [])
        source_count = len(sources)
        extracted_count = sum(
            1 for item in sources
            if item.get("extraction_status") == "extracted"
        )
        return (
            f"Collected {source_count} unique public sources "
            f"({extracted_count} full-page extracted)."
        )

    if node_name == "analyst":
        findings_len = len(updates.get("findings", ""))
        follow_up = updates.get("follow_up_query", "").strip()
        if follow_up:
            return (
                f"Synthesized evidence ({findings_len:,} chars); "
                f"detected gap for follow-up: '{follow_up}'."
            )
        return f"Synthesized evidence analysis ({findings_len:,} chars)."

    if node_name == "adaptive_researcher":
        total = len(updates.get("sources", []))
        if updates.get("new_sources_added", False):
            return f"Expanded evidence pool to {total} sources."
        return "No additional unique sources found; proceeding to report writing."

    if node_name == "writer":
        report_len = len(updates.get("report", ""))
        return f"Generated research report draft ({report_len:,} chars)."

    if node_name == "reviewer":
        score = updates.get("review_score", 0)
        grounded_pct = updates.get("groundedness_score", 0.0) * 100
        if updates.get("approved", False):
            return f"Approved report (Score: {score}/5, Groundedness: {grounded_pct:.0f}%)."
        errors = updates.get("validation_errors", [])
        if errors:
            return f"Failed completeness checks ({len(errors)} issue(s)); requesting revision."
        return f"Revision requested (Score: {score}/5, Groundedness: {grounded_pct:.0f}%)."

    return "Step completed."


def _infer_next_node(node_name: str, state: ResearchState) -> str | None:

    if node_name == "planner":
        return "researcher"
    if node_name == "researcher":
        return "analyst"
    if node_name == "analyst":
        if state.get("follow_up_query", "").strip() and state.get("research_retries", 0) < 1:
            return "adaptive_researcher"
        return "writer"
    if node_name == "adaptive_researcher":
        return "analyst" if state.get("new_sources_added", False) else "writer"
    if node_name == "writer":
        return "reviewer"
    if node_name == "reviewer":
        if state.get("approved", False) or state.get("retry_count", 0) >= 2:
            return None
        return "writer"

    return None


def stream_research(
    topic: str,
    on_step: Callable[[dict], None] | None = None,
) -> ResearchState:
    """
    Execute the research workflow while streaming per-node completion
    events and timings to an optional callback.
    """

    state = create_initial_state(topic)
    step_events: list[dict] = []
    step_start = time.perf_counter()

    for chunk in research_graph.stream(state, stream_mode="updates"):
        for node_name, updates in chunk.items():
            duration = time.perf_counter() - step_start
            step_start = time.perf_counter()

            if isinstance(updates, dict):
                state.update(updates)

            event = {
                "node": node_name,
                "duration": duration,
                "summary": _summarize_node_event(
                    node_name,
                    updates if isinstance(updates, dict) else {},
                ),
                "next_node": _infer_next_node(node_name, state),
            }
            step_events.append(event)

            if on_step is not None:
                on_step(event)

    state["step_events"] = step_events
    return state


def run_research(topic: str):

    return research_graph.invoke(create_initial_state(topic))