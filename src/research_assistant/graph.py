import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from research_assistant.agents import (
    planner_agent,
    researcher_agent,
    analyst_agent,
    writer_agent,
    reviewer_agent,
)

from research_assistant.utils import (
    assign_source_ids,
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
    report: str

    approved: bool
    review_score: int
    review_feedback: str

    retry_count: int

    validation_errors: list[str]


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

    findings = analyst_agent(
        topic=state["topic"],
        questions=state["questions"],
        sources=state["sources"],
        feedback=state.get("review_feedback", ""),
    )

    print(
        f"[Analyst] Completed in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True
    )

    return {
        "findings": findings,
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
    }


# ---------------------------------
# CONDITIONAL ROUTING
# ---------------------------------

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
    workflow.add_node("writer", writer_node)
    workflow.add_node("reviewer", reviewer_node)

    workflow.add_edge(START, "planner")

    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "writer")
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

def run_research(topic: str):

    initial_state = {
        "topic": topic,

        "questions": [],
        "queries": [],

        "sources": [],

        "findings": "",
        "report": "",

        "approved": False,
        "review_score": 0,
        "review_feedback": "",

        "retry_count": 0,

        "validation_errors": [],
    }

    return research_graph.invoke(initial_state)