
import os
import sys
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "src")
)

from research_assistant.graph import stream_research
from research_assistant.utils import (
    build_download_report,
    citation_coverage,
    evaluate_citation_groundedness,
    with_verified_sources,
)


AGENT_LABELS = {
    "planner": "Planner Agent",
    "researcher": "Researcher Agent",
    "analyst": "Analyst Agent",
    "adaptive_researcher": "Adaptive Re-Search Agent",
    "writer": "Writer Agent",
    "reviewer": "Reviewer Agent",
}


def format_step_line(event: dict) -> str:
    """Format a streamed node completion event for Streamlit display."""

    agent_name = AGENT_LABELS.get(
        event.get("node", ""),
        event.get("node", "Agent").title(),
    )
    duration = event.get("duration", 0.0)
    summary = event.get("summary", "Completed.")

    return f"**{agent_name}** ({duration:.1f}s): {summary}"


# ---------------------------------
# STREAMLIT CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="🔎",
    layout="wide",
)


# ---------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------

if "research_result" not in st.session_state:
    st.session_state.research_result = None

if "execution_time" not in st.session_state:
    st.session_state.execution_time = 0.0


# ---------------------------------
# APPLICATION HEADER
# ---------------------------------

st.title("🔎 Agentic AI Research Assistant")

st.write(
    "Research a topic using multiple AI agents "
    "that plan, search, analyze, write, and review."
)


# ---------------------------------
# USER INPUT
# ---------------------------------

topic = st.text_area(
    "Enter your research topic",
    placeholder=(
        "Example: Impact of generative AI "
        "on software engineering"
    ),
    height=100,
)


# ---------------------------------
# START RESEARCH
# ---------------------------------

if st.button("Start Research", type="primary"):

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            # Track execution time
            start_time = time.perf_counter()

            with st.status(
                "Running Planner Agent...",
                expanded=True,
            ) as status:

                def handle_step(event: dict):

                    st.markdown(f"- {format_step_line(event)}")

                    next_node = event.get("next_node")

                    if next_node:
                        next_label = AGENT_LABELS.get(
                            next_node,
                            next_node.title(),
                        )
                        status.update(
                            label=f"Running {next_label}...",
                            state="running",
                        )

                result = stream_research(topic, on_step=handle_step)

                status.update(
                    label="Research pipeline completed!",
                    state="complete",
                    expanded=False,
                )

            execution_time = time.perf_counter() - start_time

            # Store research result across Streamlit reruns
            st.session_state.research_result = result
            st.session_state.execution_time = execution_time

            st.success("Research completed!")

        except Exception as error:

            # Clear any previous result after a failed run
            st.session_state.research_result = None

            if "Web research failed" in str(error):
                st.error(
                    "Web search could not retrieve valid public sources. "
                    "Please check your internet connection and retry."
                )
            else:
                st.error(
                    "Research failed. Check that Ollama is running "
                    "and that your model is installed."
                )

            st.exception(error)


# ---------------------------------
# DISPLAY RESEARCH RESULTS
# ---------------------------------

result = st.session_state.research_result

if result is not None:

    report = result.get("report", "")

    if not report.strip():

        st.error("The generated report is empty.")

    else:

        execution_time = st.session_state.execution_time

        # ---------------------------------
        # CALCULATE EVALUATION METRICS
        # ---------------------------------

        sources = result.get("sources", [])

        source_count = len(sources)

        review_score = result.get("review_score", 0)

        coverage = citation_coverage(
            report,
            sources
        )

        coverage_percentage = coverage * 100

        groundedness_score = result.get("groundedness_score")
        ungrounded_claims = result.get("ungrounded_claims", [])

        if groundedness_score is None:
            groundedness = evaluate_citation_groundedness(report, sources)
            groundedness_score = groundedness["score"]
            ungrounded_claims = groundedness["ungrounded_claims"]

        groundedness_percentage = groundedness_score * 100

        minutes = int(execution_time // 60)
        seconds = int(execution_time % 60)

        if minutes > 0:
            execution_display = f"{minutes}m {seconds}s"
        else:
            execution_display = f"{seconds}s"

        # ---------------------------------
        # EVALUATION DASHBOARD
        # ---------------------------------

        st.divider()

        st.header("📊 Research Evaluation Dashboard")

        st.caption(
            "Performance and quality metrics for this research run."
        )

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                label="Sources Retrieved",
                value=source_count,
            )

        with col2:
            st.metric(
                label="Review Score",
                value=f"{review_score}/5",
            )

        with col3:
            st.metric(
                label="Citation Coverage",
                value=f"{coverage_percentage:.1f}%",
            )

        with col4:
            st.metric(
                label="Groundedness",
                value=f"{groundedness_percentage:.1f}%",
            )

        with col5:
            st.metric(
                label="Execution Time",
                value=execution_display,
            )

        st.divider()

        # ---------------------------------
        # RESEARCH QUESTIONS
        # ---------------------------------

        st.subheader("Research Questions")

        for question in result.get("questions", []):
            st.markdown(f"- {question}")

        # ---------------------------------
        # RESEARCH REPORT
        # ---------------------------------

        st.subheader("Research Report")

        display_report = with_verified_sources(report, sources)
        st.markdown(display_report)

        # ---------------------------------
        # REVIEW RESULTS
        # ---------------------------------

        st.subheader("Review Results")

        if result.get("approved", False):

            st.success(
                "Report approved by Reviewer Agent."
            )

        else:

            st.warning(
                "Report returned after reaching "
                "the revision limit."
            )

        st.write(
            f"Quality Score: {review_score}/5"
        )

        st.write(
            f"Citation Coverage: "
            f"{coverage_percentage:.1f}%"
        )

        st.write(
            f"Groundedness Score: "
            f"{groundedness_percentage:.1f}%"
        )

        review_feedback = result.get("review_feedback", "").strip()

        if review_feedback:

            st.write(
                f"Reviewer Feedback: {review_feedback}"
            )

        if ungrounded_claims:

            with st.expander(f"Flagged Ungrounded Claims ({len(ungrounded_claims)})"):

                for claim in ungrounded_claims:
                    st.markdown(
                        f"- **{claim.get('reason', 'Unverified')}**: {claim.get('sentence', '')}"
                    )

        # ---------------------------------
        # RETRIEVED EVIDENCE INSPECTOR
        # ---------------------------------

        st.subheader("Retrieved Evidence Inspector")

        st.caption(
            "Inspect the web sources and extracted evidence snippets "
            "used by the Analyst and Writer agents."
        )

        for index, source in enumerate(
            sources,
            start=1
        ):

            source_id = source.get("source_id", f"S{index}")
            title = source.get("title", "Unknown title")
            url = source.get("url", "")
            query_used = source.get("query", "")
            snippet = source.get("content", "").strip()
            extraction_status = source.get("extraction_status", "snippet_fallback")
            status_label = (
                "Full-page extracted"
                if extraction_status == "extracted"
                else "Search snippet fallback"
            )

            with st.expander(f"[{source_id}] {title} ({status_label})"):

                if url.startswith(("http://", "https://")):
                    st.markdown(f"**URL:** [{url}]({url})")
                else:
                    st.caption(f"URL: {url or 'Unavailable'}")

                if query_used:
                    st.caption(f"Search query: {query_used} | Mode: {status_label}")

                st.write(snippet or "No evidence snippet extracted.")

        step_events = result.get("step_events", [])

        if step_events:

            with st.expander("Agent Execution Timeline"):

                for event in step_events:
                    st.markdown(f"- {format_step_line(event)}")

        # ---------------------------------
        # BUILD COMPLETE DOWNLOAD REPORT
        # ---------------------------------

        st.divider()

        st.subheader("Download Complete Research Report")

        complete_report = build_download_report(
            report=report,
            result=result,
            coverage_percentage=coverage_percentage,
            execution_display=execution_display,
            groundedness_percentage=groundedness_percentage,
        )

        # Convert complete report to UTF-8 bytes
        report_bytes = complete_report.encode("utf-8")

        st.caption(
            f"Report size: {len(complete_report):,} characters | "
            f"{len(report_bytes):,} bytes"
        )

        # Download complete report
        st.download_button(
            label="Download Complete Research Report",
            data=report_bytes,
            file_name="complete_research_report.md",
            mime="text/markdown",
            key="download_complete_research_report",
            on_click="ignore",
        )

        # ---------------------------------
        # DEBUG INFORMATION
        # ---------------------------------

        with st.expander("Report Debug Information"):

            st.write(
                f"Original report characters: {len(report):,}"
            )

            st.write(
                f"Complete report characters: "
                f"{len(complete_report):,}"
            )

            st.write(
                f"Download bytes: {len(report_bytes):,}"
            )

            st.text_area(
                "Last 500 characters of complete report",
                value=complete_report[-500:],
                height=150,
                disabled=True,
            )

        # ---------------------------------
        # TERMINAL LOGGING
        # ---------------------------------

        print(
            f"[App] Original report characters: {len(report)}",
            flush=True
        )

        print(
            f"[App] Complete report characters: "
            f"{len(complete_report)}",
            flush=True
        )

        print(
            f"[App] Download bytes: {len(report_bytes)}",
            flush=True
        )

        print(
            f"[App] Execution time: {execution_display}",
            flush=True
        )
