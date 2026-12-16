
import json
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

from research_assistant.graph import stream_research, summarize_telemetry
from research_assistant.llm_provider import (
    LLMConfig,
    PROVIDER_PRESETS,
    fetch_available_models,
)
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
    total_tokens = int(event.get("total_tokens", 0))
    summary = event.get("summary", "Completed.")

    metrics = f"{duration:.1f}s"
    if total_tokens > 0:
        metrics += f" | {total_tokens:,} tok"

    return f"**{agent_name}** ({metrics}): {summary}"


# ---------------------------------
# STREAMLIT CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Agentic Research Assistant",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    code, pre, [data-testid="stCode"] {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .block-container {
        padding-top: 2.25rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: var(--text-color);
        letter-spacing: -0.025em;
    }

    h1 {
        font-weight: 700;
        font-size: 2.1rem;
        margin-bottom: 0.3rem;
    }

    h2 {
        font-weight: 600;
        font-size: 1.35rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 0.4rem;
    }

    .app-subtitle {
        color: var(--text-color);
        opacity: 0.78;
        font-size: 1.02rem;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.2);
    }

    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 3px solid #2563EB;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.75;
    }

    div[data-testid="stMetricValue"] {
        font-weight: 700;
    }

    .stButton > button[kind="primary"] {
        background-color: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1.25rem;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        border-color: #1D4ED8;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------

if "research_result" not in st.session_state:
    st.session_state.research_result = None

if "execution_time" not in st.session_state:
    st.session_state.execution_time = 0.0

if "model_catalog_cache" not in st.session_state:
    st.session_state.model_catalog_cache = {}


# ---------------------------------
# SIDEBAR: LLM BACKEND SETTINGS
# ---------------------------------

provider_keys = list(PROVIDER_PRESETS.keys())
default_provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
if default_provider not in provider_keys:
    default_provider = "ollama"

with st.sidebar:

    st.header("Model & Provider")

    selected_provider = st.selectbox(
        "LLM Backend",
        options=provider_keys,
        index=provider_keys.index(default_provider),
        format_func=lambda key: PROVIDER_PRESETS[key]["label"],
    )

    preset = PROVIDER_PRESETS[selected_provider]
    selected_base_url = preset["base_url"]
    selected_api_key = ""

    if selected_provider == "ollama":
        selected_base_url = st.text_input(
            "Ollama Base URL (optional)",
            value=os.getenv("OLLAMA_BASE_URL", ""),
            placeholder="http://localhost:11434",
        )
    else:
        if selected_provider == "openai_compatible":
            selected_base_url = st.text_input(
                "API Base URL",
                value=os.getenv("OPENAI_BASE_URL", ""),
                placeholder="https://api.example.com/v1",
            )

        env_key_name = preset["env_key"]
        has_env_key = bool(
            (env_key_name and os.getenv(env_key_name, "").strip())
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        selected_api_key = st.text_input(
            f"API Key ({env_key_name or 'OPENAI_API_KEY'})",
            value="",
            type="password",
            placeholder="Using key from .env" if has_env_key else "Paste API key",
        )

    cache_key = (
        selected_provider,
        selected_base_url.strip(),
        hash(selected_api_key.strip()) if selected_api_key.strip() else 0,
    )

    refresh_models = st.button("Refresh Available Models")
    should_auto_fetch = (
        selected_provider != "ollama"
        and bool(selected_api_key.strip())
        and cache_key not in st.session_state.model_catalog_cache
    )

    if refresh_models or should_auto_fetch:
        models, fetch_err = fetch_available_models(
            provider=selected_provider,
            base_url=selected_base_url,
            api_key=selected_api_key,
        )
        st.session_state.model_catalog_cache[cache_key] = (models, fetch_err)

    cached_models, cached_err = st.session_state.model_catalog_cache.get(
        cache_key,
        ([], ""),
    )

    default_model = (
        os.getenv("OLLAMA_MODEL", preset["default_model"])
        if selected_provider == "ollama"
        else os.getenv("LLM_MODEL", "") or preset["default_model"]
    )

    if cached_models:
        model_options = cached_models + ["Custom..."]
        default_idx = (
            model_options.index(default_model)
            if default_model in model_options
            else 0
        )
        chosen = st.selectbox(
            "Available Models (live)",
            options=model_options,
            index=default_idx,
        )
        if chosen == "Custom...":
            selected_model = st.text_input("Custom Model Name", value=default_model)
        else:
            selected_model = chosen
    else:
        if cached_err:
            st.caption(f"Could not fetch model list: {cached_err}")
        selected_model = st.text_input(
            "Model Name",
            value=default_model,
        )

    selected_llm_config = LLMConfig(
        provider=selected_provider,
        model=selected_model,
        api_key=selected_api_key,
        base_url=selected_base_url,
    ).model_dump()


# ---------------------------------
# APPLICATION HEADER
# ---------------------------------

st.title("Agentic AI Research Assistant")

st.markdown(
    '<p class="app-subtitle">'
    "Autonomous multi-agent research workflow for planning, web and academic retrieval, "
    "synthesis, citation verification, and structured reporting."
    "</p>",
    unsafe_allow_html=True,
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

                result = stream_research(
                    topic,
                    on_step=handle_step,
                    llm_config=selected_llm_config,
                )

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

            error_text = str(error)
            if "Web research failed" in error_text:
                st.error(
                    "Web search could not retrieve valid public sources. "
                    "Please check your internet connection and retry."
                )
            elif "API key required" in error_text:
                st.error(error_text)
            elif selected_provider != "ollama":
                st.error(
                    f"Research failed for provider '{selected_provider}'. "
                    "Verify your API key, model name, and base URL."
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

        st.header("Research Evaluation Dashboard")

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
        with st.container(border=True):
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

            telemetry = summarize_telemetry(result)

            with st.expander("Agent Execution Telemetry & JSON Trace"):

                st.caption(
                    f"Backend: `{telemetry['provider']}` / `{telemetry['model']}` | "
                    f"Total Tokens: `{telemetry['total_tokens']:,}` "
                    f"(`{telemetry['total_input_tokens']:,}` in / "
                    f"`{telemetry['total_output_tokens']:,}` out)"
                )

                for event in step_events:
                    st.markdown(f"- {format_step_line(event)}")

                trace_bytes = json.dumps(telemetry, indent=2).encode("utf-8")
                st.download_button(
                    label="Download Run Trace (JSON)",
                    data=trace_bytes,
                    file_name="research_run_trace.json",
                    mime="application/json",
                    key="download_run_trace",
                    on_click="ignore",
                )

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
