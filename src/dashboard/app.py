"""
MedEvidence
src/dashboard/app.py

Streamlit dashboard — interactive evidence intelligence UI.

Four pages:
  1. Run Pipeline  — submit question, watch pipeline execute
  2. Evidence Brief — structured brief with findings and gaps
  3. Paper Explorer — browse and filter extracted papers
  4. Export         — download brief and raw data

Author: S Xie
"""

import sys
import os
import json
import glob
import time
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from src.core.model_client import load_config
from src.pipeline.runner import run_pipeline
from src.pipeline.synthesiser import run_synthesis

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MedEvidence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────

EXTRACTED_DIR = Path("data/extracted")
BRIEFS_DIR = Path("data/briefs")
SEARCHES_DIR = Path("data/searches")

# ── Custom CSS ────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1f4e79;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    .evidence-card {
        background: #e8f0fe;
        border-left: 4px solid #1f4e79;
        padding: 14px 18px;
        border-radius: 4px;
        margin-bottom: 10px;
        color: #1a1a2e;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    .finding-high {
        border-left: 4px solid #28a745;
        background: #d4edda;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 8px;
        color: #155724;
    }
    .finding-moderate {
        border-left: 4px solid #fd7e14;
        background: #fde8d0;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 8px;
        color: #7d3c00;
    }
    .finding-low {
        border-left: 4px solid #dc3545;
        background: #f8d7da;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 8px;
        color: #721c24;
    }
    .gap-card {
        background: #e8e0f8;
        border-left: 4px solid #6610f2;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 8px;
        color: #2d0a6e;
    }
    .opportunity-text {
        color: #155724;
        font-weight: 600;
    }
    .strength-strong   { color: #28a745; font-weight: bold; font-size: 1.1rem; }
    .strength-moderate { color: #fd7e14; font-weight: bold; font-size: 1.1rem; }
    .strength-weak     { color: #dc3545; font-weight: bold; font-size: 1.1rem; }
    .strength-insufficient { color: #6c757d; font-weight: bold; font-size: 1.1rem; }
    .step-complete { color: #28a745; }
    .step-running  { color: #fd7e14; }
    .step-pending  { color: #6c757d; }
</style>
"""

# ── Config ────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_config():
    return load_config()


# ── Data Loaders ──────────────────────────────────────────────────────────────

def load_brief(brief_path: str) -> dict:
    with open(brief_path, encoding="utf-8") as f:
        return json.load(f)


def load_extractions(extractions_path: str) -> list:
    with open(extractions_path, encoding="utf-8") as f:
        return json.load(f)


def get_available_briefs() -> list:
    """Returns list of available brief files sorted by newest first."""
    files = sorted(
        glob.glob(str(BRIEFS_DIR / "*_brief.json")),
        key=os.path.getmtime,
        reverse=True,
    )
    return files


def get_extraction_for_brief(brief_path: str) -> str:
    """Finds the matching extraction file for a brief."""
    slug = Path(brief_path).stem.replace("_brief", "")
    extraction_path = EXTRACTED_DIR / f"{slug}_extractions.json"
    if extraction_path.exists():
        return str(extraction_path)
    # Fallback — find any extraction file
    files = glob.glob(str(EXTRACTED_DIR / "*_extractions.json"))
    return files[-1] if files else None


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> str:
    """Renders sidebar and returns selected page."""
    st.sidebar.markdown("## 🔬 MedEvidence")
    st.sidebar.markdown(
        "**Clinical Evidence Intelligence**  \n"
        "for Product Teams"
    )
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "🚀 Run Pipeline",
            "📋 Evidence Brief",
            "🔍 Paper Explorer",
            "📥 Export",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    # Model switcher
    st.sidebar.markdown("**Model Provider**")
    config = get_config()
    current_provider = config["model"]["provider"]

    provider = st.sidebar.selectbox(
        "Provider",
        options=["ollama", "openai", "anthropic"],
        index=["ollama", "openai", "anthropic"].index(current_provider),
        label_visibility="collapsed",
    )

    # Update config if changed
    if provider != current_provider:
        config["model"]["provider"] = provider
        st.sidebar.success(f"Switched to {provider}")

    # Show current model
    model_name = config["model"][provider].get("model", "")
    st.sidebar.caption(f"Model: {model_name}")

    st.sidebar.markdown("---")

    # Available briefs
    briefs = get_available_briefs()
    st.sidebar.markdown(f"**Saved Briefs:** {len(briefs)}")

    if briefs:
        for b in briefs[:3]:
            brief_data = load_brief(b)
            q = brief_data.get("product_question", "")[:40]
            st.sidebar.caption(f"• {q}...")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small>Built by S Xie<br>"
        "Health AI Portfolio Project</small>",
        unsafe_allow_html=True,
    )

    return page, provider


# ── Page 1: Run Pipeline ──────────────────────────────────────────────────────

def render_run_pipeline():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="main-header">🔬 MedEvidence</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        'Clinical Evidence Intelligence for Product Teams — '
        'From question to evidence brief in minutes.'
        '</div>',
        unsafe_allow_html=True,
    )

    config = get_config()

    # ── Question Input ──
    st.markdown("### Your Product Question")
    question = st.text_area(
        label="Product question",
        placeholder=(
            "e.g. What is the evidence for computer-assisted surgical "
            "planning in total knee replacement?"
        ),
        height=100,
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        depth = st.selectbox(
            "Evidence Depth",
            options=["quick", "standard", "deep"],
            index=1,
            help=(
                "Quick: 3 queries × 5 papers\n"
                "Standard: 5 queries × 10 papers\n"
                "Deep: 7 queries × 15 papers"
            ),
        )

    with col2:
        provider = st.selectbox(
            "Model Provider",
            options=["ollama", "openai", "anthropic"],
            index=0,
            help="ollama = free local, openai/anthropic = API",
        )

    with col3:
        domain = st.text_input(
            "Clinical Domain (optional)",
            placeholder="e.g. Orthopaedic Surgery",
        )

    depth_config = config["pipeline"]["evidence_depth"][depth]
    st.caption(
        f"Plan: {depth_config['queries']} queries × "
        f"{depth_config['papers_per_query']} papers per query"
    )

    # ── Run Button ──
    st.markdown("---")
    run_button = st.button(
        "🚀 Run Evidence Pipeline",
        type="primary",
        disabled=not question.strip(),
        width='stretch',
    )

    if not question.strip():
        st.info("Enter a product question above to get started.")
        return

    if run_button:
        # Update config with selected provider
        config["model"]["provider"] = provider

        # ── Pipeline Progress Display ──
        st.markdown("---")
        st.markdown("### Pipeline Running")

        progress_bar = st.progress(0)
        status_text = st.empty()

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            step1 = st.empty()
            step1.markdown("⏳ **Step 1:** Decomposing question")
        with col_s2:
            step2 = st.empty()
            step2.markdown("⬜ **Step 2:** Searching PubMed")
        with col_s3:
            step3 = st.empty()
            step3.markdown("⬜ **Step 3:** Extracting evidence")

        results_container = st.container()

        try:
            # Step 1 — Decompose + Search + Extract
            status_text.text("Decomposing question into search queries...")
            progress_bar.progress(10)

            pipeline_result = run_pipeline(
                product_question=question,
                config=config,
                evidence_depth=depth,
            )

            if not pipeline_result:
                st.error(
                    "Pipeline failed — no papers retrieved. "
                    "Try a different question or check your connection."
                )
                return

            step1.markdown("✅ **Step 1:** Question decomposed")
            step2.markdown("✅ **Step 2:** PubMed searched")
            progress_bar.progress(60)

            # Show intermediate results
            meta = pipeline_result["metadata"]
            with results_container:
                col_r1, col_r2, col_r3 = st.columns(3)
                with col_r1:
                    st.metric(
                        "Queries Generated",
                        meta["queries_generated"],
                    )
                with col_r2:
                    st.metric(
                        "Papers Retrieved",
                        meta["papers_retrieved"],
                    )
                with col_r3:
                    st.metric(
                        "Unique Papers",
                        meta["papers_unique"],
                    )

            step3.markdown("⏳ **Step 3:** Extracting evidence...")
            status_text.text("Synthesising evidence brief...")
            progress_bar.progress(80)

            # Step 2 — Synthesise
            brief = run_synthesis(
                product_question=question,
                extractions_path=str(
                    pipeline_result["extractions_path"]
                ),
                config=config,
                domain=domain or meta.get("domain", "Healthcare AI"),
                slug=pipeline_result["slug"],
            )

            step3.markdown("✅ **Step 3:** Evidence extracted")
            progress_bar.progress(100)
            status_text.text("Complete.")

            if brief:
                st.success(
                    f"Evidence brief generated — "
                    f"{meta['papers_unique']} papers reviewed. "
                    f"Navigate to **Evidence Brief** to explore results."
                )

                # Clear cache so new brief appears
                st.cache_data.clear()

                # Quick preview
                st.markdown("---")
                st.markdown("### Quick Preview")

                strength_colours = {
                    "strong": "#28a745",
                    "moderate": "#fd7e14",
                    "weak": "#dc3545",
                    "insufficient": "#6c757d",
                }
                colour = strength_colours.get(
                    brief.evidence_strength, "#6c757d"
                )

                col_p1, col_p2, col_p3, col_p4 = st.columns(4)
                with col_p1:
                    st.metric(
                        "Evidence Strength",
                        brief.evidence_strength.upper(),
                    )
                with col_p2:
                    st.metric(
                        "Adoption Signal",
                        brief.adoption_signal.upper(),
                    )
                with col_p3:
                    st.metric(
                        "Key Findings",
                        len(brief.key_findings),
                    )
                with col_p4:
                    st.metric(
                        "Product Opportunities",
                        len(brief.evidence_gaps),
                    )

                st.markdown(
                    f'<div class="evidence-card">'
                    f'<strong>Executive Summary</strong><br><br>'
                    f'{brief.executive_summary}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        except Exception as e:
            st.error(f"Pipeline error: {str(e)}")
            raise e


# ── Page 2: Evidence Brief ────────────────────────────────────────────────────

def render_evidence_brief():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 📋 Evidence Brief")
    
    if st.button("🔄 Refresh Briefs"):
        st.cache_data.clear()
        st.rerun()

    briefs = get_available_briefs()

    if not briefs:
        st.warning(
            "No evidence briefs found. "
            "Run the pipeline first on the **Run Pipeline** page."
        )
        return

    # Brief selector
    brief_labels = []
    for b in briefs:
        data = load_brief(b)
        q = data.get("product_question", "Unknown")[:60]
        ts = data.get("generated_at", "")[:10]
        brief_labels.append(f"{q} ({ts})")

    selected_idx = st.selectbox(
        "Select Brief",
        range(len(briefs)),
        format_func=lambda i: brief_labels[i],
        label_visibility="collapsed",
    )

    brief = load_brief(briefs[selected_idx])
    st.markdown("---")

    # ── Brief Header ──
    col_h1, col_h2, col_h3, col_h4 = st.columns(4)

    strength = brief.get("evidence_strength", "unknown")
    adoption = brief.get("adoption_signal", "unknown")

    strength_colours = {
        "strong": "🟢", "moderate": "🟡",
        "weak": "🟠", "insufficient": "🔴",
    }
    adoption_colours = {
        "strong": "✅", "moderate": "🔶",
        "weak": "⚠️", "mixed": "↔️",
    }

    with col_h1:
        st.metric(
            "Evidence Strength",
            f"{strength_colours.get(strength, '⚪')} {strength.upper()}",
        )
    with col_h2:
        st.metric(
            "Adoption Signal",
            f"{adoption_colours.get(adoption, '❓')} {adoption.upper()}",
        )
    with col_h3:
        st.metric(
            "Papers Reviewed",
            brief.get("total_papers_reviewed", 0),
        )
    with col_h4:
        st.metric(
            "Avg Relevance",
            f"{brief.get('avg_clinical_relevance', 0):.1f}/10",
        )

    st.markdown("---")

    # ── Tabs ──
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Summary",
        "🔑 Key Findings",
        "⚡ Contested",
        "🎯 Opportunities",
        "📊 Evidence Base",
    ])

    # Tab 1 — Summary
    with tab1:
        st.markdown("### Executive Summary")
        exec_summary = brief.get("executive_summary", "")

        if exec_summary:
            st.markdown(
                f'<div class="evidence-card">'
                f'{exec_summary}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning(
                "Executive summary is empty. "
            )

        st.markdown("### Evidence Strength Rationale")
        rationale = brief.get("evidence_strength_rationale", "")
        if rationale:
            st.info(rationale)
        else:
            st.warning("No rationale extracted.")

        st.markdown("### Recommended Next Steps")
        steps = brief.get("recommended_next_steps", [])
        if steps:
            for step in steps:
                st.markdown(f"→ {step}")
        else:
            st.warning("No next steps extracted.")

    # Tab 2 — Key Findings
    with tab2:
        st.markdown("### Key Findings")

        findings = brief.get("key_findings", [])

        if not findings:
            st.warning(
                "No key findings extracted. "
            )
        else:
            for i, finding in enumerate(findings, 1):
                confidence = finding.get("confidence", "low")
                css_class = f"finding-{confidence}"
                supporting = finding.get("supporting_papers", 0)
                finding_text = finding.get("finding", "")

                confidence_icon = {
                    "high": "🟢",
                    "moderate": "🟡",
                    "low": "🟠",
                }.get(confidence, "⚪")

                st.markdown(
                    f'<div class="{css_class}">'
                    f'<strong>{i}. {finding_text}</strong>'
                    f'<br><small>'
                    f'{confidence_icon} Confidence: {confidence} '
                    f' |  '
                    f'Supporting papers: {supporting}'
                    f'</small></div>',
                    unsafe_allow_html=True,
                )

    # Tab 3 — Contested Findings
    with tab3:
        st.markdown("### Contested Findings")
        contested = brief.get("contested_findings", [])

        if not contested:
            st.success(
                "No major contested findings identified in this evidence base."
            )
        else:
            for c in contested:
                st.markdown(f"#### {c.get('topic', '')}")
                positions = c.get("positions", [])
                for pos in positions:
                    st.markdown(f"- {pos}")
                st.markdown("")

    # Tab 4 — Opportunities
    with tab4:
        st.markdown("### Evidence Gaps → Product Opportunities")
        gaps = brief.get("evidence_gaps", [])

        if not gaps:
            st.info("No evidence gaps identified.")
        else:
            for i, gap in enumerate(gaps, 1):
                st.markdown(
                    f'<div class="gap-card">'
                    f'<strong>Gap {i}:</strong> '
                    f'{gap.get("gap", "")}<br><br>'
                    f'<span class="opportunity-text">💡 Product Opportunity: '
                    f'{gap.get("product_opportunity", "")}'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )

        # Key papers
        key_papers = brief.get("key_papers", [])
        if key_papers:
            st.markdown("### Key Papers")
            for paper in key_papers:
                with st.expander(
                    f"PMID {paper.get('pubmed_id', '')} — "
                    f"{paper.get('title', '')[:70]}..."
                ):
                    st.markdown(f"**Why key:** {paper.get('reason', '')}")
                    pmid = paper.get("pubmed_id", "")
                    if pmid:
                        st.markdown(
                            f"[View on PubMed]"
                            f"(https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                        )

    # Tab 5 — Evidence Base
    with tab5:
        st.markdown("### Evidence Base Breakdown")

        col_e1, col_e2 = st.columns(2)

        with col_e1:
            # Evidence by level
            level_data = brief.get("papers_by_evidence_level", {})
            if level_data:
                level_colours = {
                    "high": "#28a745",
                    "moderate": "#fd7e14",
                    "low": "#dc3545",
                    "very_low": "#6c757d",
                    "unknown": "#adb5bd",
                }
                fig_level = px.pie(
                    values=list(level_data.values()),
                    names=list(level_data.keys()),
                    title="Papers by Evidence Level",
                    color=list(level_data.keys()),
                    color_discrete_map=level_colours,
                    hole=0.4,
                )
                fig_level.update_layout(
                    height=300,
                    margin=dict(t=40, b=0, l=0, r=0),
                )
                st.plotly_chart(fig_level, width='stretch')

        with col_e2:
            # Study type breakdown
            study_data = brief.get("papers_by_study_type", {})
            if study_data:
                fig_study = px.bar(
                    x=list(study_data.values()),
                    y=list(study_data.keys()),
                    orientation="h",
                    title="Papers by Study Type",
                    color_discrete_sequence=["#1f4e79"],
                )
                fig_study.update_layout(
                    height=300,
                    margin=dict(t=40, b=0, l=0, r=20),
                )
                st.plotly_chart(fig_study, width='stretch')

        # Adoption signal breakdown
        st.markdown("### Adoption Signal")
        supporting = brief.get("papers_supporting_adoption", 0)
        against = brief.get("papers_against_adoption", 0)
        total = brief.get("total_papers_reviewed", 1)
        neutral = total - supporting - against

        fig_adoption = go.Figure(go.Bar(
            x=["Supporting", "Against", "Neutral/Unclear"],
            y=[supporting, against, neutral],
            marker_color=["#28a745", "#dc3545", "#adb5bd"],
            text=[supporting, against, neutral],
            textposition="outside",
        ))
        fig_adoption.update_layout(
            height=280,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=False,
        )
        st.plotly_chart(fig_adoption, width='stretch')


# ── Page 3: Paper Explorer ────────────────────────────────────────────────────

def render_paper_explorer():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 🔍 Paper Explorer")
    st.markdown(
        "Browse and filter all extracted papers from the evidence pipeline."
    )

    briefs = get_available_briefs()
    if not briefs:
        st.warning("No briefs found. Run the pipeline first.")
        return

    # Select brief
    brief_labels = [
        f"{load_brief(b).get('product_question', '')[:50]} "
        f"({Path(b).stem})"
        for b in briefs
    ]
    selected_idx = st.selectbox(
        "Select Brief",
        range(len(briefs)),
        format_func=lambda i: brief_labels[i],
        label_visibility="collapsed",
    )

    extraction_path = get_extraction_for_brief(briefs[selected_idx])
    if not extraction_path:
        st.warning("No extraction file found for this brief.")
        return

    records = load_extractions(extraction_path)
    successful = [r for r in records if r.get("extraction_success")]

    st.markdown(
        f"**{len(successful)} papers** extracted successfully "
        f"({len(records) - len(successful)} failed)"
    )
    st.markdown("---")

    # ── Filters ──
    col_f1, col_f2, col_f3, col_f4 = st.columns(4)

    with col_f1:
        evidence_levels = sorted(set(
            r.get("evidence_level") or "unknown"
            for r in successful
        ))
        selected_level = st.selectbox(
            "Evidence Level",
            ["All"] + evidence_levels,
        )

    with col_f2:
        study_types = sorted(set(
            r.get("study_type") or "unknown"
            for r in successful
        ))
        selected_study = st.selectbox(
            "Study Type",
            ["All"] + study_types,
        )

    with col_f3:
        adoption_options = ["All", "Supports", "Against", "Unclear"]
        selected_adoption = st.selectbox(
            "Adoption Signal",
            adoption_options,
        )

    with col_f4:
        min_relevance = st.slider(
            "Min Relevance Score",
            min_value=1,
            max_value=10,
            value=1,
        )

    # Apply filters
    filtered = successful
    if selected_level != "All":
        filtered = [
            r for r in filtered
            if (r.get("evidence_level") or "unknown") == selected_level
        ]
    if selected_study != "All":
        filtered = [
            r for r in filtered
            if (r.get("study_type") or "unknown") == selected_study
        ]
    if selected_adoption == "Supports":
        filtered = [r for r in filtered if r.get("supports_adoption") is True]
    elif selected_adoption == "Against":
        filtered = [r for r in filtered if r.get("supports_adoption") is False]
    elif selected_adoption == "Unclear":
        filtered = [
            r for r in filtered
            if r.get("supports_adoption") is None
        ]
    filtered = [
        r for r in filtered
        if (r.get("clinical_relevance_score") or 0) >= min_relevance
    ]

    # Sort by relevance
    filtered.sort(
        key=lambda r: r.get("clinical_relevance_score") or 0,
        reverse=True,
    )

    st.markdown(f"**{len(filtered)} papers match filters**")
    st.markdown("---")

    # ── Paper Cards ──
    if not filtered:
        st.info("No papers match the selected filters.")
        return

    # Summary table
    df = pd.DataFrame([
        {
            "PMID": r.get("pubmed_id", ""),
            "Year": r.get("year", ""),
            "Study Type": r.get("study_type", "unknown"),
            "Evidence Level": r.get("evidence_level", "unknown"),
            "Sample Size": r.get("sample_size", ""),
            "Relevance": r.get("clinical_relevance_score", ""),
            "Supports Adoption": (
                "✅" if r.get("supports_adoption") is True
                else "❌" if r.get("supports_adoption") is False
                else "❓"
            ),
            "Title": r.get("title", "")[:80],
        }
        for r in filtered
    ])

    st.dataframe(df, width='stretch', height=300)

    st.markdown("---")
    st.markdown("### Paper Detail")

    # Paper detail view
    paper_options = [
        f"PMID {r.get('pubmed_id', '')} — {r.get('title', '')[:60]}..."
        for r in filtered
    ]
    selected_paper_idx = st.selectbox(
        "Select paper to inspect",
        range(len(filtered)),
        format_func=lambda i: paper_options[i],
        label_visibility="collapsed",
    )

    paper = filtered[selected_paper_idx]

    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    with col_p1:
        st.metric(
            "Evidence Level",
            paper.get("evidence_level", "unknown"),
        )
    with col_p2:
        st.metric(
            "Study Type",
            paper.get("study_type", "unknown"),
        )
    with col_p3:
        st.metric(
            "Sample Size",
            paper.get("sample_size", "N/A"),
        )
    with col_p4:
        st.metric(
            "Relevance Score",
            f"{paper.get('clinical_relevance_score', 'N/A')}/10",
        )

    st.markdown(
        f'<div class="evidence-card">'
        f'<strong>{paper.get("title", "")}</strong><br>'
        f'<small>{paper.get("journal", "")} '
        f'({paper.get("year", "")})</small>'
        f'</div>',
        unsafe_allow_html=True,
    )

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        st.markdown("**Key Finding**")
        st.info(paper.get("key_finding") or "Not extracted")

        st.markdown("**Effect Size**")
        st.markdown(paper.get("effect_size") or "*Not reported*")

        st.markdown("**Population**")
        st.markdown(paper.get("population") or "*Not stated*")

        st.markdown("**Intervention**")
        st.markdown(paper.get("intervention") or "*Not stated*")

    with col_d2:
        st.markdown("**Product Signal**")
        st.success(paper.get("product_signal") or "Not extracted")

        st.markdown("**Limitation**")
        st.warning(paper.get("limitation") or "Not stated")

        st.markdown("**Comparator**")
        st.markdown(paper.get("comparator") or "*None*")

        pmid = paper.get("pubmed_id", "")
        if pmid:
            st.markdown(
                f"[🔗 View on PubMed]"
                f"(https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
            )


# ── Page 4: Export ────────────────────────────────────────────────────────────

def render_export():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 📥 Export")
    st.markdown(
        "Download your evidence brief and raw extraction data."
    )

    briefs = get_available_briefs()
    if not briefs:
        st.warning("No briefs found. Run the pipeline first.")
        return

    brief_labels = [
        f"{load_brief(b).get('product_question', '')[:60]} "
        f"({Path(b).stem})"
        for b in briefs
    ]
    selected_idx = st.selectbox(
        "Select Brief to Export",
        range(len(briefs)),
        format_func=lambda i: brief_labels[i],
        label_visibility="collapsed",
    )

    brief_path = briefs[selected_idx]
    brief_data = load_brief(brief_path)
    slug = Path(brief_path).stem.replace("_brief", "")

    st.markdown("---")

    col_e1, col_e2, col_e3 = st.columns(3)

    # Download markdown brief
    with col_e1:
        st.markdown("### 📄 Markdown Brief")
        st.markdown("PM-ready report. Share with your team.")
        md_path = BRIEFS_DIR / f"{slug}_brief.md"
        if md_path.exists():
            with open(md_path, encoding="utf-8") as f:
                md_content = f.read()
            st.download_button(
                label="Download Markdown Brief",
                data=md_content,
                file_name=f"{slug}_brief.md",
                mime="text/markdown",
                width='stretch',
            )
        else:
            st.warning("Markdown file not found.")

    # Download JSON brief
    with col_e2:
        st.markdown("### 🗂️ JSON Brief")
        st.markdown("Structured data for downstream processing.")
        with open(brief_path, encoding="utf-8") as f:
            json_content = f.read()
        st.download_button(
            label="Download JSON Brief",
            data=json_content,
            file_name=f"{slug}_brief.json",
            mime="application/json",
            width='stretch',
        )

    # Download extractions
    with col_e3:
        st.markdown("### 📊 Raw Extractions")
        st.markdown("All paper extractions as JSON.")
        extraction_path = get_extraction_for_brief(brief_path)
        if extraction_path and Path(extraction_path).exists():
            with open(extraction_path, encoding="utf-8") as f:
                ext_content = f.read()
            st.download_button(
                label="Download Extractions",
                data=ext_content,
                file_name=f"{slug}_extractions.json",
                mime="application/json",
                width='stretch',
            )
        else:
            st.warning("Extraction file not found.")

    st.markdown("---")

    # Brief preview
    st.markdown("### Brief Preview")
    st.markdown(
        f"**Question:** {brief_data.get('product_question', '')}"
    )
    st.markdown(
        f"**Generated:** {brief_data.get('generated_at', '')[:10]}"
    )
    st.markdown(
        f"**Model:** {brief_data.get('model_provider', '')}"
    )
    st.markdown(
        f"**Papers reviewed:** "
        f"{brief_data.get('total_papers_reviewed', 0)}"
    )
    st.markdown(
        f"**Evidence strength:** "
        f"{brief_data.get('evidence_strength', '').upper()}"
    )

    st.markdown("---")
    st.markdown("### Raw JSON")
    st.json(brief_data)


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    result = render_sidebar()
    page = result[0]

    if page == "🚀 Run Pipeline":
        render_run_pipeline()
    elif page == "📋 Evidence Brief":
        render_evidence_brief()
    elif page == "🔍 Paper Explorer":
        render_paper_explorer()
    elif page == "📥 Export":
        render_export()


if __name__ == "__main__":
    main()