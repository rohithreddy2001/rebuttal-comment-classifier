import html
import json
import time
from pathlib import Path
from typing import Dict, List

import streamlit as st

from src.engine import RebuttalClassifierEngine

st.set_page_config(
    page_title="Rebuttal Comment Classifier",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Restrained, editorial ink-on-paper palette
POSTURE_STYLES: Dict[str, Dict[str, str]] = {
    "Agree and amend": {"fg": "#1E523A", "bg": "#E9F2EC", "border": "#C2DACB"},
    "Clarify": {"fg": "#1F4463", "bg": "#EBF0F6", "border": "#C5D4E4"},
    "Partial agree": {"fg": "#6B4A14", "bg": "#F7F0E1", "border": "#E3D1AE"},
    "Contest with evidence": {"fg": "#7A2424", "bg": "#F7EAEA", "border": "#DFBFBF"},
}

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_REPORT_PATH = BASE_DIR / "data" / "sample_report.txt"
SAMPLE_NOTES_PATH = BASE_DIR / "data" / "sample_notes.txt"


@st.cache_resource(show_spinner="Loading local CPU model (Qwen 2.5 1.5B Q4_K_M)...")
def load_engine() -> RebuttalClassifierEngine:
    return RebuttalClassifierEngine()


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            /* Page canvas & base ink */
            .stApp,
            [data-testid="stAppViewContainer"],
            [data-testid="stMain"] {
                background-color: #F7F6F2 !important;
                color: #1A1A19 !important;
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
                max-width: 1280px;
            }
            header[data-testid="stHeader"] {
                background: transparent !important;
            }

            /* Masthead */
            .masthead {
                border-bottom: 1.5px solid #1A1A19;
                padding-bottom: 0.9rem;
                margin-bottom: 1.5rem;
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                flex-wrap: wrap;
                gap: 0.75rem;
            }
            .masthead-title {
                font-family: Georgia, "Times New Roman", serif;
                font-size: 1.85rem;
                font-weight: 400;
                letter-spacing: -0.015em;
                color: #1A1A19;
                margin: 0;
            }
            .masthead-meta {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.78rem;
                color: #5C5953;
                letter-spacing: 0.02em;
            }
            .section-kicker {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.72rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #5C5953;
                margin-bottom: 0.45rem;
            }

            /* Widget labels & captions (fixes invisible text in dark-theme browsers) */
            [data-testid="stWidgetLabel"],
            [data-testid="stWidgetLabel"] p,
            [data-testid="stWidgetLabel"] span,
            [data-testid="stWidgetLabel"] label,
            [data-testid="stCaptionContainer"],
            [data-testid="stCaptionContainer"] p {
                color: #3D3A35 !important;
            }

            /* File uploader dropzone & Upload button */
            [data-testid="stFileUploaderDropzone"] {
                background-color: #FFFFFF !important;
                border: 1px dashed #B8B3A8 !important;
                border-radius: 2px !important;
                color: #1A1A19 !important;
            }
            [data-testid="stFileUploaderDropzone"] div,
            [data-testid="stFileUploaderDropzone"] span,
            [data-testid="stFileUploaderDropzone"] small {
                color: #4A4742 !important;
            }
            [data-testid="stFileUploaderDropzone"] svg {
                fill: #4A4742 !important;
                color: #4A4742 !important;
            }
            [data-testid="stFileUploaderDropzone"] button {
                background-color: #EFECE6 !important;
                color: #1A1A19 !important;
                border: 1px solid #C5C0B6 !important;
                border-radius: 2px !important;
            }
            [data-testid="stFileUploaderDropzone"] button:hover {
                background-color: #E3DFD7 !important;
                border-color: #1A1A19 !important;
            }
            [data-testid="stFileUploaderDropzone"] button span,
            [data-testid="stFileUploaderDropzone"] button p {
                color: #1A1A19 !important;
            }
            [data-testid="stFileUploaderFile"] {
                background-color: #FFFFFF !important;
                border: 1px solid #D9D6CE !important;
                border-radius: 2px !important;
                color: #1A1A19 !important;
            }
            [data-testid="stFileUploaderFile"] * {
                color: #1A1A19 !important;
            }

            /* Text areas */
            .stTextArea textarea {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
                font-size: 0.84rem !important;
                background-color: #FFFFFF !important;
                color: #1A1A19 !important;
                border: 1px solid #CFCBC2 !important;
                border-radius: 2px !important;
                caret-color: #1A1A19 !important;
            }
            .stTextArea textarea::placeholder {
                color: #827D74 !important;
            }

            /* Tabs (fixes invisible Raw JSON tab) */
            [data-testid="stTabs"] [role="tablist"] {
                border-bottom: 1px solid #D9D6CE !important;
                gap: 1.25rem;
            }
            button[data-baseweb="tab"] {
                background: transparent !important;
                color: #5C5953 !important;
                padding-bottom: 0.45rem !important;
            }
            button[data-baseweb="tab"] p,
            button[data-baseweb="tab"] span {
                color: #5C5953 !important;
                font-weight: 500 !important;
            }
            button[data-baseweb="tab"]:hover p,
            button[data-baseweb="tab"]:hover span {
                color: #1A1A19 !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] p,
            button[data-baseweb="tab"][aria-selected="true"] span {
                color: #1A1A19 !important;
                font-weight: 600 !important;
            }
            [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
                background-color: #1A1A19 !important;
            }

            /* Multiselect dropdowns (fixes dark filter boxes) */
            [data-baseweb="select"] > div {
                background-color: #FFFFFF !important;
                border: 1px solid #CFCBC2 !important;
                border-radius: 2px !important;
                color: #1A1A19 !important;
            }
            [data-baseweb="select"] input,
            [data-baseweb="select"] div,
            [data-baseweb="select"] span {
                color: #1A1A19 !important;
            }
            [data-baseweb="select"] svg {
                fill: #4A4742 !important;
                color: #4A4742 !important;
            }
            [data-baseweb="tag"] {
                background-color: #EFECE6 !important;
                color: #1A1A19 !important;
                border: 1px solid #CFCBC2 !important;
                border-radius: 2px !important;
            }
            [data-baseweb="popover"],
            [data-baseweb="popover"] ul,
            [role="listbox"] {
                background-color: #FFFFFF !important;
                border: 1px solid #CFCBC2 !important;
                color: #1A1A19 !important;
            }
            [role="option"] {
                background-color: #FFFFFF !important;
                color: #1A1A19 !important;
            }
            [role="option"]:hover,
            [role="option"][aria-selected="true"] {
                background-color: #EFECE6 !important;
                color: #1A1A19 !important;
            }

            /* Buttons */
            .stButton > button[kind="primary"] {
                background-color: #1A1A19 !important;
                color: #F7F6F2 !important;
                border: 1px solid #1A1A19 !important;
                border-radius: 2px !important;
                font-weight: 500 !important;
            }
            .stButton > button[kind="primary"] * {
                color: #F7F6F2 !important;
            }
            .stButton > button[kind="primary"]:hover {
                background-color: #33322F !important;
                border-color: #33322F !important;
            }
            .stButton > button[kind="secondary"],
            .stDownloadButton > button {
                background-color: #FFFFFF !important;
                color: #1A1A19 !important;
                border: 1px solid #CFCBC2 !important;
                border-radius: 2px !important;
            }
            .stButton > button[kind="secondary"] *,
            .stDownloadButton > button * {
                color: #1A1A19 !important;
            }
            .stButton > button[kind="secondary"]:hover,
            .stDownloadButton > button:hover {
                background-color: #EFECE6 !important;
                border-color: #1A1A19 !important;
            }

            /* JSON code block */
            [data-testid="stCodeBlock"] pre {
                background-color: #FFFFFF !important;
                border: 1px solid #D9D6CE !important;
                border-radius: 2px !important;
                color: #1A1A19 !important;
            }
            [data-testid="stCodeBlock"] code,
            [data-testid="stCodeBlock"] span {
                color: #1A1A19 !important;
            }

            /* Summary strip */
            .metric-strip {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0;
                border: 1px solid #D9D6CE;
                background-color: #FFFFFF;
                margin-bottom: 1.25rem;
            }
            .metric-cell {
                padding: 0.75rem 0.9rem;
                border-right: 1px solid #E6E3DC;
            }
            .metric-cell:last-child {
                border-right: none;
            }
            .metric-label {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.68rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: #5C5953;
                margin-bottom: 0.25rem;
            }
            .metric-value {
                font-family: Georgia, "Times New Roman", serif;
                font-size: 1.45rem;
                color: #1A1A19;
                line-height: 1.1;
            }

            /* Comment cards */
            .comment-card {
                background: #FFFFFF;
                border: 1px solid #D9D6CE;
                padding: 1rem 1.15rem;
                margin-bottom: 0.75rem;
            }
            .card-head {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                flex-wrap: wrap;
                margin-bottom: 0.6rem;
                padding-bottom: 0.5rem;
                border-bottom: 1px solid #EFECE6;
            }
            .card-meta {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.76rem;
                color: #4A4742;
            }
            .posture-tag {
                font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
                font-size: 0.75rem;
                font-weight: 600;
                padding: 0.2rem 0.55rem;
                border-radius: 2px;
                border: 1px solid transparent;
                white-space: nowrap;
            }
            .comment-quote {
                font-family: Georgia, "Times New Roman", serif;
                font-size: 0.98rem;
                line-height: 1.5;
                color: #1A1A19;
                margin: 0 0 0.65rem 0;
                padding-left: 0.75rem;
                border-left: 2px solid #C9C5BC;
            }
            .card-reason {
                font-size: 0.87rem;
                line-height: 1.45;
                color: #44413C;
                display: flex;
                justify-content: space-between;
                gap: 1rem;
                align-items: baseline;
                flex-wrap: wrap;
            }
            .conf-value {
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.76rem;
                color: #5C5953;
                white-space: nowrap;
            }
            .empty-state {
                border: 1px dashed #B8B3A8;
                padding: 2.25rem 1.5rem;
                color: #5C5953;
                font-size: 0.92rem;
                background: #FFFFFF;
            }

            @media (max-width: 900px) {
                .metric-strip {
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_comment_card(item: Dict) -> None:
    posture = item["posture"]
    style = POSTURE_STYLES.get(
        posture, {"fg": "#1A1A19", "bg": "#EFECE6", "border": "#D9D6CE"}
    )
    reviewer = html.escape(str(item["reviewer"]))
    text = html.escape(str(item["text"]))
    reason = html.escape(str(item["reason"]))
    confidence = f"{float(item['confidence']):.2f}"
    span = f"{item['start']}:{item['end']}"

    st.markdown(
        f"""
        <div class="comment-card">
            <div class="card-head">
                <div class="card-meta">#{item['id']} &nbsp;&middot;&nbsp; {reviewer} &nbsp;&middot;&nbsp; span {span}</div>
                <span class="posture-tag" style="color:{style['fg']}; background:{style['bg']}; border-color:{style['border']};">
                    {html.escape(posture)}
                </span>
            </div>
            <p class="comment-quote">{text}</p>
            <div class="card-reason">
                <span>{reason}</span>
                <span class="conf-value">confidence {confidence}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_strip(results: List[Dict], elapsed: float) -> None:
    counts = {p: 0 for p in POSTURE_STYLES}
    for row in results:
        if row["posture"] in counts:
            counts[row["posture"]] += 1

    agree_count = counts["Agree and amend"]
    clarify_count = counts["Clarify"]
    partial_count = counts["Partial agree"]
    contest_count = counts["Contest with evidence"]
    contest_color = "#7A2424" if contest_count else "#1A1A19"

    markup = f"""
        <div class="metric-strip">
            <div class="metric-cell">
                <div class="metric-label">Comments</div>
                <div class="metric-value">{len(results)}</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Runtime</div>
                <div class="metric-value">{elapsed:.1f}s</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Agree &amp; Amend</div>
                <div class="metric-value">{agree_count}</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Clarify / Partial</div>
                <div class="metric-value">{clarify_count} / {partial_count}</div>
            </div>
            <div class="metric-cell">
                <div class="metric-label">Contest</div>
                <div class="metric-value" style="color:{contest_color};">
                    {contest_count}
                </div>
            </div>
        </div>
    """
    st.markdown(markup, unsafe_allow_html=True)


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="masthead">
            <h1 class="masthead-title">Rebuttal Comment Classifier</h1>
            <div class="masthead-meta">Qwen 2.5 1.5B &middot; Q4_K_M &middot; CPU local inference</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "report_text" not in st.session_state:
        st.session_state["report_text"] = ""
    if "notes_text" not in st.session_state:
        st.session_state["notes_text"] = ""
    if "results" not in st.session_state:
        st.session_state["results"] = None
    if "elapsed" not in st.session_state:
        st.session_state["elapsed"] = 0.0

    col_in, col_out = st.columns([1.0, 1.35], gap="large")

    with col_in:
        st.markdown('<div class="section-kicker">Input Report</div>', unsafe_allow_html=True)

        action_a, action_b = st.columns([1, 1])
        with action_a:
            if st.button("Load sample report", use_container_width=True, type="secondary"):
                if SAMPLE_REPORT_PATH.is_file():
                    st.session_state["report_text"] = SAMPLE_REPORT_PATH.read_text(encoding="utf-8-sig")
                if SAMPLE_NOTES_PATH.is_file():
                    st.session_state["notes_text"] = SAMPLE_NOTES_PATH.read_text(encoding="utf-8-sig")
                st.rerun()
        with action_b:
            if st.button("Clear input", use_container_width=True, type="secondary"):
                st.session_state["report_text"] = ""
                st.session_state["notes_text"] = ""
                st.session_state["results"] = None
                st.rerun()

        report_file = st.file_uploader(
            "Upload report (.txt)",
            type=["txt"],
            key="report_upload",
        )
        if report_file is not None:
            st.session_state["report_text"] = report_file.getvalue().decode("utf-8-sig")

        report_input = st.text_area(
            "Peer-review report",
            height=290,
            key="report_text",
            placeholder="Paste editor letter and reviewer comments here...",
            label_visibility="collapsed",
        )

        st.markdown(
            '<div class="section-kicker" style="margin-top:0.85rem;">Author Notes (Optional)</div>',
            unsafe_allow_html=True,
        )
        notes_file = st.file_uploader(
            "Upload author notes (.txt)",
            type=["txt"],
            key="notes_upload",
        )
        if notes_file is not None:
            st.session_state["notes_text"] = notes_file.getvalue().decode("utf-8-sig")

        notes_input = st.text_area(
            "Author notes",
            height=110,
            key="notes_text",
            placeholder="Evidence the authors can show. Leave blank if none.",
            label_visibility="collapsed",
        )

        st.caption(
            "Guardrail: if author notes are empty, any Contest with evidence prediction is automatically downgraded to Clarify."
        )

        run_clicked = st.button("Classify report", type="primary", use_container_width=True)

        if run_clicked:
            if not report_input.strip():
                st.warning("Provide a peer-review report before running classification.")
            else:
                engine = load_engine()
                with st.spinner("Running local CPU inference..."):
                    t0 = time.time()
                    results = engine.classify_report(report_input, notes_input or None)
                    st.session_state["elapsed"] = time.time() - t0
                    st.session_state["results"] = results

    with col_out:
        st.markdown('<div class="section-kicker">Classification Output</div>', unsafe_allow_html=True)
        results = st.session_state["results"]

        if results is None:
            st.markdown(
                """
                <div class="empty-state">
                    Paste a peer-review report (or load the sample) and run classification to inspect
                    reviewer attributions, exact character spans, posture recommendations, and exportable JSON.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not results:
            st.info("No actionable comments were extracted from the input text.")
        else:
            render_summary_strip(results, st.session_state["elapsed"])

            tab_cards, tab_json = st.tabs(["Comments", "Raw JSON"])

            with tab_cards:
                reviewers = sorted({row["reviewer"] for row in results})
                postures = list(POSTURE_STYLES.keys())

                f1, f2 = st.columns(2)
                with f1:
                    sel_reviewers = st.multiselect(
                        "Filter by reviewer",
                        options=reviewers,
                        default=[],
                        placeholder="All reviewers",
                    )
                with f2:
                    sel_postures = st.multiselect(
                        "Filter by posture",
                        options=postures,
                        default=[],
                        placeholder="All postures",
                    )

                filtered = [
                    row
                    for row in results
                    if (not sel_reviewers or row["reviewer"] in sel_reviewers)
                    and (not sel_postures or row["posture"] in sel_postures)
                ]

                if not filtered:
                    st.info("No comments match the selected filters.")
                else:
                    for item in filtered:
                        render_comment_card(item)

            with tab_json:
                json_text = json.dumps(results, indent=2, ensure_ascii=False)
                st.download_button(
                    label="Download out.json",
                    data=json_text.encode("utf-8"),
                    file_name="out.json",
                    mime="application/json",
                )
                st.code(json_text, language="json")


if __name__ == "__main__":
    main()