"""Streamlit UI for Résumé–JD Match & Tailoring Copilot (themed, v5)."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.document_processor import process_resume
from src.embedding_indexer import load_or_build_index, retrieve
from src.rag_chain import run_analysis

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}

# Score-band visual palettes (band label -> colors)
SCORE_BANDS = {
    "strong": {"label": "Strong Fit", "accent": "#10B981", "bg": "#ECFDF5", "fg": "#065F46"},
    "moderate": {"label": "Moderate Fit · Tailor Résumé", "accent": "#F59E0B", "bg": "#FFFBEB", "fg": "#92400E"},
    "weak": {"label": "Weak Fit · Major Gaps", "accent": "#EF4444", "bg": "#FEF2F2", "fg": "#991B1B"},
}

PRIORITY_STYLES = {
    "High": {"bg": "#FEE2E2", "fg": "#B91C1C", "bar": "#EF4444"},
    "Medium": {"bg": "#FEF3C7", "fg": "#B45309", "bar": "#F59E0B"},
    "Low": {"bg": "#E0E7FF", "fg": "#3730A3", "bar": "#6366F1"},
}

TRACKER_PATH = Path("outputs") / "application_tracker.csv"
TRACKER_FIELDS = [
    "timestamp",
    "company",
    "role_title",
    "status",
    "match_score",
    "resume_name",
    "jd_preview",
]

APPLICATION_STATUSES = [
    "Saved",
    "Applied",
    "OA",
    "Interview",
    "Offer",
    "Rejected",
]


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
        .block-container { max-width: 1160px; padding-top: 1.5rem; padding-bottom: 3rem; }

        /* Hide Streamlit chrome for a cleaner product feel */
        #MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }

        /* ---------- Hero banner ---------- */
        .hero {
            background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #9333EA 100%);
            border-radius: 18px; padding: 30px 34px; margin-bottom: 22px;
            box-shadow: 0 12px 30px rgba(79,70,229,.28);
        }
        .hero h1 { color: #fff; font-size: 1.9rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing:-.02em; }
        .hero p { color: #EDE9FE; font-size: 1.02rem; margin: 0; max-width: 760px; line-height:1.5; }
        .hero .pills { margin-top: 14px; }
        .hero .pill {
            display:inline-block; background: rgba(255,255,255,.16); color:#fff;
            border:1px solid rgba(255,255,255,.28); border-radius: 999px;
            padding: 4px 12px; font-size:.78rem; font-weight:600; margin-right:8px;
        }

        /* ---------- Tabs ---------- */
        .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #E2E8F0; }
        .stTabs [data-baseweb="tab"] {
            height: 46px; padding: 0 20px; background: transparent;
            border-radius: 10px 10px 0 0; font-weight: 600; color:#64748B;
        }
        .stTabs [aria-selected="true"] { background:#EEF2FF; color:#4F46E5 !important; }

        /* ---------- Buttons ---------- */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px; font-weight: 700; border: none;
            padding: .6rem 1.1rem; transition: transform .04s ease, box-shadow .2s ease;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(120deg,#4F46E5,#7C3AED); color:#fff;
            box-shadow: 0 6px 16px rgba(79,70,229,.32);
        }
        .stButton > button[kind="primary"]:hover { box-shadow: 0 10px 22px rgba(79,70,229,.42); transform: translateY(-1px); }

        /* ---------- Score hero ---------- */
        .score-wrap { display:flex; align-items:center; gap:26px; padding:24px 26px;
            border-radius:16px; border:1px solid #E2E8F0; box-shadow:0 4px 18px rgba(15,23,42,.06); }
        .score-ring { width:118px; height:118px; border-radius:50%; display:grid; place-items:center; flex:none; }
        .score-ring-inner { width:92px; height:92px; border-radius:50%; background:#fff; display:grid; place-items:center;
            font-size:2rem; font-weight:800; color:#0F172A; }
        .score-ring-inner small { font-size:.7rem; font-weight:600; color:#94A3B8; }
        .score-meta .band { font-size:1.15rem; font-weight:800; margin:0 0 4px 0; }
        .score-meta .rat { color:#475569; font-size:.95rem; margin:0; line-height:1.5; }

        /* ---------- Generic cards ---------- */
        .card { background:#fff; border:1px solid #E2E8F0; border-radius:14px; padding:16px 18px;
            box-shadow:0 2px 10px rgba(15,23,42,.05); margin-bottom:12px; }
        .card .ttl { font-weight:700; color:#0F172A; margin:0 0 4px 0; }
        .card .sub { color:#475569; font-size:.9rem; margin:0; }
        .chip { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:700; }

        /* ---------- Suggestion cards ---------- */
        .sug { background:#fff; border:1px solid #E2E8F0; border-left-width:5px; border-radius:12px;
            padding:16px 18px; margin-bottom:14px; box-shadow:0 2px 10px rgba(15,23,42,.05); }
        .sug .head { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; }
        .sug .sec { font-weight:700; color:#0F172A; font-size:1.02rem; }
        .sug .row { margin:6px 0; color:#334155; font-size:.93rem; line-height:1.5; }
        .sug .row b { color:#0F172A; }
        .sug .refs { color:#94A3B8; font-size:.78rem; margin-top:6px; }

        .section-h { font-size:1.05rem; font-weight:800; color:#0F172A; margin:18px 0 6px 0;
            display:flex; align-items:center; gap:8px; }
        .muted { color:#64748B; font-size:.86rem; }
        [data-testid="stSidebar"] { background:#F8FAFC; border-right:1px solid #E2E8F0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    defaults = {
        "resume_chunks": None,
        "faiss_store": None,
        "resume_name": None,
        "jd_text": "",
        "results": None,
        "analyzing": False,
        "error": None,
        "tracker_saved": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _score_band(score: int) -> dict:
    if score >= 70:
        return SCORE_BANDS["strong"]
    if score >= 50:
        return SCORE_BANDS["moderate"]
    return SCORE_BANDS["weak"]


def _chip(text: str, bg: str, fg: str) -> str:
    return f'<span class="chip" style="background:{bg};color:{fg};">{text}</span>'


def _jd_preview(text: str, limit: int = 160) -> str:
    compact = " ".join((text or "").split())
    return compact[:limit]


def _extract_jd_metadata(text: str) -> tuple[str, str]:
    company = ""
    role = ""
    for line in (text or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        lower = cleaned.lower()
        if lower.startswith("company:"):
            company = cleaned.split(":", 1)[1].strip()
        elif lower.startswith(("job title:", "role:", "title:", "position:")):
            role = cleaned.split(":", 1)[1].strip()
    if not role:
        role = _jd_role_hint(text)
    return company, role


def _auto_tracker_entry(results: dict) -> dict:
    jd_text = st.session_state.get("jd_text", "")
    company, role_title = _extract_jd_metadata(jd_text)
    return {
        "company": company,
        "role_title": role_title,
        "match_score": int(results.get("fit", {}).get("match_score", 0)),
        "resume_name": st.session_state.get("resume_name", ""),
        "jd_preview": _jd_preview(jd_text),
    }


def _jd_role_hint(text: str, limit: int = 80) -> str:
    for line in (text or "").splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:limit]
    return ""


def load_applications() -> list[dict]:
    if not TRACKER_PATH.exists():
        return []
    with TRACKER_PATH.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_application(entry: dict) -> None:
    TRACKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {field: entry.get(field, "") for field in TRACKER_FIELDS}
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    file_exists = TRACKER_PATH.exists()
    with TRACKER_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACKER_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# --------------------------------------------------------------------------- #
# Pipeline (logic unchanged)
# --------------------------------------------------------------------------- #
def run_pipeline(resume_file, jd_text: str) -> dict:
    filename = resume_file.name
    file_bytes = resume_file.getvalue()

    if st.session_state.resume_name != filename:
        chunks = process_resume(file_bytes, filename)
        cache_dir = f".faiss_cache/{filename.replace('.', '_')}"
        store = load_or_build_index(chunks, cache_dir=cache_dir)
        st.session_state.resume_chunks = chunks
        st.session_state.faiss_store = store
        st.session_state.resume_name = filename
    elif st.session_state.faiss_store is None:
        chunks = process_resume(file_bytes, filename)
        cache_dir = f".faiss_cache/{filename.replace('.', '_')}"
        store = load_or_build_index(chunks, cache_dir=cache_dir)
        st.session_state.resume_chunks = chunks
        st.session_state.faiss_store = store

    store = st.session_state.faiss_store
    chunks = st.session_state.resume_chunks
    retrieved = retrieve(store, jd_text, k=5)

    status = st.empty()
    status.info("Step 1/3: Summarizing job requirements…")
    results = run_analysis(jd_text, retrieved, chunks)
    status.empty()
    return results


def export_markdown(results: dict) -> str:
    fit = results.get("fit", {})
    tailoring = results.get("tailoring", {})
    lines = [
        "# Résumé–JD Match & Tailoring Report",
        f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
        "## Job Requirements Summary\n",
        results.get("jd_summary", ""),
        "\n## Match Analysis\n",
        f"**Score:** {fit.get('match_score', 0)}/100\n",
        f"**Rationale:** {fit.get('match_rationale', '')}\n",
        f"**Risk:** {fit.get('risk_level', '')} — {fit.get('risk_explanation', '')}\n",
        "\n### Strong Matches\n",
    ]
    for item in fit.get("strong_matches", []):
        lines.append(
            f"- **{item.get('requirement', '')}** ({item.get('strength', '')}): "
            f"{item.get('evidence', '')}"
        )
    lines.append("\n### Skill Gaps\n")
    for gap in fit.get("skill_gaps", []):
        lines.append(
            f"- **{gap.get('skill', '')}** ({gap.get('risk_level', '')}): "
            f"{gap.get('mitigation', '')}"
        )
    lines.append("\n## Résumé Edit Suggestions\n")
    lines.append(tailoring.get("overall_strategy", ""))
    lines.append("\n")
    for suggestion in tailoring.get("suggestions", []):
        lines.extend(
            [
                f"### {suggestion.get('section', 'Section')} "
                f"({suggestion.get('priority', 'Medium')})",
                f"- **Change:** {suggestion.get('suggested_change', '')}",
                f"- **Rationale:** {suggestion.get('rationale', '')}",
                f"- **Example rewrite:** {suggestion.get('example_rewrite', '')}",
                "",
            ]
        )
    if tailoring.get("do_not_add"):
        lines.append(f"\n**Do not add:** {tailoring['do_not_add']}\n")

    if tailoring.get("development_plan"):
        lines.append("\n## Skill Development Plan\n")
        for item in tailoring["development_plan"]:
            lines.extend(
                [
                    f"### {item.get('skill', 'Skill')} ({item.get('skill_type', 'Skill')})",
                    f"- **Why it matters:** {item.get('why_it_matters', '')}",
                    "- **30-day plan:**",
                ]
            )
            for step in item.get("30_day_plan", []):
                lines.append(f"  - {step}")
            lines.extend(
                [
                    f"- **Portfolio proof:** {item.get('portfolio_proof', '')}",
                    f"- **Resume wording after completion:** {item.get('resume_after_completion', '')}",
                    "",
                ]
            )

    if results.get("warnings"):
        lines.append("\n## Warnings\n")
        for warning in results["warnings"]:
            lines.append(f"- {warning}")
    lines.append("\n## Retrieved Evidence\n")
    lines.append(results.get("evidence_block", ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>📄 Résumé–JD Match &amp; Tailoring Copilot</h1>
          <p>Upload your base résumé, paste a job description, and get a fit score with
          section-specific edit suggestions — grounded in your real experience, never fabricated.</p>
          <div class="pills">
            <span class="pill">RAG + FAISS</span>
            <span class="pill">Evidence-cited</span>
            <span class="pill">No fabrication</span>
            <span class="pill">Application tracker</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tabs() -> None:
    results = st.session_state.get("results")
    if not results:
        return

    fit = results.get("fit", {})
    tailoring = results.get("tailoring", {})
    score = int(fit.get("match_score", 0))
    band = _score_band(score)
    deg = max(0, min(100, score)) * 3.6

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Job Requirements", "🎯 Match Analysis", "✏️ Résumé Edit Suggestions", "📈 Growth Plan"]
    )

    # ---- Tab 1 ----
    with tab1:
        st.markdown(results.get("jd_summary", "_No summary available._"))

    # ---- Tab 2 ----
    with tab2:
        st.markdown(
            f"""
            <div class="score-wrap" style="background:{band['bg']};">
              <div class="score-ring" style="background:conic-gradient({band['accent']} {deg}deg,#E5E7EB 0deg);">
                <div class="score-ring-inner">{score}<br><small>/100</small></div>
              </div>
              <div class="score-meta">
                <p class="band" style="color:{band['fg']};">{band['label']}</p>
                <p class="rat">{fit.get('match_rationale','')}</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if fit.get("confidence_warning"):
            st.warning(fit["confidence_warning"])

        st.write("")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-h">✅ Strong Matches</div>', unsafe_allow_html=True)
            matches = fit.get("strong_matches", [])
            if not matches:
                st.markdown('<p class="muted">None identified.</p>', unsafe_allow_html=True)
            for item in matches:
                strength = item.get("strength", "")
                st.markdown(
                    f'<div class="card"><p class="ttl">{item.get("requirement","")} '
                    f'{_chip(strength, "#DCFCE7", "#166534") if strength else ""}</p>'
                    f'<p class="sub">{item.get("evidence","")}</p></div>',
                    unsafe_allow_html=True,
                )
        with col2:
            st.markdown('<div class="section-h">⚠️ Skill Gaps</div>', unsafe_allow_html=True)
            gaps = fit.get("skill_gaps", [])
            if not gaps:
                st.markdown('<p class="muted">None identified.</p>', unsafe_allow_html=True)
            for gap in gaps:
                risk = gap.get("risk_level", "")
                st.markdown(
                    f'<div class="card"><p class="ttl">{gap.get("skill","")} '
                    f'{_chip(risk, "#FEE2E2", "#991B1B") if risk else ""}</p>'
                    f'<p class="sub">{gap.get("mitigation","")}</p></div>',
                    unsafe_allow_html=True,
                )

        if fit.get("best_experiences_to_emphasize"):
            st.markdown('<div class="section-h">⭐ Experiences to Emphasize</div>', unsafe_allow_html=True)
            for exp in fit["best_experiences_to_emphasize"]:
                st.markdown(f"- {exp}")

        st.markdown(
            f'<p class="muted">Overall risk: <b>{fit.get("risk_level","N/A")}</b> — '
            f'{fit.get("risk_explanation","")}</p>',
            unsafe_allow_html=True,
        )
        with st.expander("📎 Retrieved Résumé Evidence"):
            st.text(results.get("evidence_block", ""))

    # ---- Tab 3 ----
    with tab3:
        st.markdown('<div class="section-h">🧭 Overall Strategy</div>', unsafe_allow_html=True)
        st.write(tailoring.get("overall_strategy", ""))

        suggestions = sorted(
            tailoring.get("suggestions", []),
            key=lambda s: PRIORITY_ORDER.get(s.get("priority", "Low"), 9),
        )
        if not suggestions:
            st.info("No suggestions returned. Try re-running the analysis.")

        for suggestion in suggestions:
            priority = suggestion.get("priority", "Medium")
            ps = PRIORITY_STYLES.get(priority, PRIORITY_STYLES["Medium"])
            refs = suggestion.get("evidence_refs") or []
            refs_html = (
                f'<div class="refs">Evidence: {", ".join(refs)}</div>' if refs else ""
            )
            current = suggestion.get("current_text_or_summary", "")
            current_html = (
                f'<div class="row"><b>Current:</b> {current}</div>' if current else ""
            )
            st.markdown(
                f"""
                <div class="sug" style="border-left-color:{ps['bar']};">
                  <div class="head">
                    <span class="sec">{suggestion.get('section','Section')}</span>
                    {_chip(priority + " priority", ps['bg'], ps['fg'])}
                  </div>
                  {current_html}
                  <div class="row"><b>Suggested change:</b> {suggestion.get('suggested_change','')}</div>
                  <div class="row"><b>Why:</b> {suggestion.get('rationale','')}</div>
                  {refs_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
            rewrite = suggestion.get("example_rewrite", "")
            if rewrite:
                st.markdown('<p class="muted" style="margin:-6px 0 2px 2px;">Example rewrite</p>',
                            unsafe_allow_html=True)
                st.code(rewrite, language=None)

        if tailoring.get("ats_keywords_to_add"):
            st.markdown('<div class="section-h">🔑 ATS Keywords to Add (if accurate)</div>',
                        unsafe_allow_html=True)
            kw = "".join(
                _chip(k, "#EEF2FF", "#4338CA") + " " for k in tailoring["ats_keywords_to_add"]
            )
            st.markdown(f'<div style="line-height:2.1;">{kw}</div>', unsafe_allow_html=True)

        if tailoring.get("sections_to_deemphasize"):
            st.markdown('<div class="section-h">🔽 Sections to De-emphasize</div>',
                        unsafe_allow_html=True)
            for section in tailoring["sections_to_deemphasize"]:
                st.markdown(f"- {section}")

        if tailoring.get("do_not_add"):
            st.error(f"🚫 Do not add: {tailoring['do_not_add']}")

    # ---- Tab 4 ----
    with tab4:
        plan = tailoring.get("development_plan", [])
        if not plan:
            st.info("No development plan returned. Re-run the analysis or review skill gaps manually.")
        for item in plan:
            skill_type = item.get("skill_type", "Skill")
            badge_bg = "#DBEAFE" if str(skill_type).lower().startswith("hard") else "#FCE7F3"
            badge_fg = "#1D4ED8" if str(skill_type).lower().startswith("hard") else "#BE185D"
            st.markdown(
                f'<div class="card"><p class="ttl">{item.get("skill","Skill")} '
                f'{_chip(skill_type, badge_bg, badge_fg)}</p>'
                f'<p class="sub"><b>Why it matters:</b> {item.get("why_it_matters","")}</p></div>',
                unsafe_allow_html=True,
            )
            steps = item.get("30_day_plan", [])
            if steps:
                st.markdown("**30-day plan**")
                for step in steps:
                    st.markdown(f"- {step}")
            if item.get("portfolio_proof"):
                st.markdown(f"**Portfolio proof:** {item['portfolio_proof']}")
            if item.get("resume_after_completion"):
                st.markdown("**Resume wording after completion**")
                st.code(item["resume_after_completion"], language=None)
            st.write("")


def render_application_tracker(results: dict | None) -> None:
    st.divider()
    st.markdown('<div class="section-h">📋 Application Tracker</div>', unsafe_allow_html=True)
    st.caption(
        "Save analyzed roles to your pipeline and track status from saved through offer."
    )

    if results:
        auto = _auto_tracker_entry(results)
        company = auto["company"] or "—"
        role = auto["role_title"] or "—"
        score = auto["match_score"]
        st.markdown("**Save this analysis**")
        st.caption(f"{company} · {role} · Match **{score}**/100")
        with st.form("tracker_form"):
            status = st.selectbox("Status", APPLICATION_STATUSES, index=0)
            submitted = st.form_submit_button("Save to Tracker", type="primary")

        if submitted:
            save_application({**auto, "status": status})
            st.session_state.tracker_saved = True
            st.success(f"Saved to {TRACKER_PATH}")
    else:
        st.info("Run an analysis above to save a role with its match score and JD preview.")

    applications = load_applications()
    st.markdown('<div class="section-h">📊 My Applications</div>', unsafe_allow_html=True)

    if not applications:
        st.markdown(
            '<p class="muted">No applications tracked yet. Analyze a JD and save it here.</p>',
            unsafe_allow_html=True,
        )
    else:
        status_filter = st.multiselect(
            "Filter by status",
            options=APPLICATION_STATUSES,
            default=APPLICATION_STATUSES,
        )
        filtered = [row for row in applications if row.get("status") in status_filter]
        display_rows = [
            {
                "Company": row.get("company", ""),
                "Role": row.get("role_title", ""),
                "Status": row.get("status", ""),
                "Match": row.get("match_score", ""),
                "Résumé": row.get("resume_name", ""),
                "Saved": row.get("timestamp", ""),
            }
            for row in reversed(filtered)
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)

    if TRACKER_PATH.exists():
        st.download_button(
            "⬇️ Download Application Tracker (.csv)",
            data=TRACKER_PATH.read_text(encoding="utf-8"),
            file_name="application_tracker.csv",
            mime="text/csv",
        )


def render_sidebar():
    st.sidebar.markdown("### 📄 Résumé–JD Copilot")
    st.sidebar.caption("Match scoring + edit suggestions + application tracker")
    st.sidebar.divider()
    resume_file = st.sidebar.file_uploader("Upload base résumé", type=["pdf", "txt"])
    if resume_file is not None:
        st.sidebar.success(f"Loaded: {resume_file.name}")
    st.sidebar.divider()
    st.sidebar.markdown(
        '<p class="muted">Suggestions only rephrase or surface your <b>existing</b> experience. '
        'Your résumé file is never auto-edited.</p>',
        unsafe_allow_html=True,
    )
    return resume_file


def main() -> None:
    st.set_page_config(
        page_title="Résumé–JD Match & Tailoring Copilot",
        page_icon="📄",
        layout="wide",
    )
    inject_css()
    init_state()

    render_hero()
    resume_file = render_sidebar()

    jd_text = st.text_area(
        "Paste job description",
        value=st.session_state.jd_text,
        height=220,
        placeholder="Paste the full job posting here…",
    )
    st.session_state.jd_text = jd_text

    can_analyze = resume_file is not None and bool(jd_text.strip())
    if st.session_state.get("error"):
        st.error(st.session_state.error)

    if not can_analyze:
        st.markdown(
            '<p class="muted">⬅️ Upload a résumé and paste a job description to enable analysis.</p>',
            unsafe_allow_html=True,
        )

    if st.button(
        "🔍 Analyze Match & Get Edit Suggestions",
        type="primary",
        disabled=not can_analyze or st.session_state.analyzing,
    ):
        st.session_state.analyzing = True
        st.session_state.error = None
        try:
            with st.spinner("Running 3-step analysis (JD summary → fit score → edit suggestions)…"):
                st.session_state.results = run_pipeline(resume_file, jd_text.strip())
                st.session_state.tracker_saved = False
        except Exception as exc:
            st.session_state.error = str(exc)
            st.session_state.results = None
        finally:
            st.session_state.analyzing = False

    if st.session_state.results:
        st.divider()
        render_tabs()
        md = export_markdown(st.session_state.results)
        st.download_button(
            "⬇️ Download Full Analysis (.md)",
            data=md,
            file_name="resume_jd_analysis.md",
            mime="text/markdown",
        )

    render_application_tracker(st.session_state.get("results"))


if __name__ == "__main__":
    main()
