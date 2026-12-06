"""SmartMatch: Semantic Resume-to-Job Matcher & Skill-Gap Analyzer (Streamlit App)."""

from __future__ import annotations

import html
import json
import re
import pandas as pd
import streamlit as st

from src.extractor import ExtractionResult, extract_from_plain_text, extract_text_from_pdf
from src.job_classifier import classify_role
from src.ner_skills import analyze_skill_gap, extract_entities_and_skills
from src.preprocessor import preprocess_text
from src.sample_data import SAMPLE_SCENARIOS, generate_sample_pdf_bytes
from src.scraper import (
    append_job_to_dataset,
    append_jobs_to_dataset,
    ensure_jobs_dataset,
    scrape_job_posting,
    scrape_jobs_by_role,
)
from src.semantic_matcher import (
    compute_semantic_match,
    load_embedding_model,
    recommend_jobs_from_dataset,
)
from src.ui_components import (
    build_category_coverage_chart,
    build_horizontal_bar,
    build_score_comparison_chart,
    inject_custom_css,
    render_kpi_card,
    render_score_ring_svg,
    render_skill_pills,
)
from src.vectorizers import analyze_bow_and_tfidf

st.set_page_config(
    page_title="SmartMatch · Semantic Resume & Skill-Gap Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_custom_css()


@st.cache_resource(show_spinner="Loading all-MiniLM-L6-v2 embedding model...")
def get_cached_embedder():
    return load_embedding_model("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def get_cached_spacy():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _evaluate_ats_readiness(text: str, res_prep, res_profile) -> tuple[float, list[tuple[str, bool, str]]]:
    """Compute ATS Resume Readiness score & section/impact checklist."""
    lower = (text or "").lower()
    checks = [
        ("Contact & Links (Email / GitHub)", bool(res_prep.emails_found or res_prep.urls_found), "Include email + GitHub/LinkedIn URL"),
        ("Core Sections (Experience & Education)", ("experience" in lower and "education" in lower), "Use standard 'Experience' & 'Education' headings"),
        ("Dedicated Skills Section", ("skills" in lower or len(res_profile.all_skills) >= 5), "List technical skills explicitly for ATS"),
        ("Quantified Impact Metrics (% / numbers)", bool(re.search(r"\b\d+%|\b\d+\+|\b\d+x\b", text or "")), "Add measurable metrics (e.g. 'reduced latency by 42%')"),
        ("Optimal Length (120–1000 words)", 120 <= len((text or "").split()) <= 1000, "Keep resume concise and scannable (1–2 pages)"),
    ]
    passed = sum(1 for _, ok, _ in checks if ok)
    return round((passed / len(checks)) * 100, 1), checks


_SKILL_ROADMAP_HINTS = {
    "Docker": "Containerize a FastAPI/Streamlit ML app with a multi-stage Dockerfile.",
    "Kubernetes": "Deploy a containerized inference service locally using Minikube or Kind.",
    "ONNX": "Export a PyTorch model via torch.onnx.export and benchmark onnxruntime latency.",
    "TFLite / Edge AI": "Convert a trained classifier to .tflite with INT8 post-training quantization.",
    "TensorRT": "Optimize a transformer/CNN for FP16/INT8 GPU inference with TensorRT.",
    "AWS": "Deploy a model endpoint on AWS Lambda or SageMaker + S3 storage.",
    "CI/CD": "Add a GitHub Actions workflow running pytest automatically on push.",
    "Apache Spark": "Build a PySpark feature-engineering job on a sample text/CSV dataset.",
    "Pinecone": "Index document embeddings in Pinecone or FAISS for hybrid semantic retrieval.",
    "FastAPI": "Wrap your NLP scorer in a typed FastAPI /predict REST endpoint.",
}


def _build_markdown_report(
    res_ext: ExtractionResult,
    res_profile,
    jd_profile,
    gap_report,
    lexical_report,
    sem_report,
    res_cls,
) -> str:
    lines = [
        "# SmartMatch — Candidate Fit & Skill-Gap Report",
        "",
        f"## Verdict: **{sem_report.match_verdict}** ({sem_report.composite_score_pct}%)",
        "",
        "### NLP Score Breakdown",
        f"- **Semantic Similarity (all-MiniLM-L6-v2):** {sem_report.semantic_score_pct}%",
        f"- **Skill Dictionary Coverage:** {gap_report.skill_coverage_pct}%",
        f"- **TF-IDF Cosine Similarity:** {lexical_report.tfidf_similarity_pct}%",
        f"- **Bag-of-Words (BoW) Cosine:** {lexical_report.bow_similarity_pct}%",
        f"- **Jaccard Token Overlap:** {lexical_report.jaccard_similarity_pct}%",
        f"- **ML Predicted Role:** {res_cls.predicted_category} ({res_cls.confidence_pct}% confidence)",
        "",
        "### Candidate Profile",
        f"- **Estimated Experience:** {res_profile.years_of_experience or 'Not specified'} yrs (JD Requires: {jd_profile.years_of_experience or 'Not specified'} yrs)",
        f"- **Education:** {', '.join(res_profile.education_degrees) or 'Not detected'}",
        f"- **Extraction Engine:** {res_ext.engine_used} ({res_ext.word_count} words)",
        "",
        f"### Matched Skills ({len(gap_report.matched_skills)})",
        ", ".join(gap_report.matched_skills) or "None",
        "",
        f"### Missing Skills ({len(gap_report.missing_skills)})",
        ", ".join(gap_report.missing_skills) or "None",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Pipeline Settings")
    pdf_engine = st.selectbox(
        "PDF Extraction Engine",
        ["auto", "pymupdf", "pdfplumber"],
        format_func=lambda x: {
            "auto": "Auto (PyMuPDF + pdfplumber fallback)",
            "pymupdf": "PyMuPDF (fitz)",
            "pdfplumber": "pdfplumber",
        }[x],
    )
    remove_stopwords = st.toggle("Remove Stopwords", value=True)
    apply_lemmatization = st.toggle("Apply Lemmatization", value=True)
    ngram_max = st.radio("N-gram Range", [1, 2], index=1, format_func=lambda x: "Unigrams (1,1)" if x == 1 else "Unigrams + Bigrams (1,2)")

    st.divider()
    st.markdown("### Composite Score Weights")
    w_sem = st.slider("Semantic Embedding Weight", 0.1, 0.8, 0.55, 0.05)
    w_skill = st.slider("Skill Coverage Weight", 0.1, 0.6, 0.25, 0.05)
    w_tfidf = st.slider("TF-IDF Lexical Weight", 0.05, 0.5, 0.20, 0.05)
    total_w = w_sem + w_skill + w_tfidf
    norm_weights = (w_sem / total_w, w_skill / total_w, w_tfidf / total_w)


# ---------------------------------------------------------------------------
# NOVA-Style Sage-Glass Hero ("YOUR JOB MATCH")
# ---------------------------------------------------------------------------
jobs_df = ensure_jobs_dataset()
st.markdown(
    f"""
    <div class="nv-hero">
        <div class="nv-topbar">
            <div class="nv-logo">SMARTMATCH <span class="nv-ai-pill">AI · Powered</span></div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:rgba(255,255,255,0.78);">
                all-MiniLM-L6-v2 &nbsp;·&nbsp; spaCy NER &nbsp;·&nbsp; BoW &amp; TF-IDF &nbsp;·&nbsp; BeautifulSoup
            </div>
        </div>
        <div class="nv-hero-grid">
            <div>
                <h1>SmartMatch</h1>
                <p style="font-size:1.05rem;font-weight:600;color:#D9FF66;margin:0.35rem 0 0 0;">
                    Semantic Resume-to-Job Matcher &amp; Skill-Gap Analyzer
                </p>
                <p>
                    Upload a PDF resume and paste or scrape any job description. We extract skills,
                    clean text, classify roles, and score semantic fit with <code>all-MiniLM-L6-v2</code>.
                </p>
            </div>
            <div class="nv-glass-stack">
                <div class="nv-glass">
                    <div class="nv-glass-lbl">Text Mining</div>
                    <div class="nv-glass-val">5 Stages</div>
                    <div style="font-size:0.71rem;color:rgba(255,255,255,0.72);margin-top:0.2rem;">Token · Stop · Stem · Lemma</div>
                </div>
                <div class="nv-glass">
                    <div class="nv-glass-lbl">Scoring Engine</div>
                    <div class="nv-glass-val">Cosine</div>
                    <div style="font-size:0.71rem;color:#D9FF66;margin-top:0.2rem;">Semantic + TF-IDF + BoW</div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Quick-Load Presets & Input Workspace
# ---------------------------------------------------------------------------
scenario_names = ["Custom Input (Upload PDF / Paste Text)"] + list(SAMPLE_SCENARIOS.keys())

st.caption("Quick-Load Demo Presets")
p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1.1, 1.05, 1.05, 1.05, 1.45])
if "scenario_selector" not in st.session_state:
    st.session_state.scenario_selector = scenario_names[1]
with p_col1:
    if st.button("Samsung NLP", width="stretch"):
        st.session_state.scenario_selector = scenario_names[1]
        st.session_state.pop("auto_jd_text", None)
with p_col2:
    if st.button("ML Skill-Gap", width="stretch"):
        st.session_state.scenario_selector = scenario_names[2]
        st.session_state.pop("auto_jd_text", None)
with p_col3:
    if st.button("CSE SDE-1", width="stretch"):
        st.session_state.scenario_selector = scenario_names[3]
        st.session_state.pop("auto_jd_text", None)
with p_col4:
    if st.button("AI/ML Intern", width="stretch"):
        st.session_state.scenario_selector = scenario_names[4]
        st.session_state.pop("auto_jd_text", None)
with p_col5:
    selected_scenario = st.selectbox(
        "Scenario",
        scenario_names,
        key="scenario_selector",
        label_visibility="collapsed",
    )

default_resume = ""
default_jd = ""
if selected_scenario in SAMPLE_SCENARIOS:
    default_resume = SAMPLE_SCENARIOS[selected_scenario]["resume"]
    default_jd = SAMPLE_SCENARIOS[selected_scenario]["jd"]

col_in_left, col_in_right = st.columns(2, gap="large")

with col_in_left:
    with st.container(border=True):
        st.markdown("##### Candidate Resume")
        uploaded_pdf = st.file_uploader("Upload PDF or TXT Resume", type=["pdf", "txt"])
        if default_resume and not uploaded_pdf:
            try:
                sample_pdf = generate_sample_pdf_bytes(default_resume)
                st.download_button(
                    "Download Demo Resume as PDF",
                    data=sample_pdf,
                    file_name="demo_resume.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
            except Exception:
                pass
        resume_text_input = st.text_area(
            "Or paste Resume text",
            value=default_resume,
            height=220,
            placeholder="Paste candidate resume text here or upload a PDF above...",
        )

with col_in_right:
    with st.container(border=True):
        st.markdown("##### Target Job Description")
        job_source = st.radio(
            "Job Source",
            ["Scenario / Paste Text", "Scrape Role (Live)", "Scrape Job URL", "Structured CSV Dataset"],
            horizontal=True,
            label_visibility="collapsed",
        )
        active_source_url = ""
        if job_source == "Scenario / Paste Text":
            if st.button("Auto-Match Best Job Description for Resume", width="stretch"):
                if resume_text_input.strip():
                    auto_recs = recommend_jobs_from_dataset(
                        resume_text=resume_text_input,
                        resume_skills=extract_entities_and_skills(resume_text_input).all_skills,
                        jobs_df=jobs_df,
                        model=get_cached_embedder(),
                        top_k=1,
                    )
                    if auto_recs:
                        best = auto_recs[0]
                        matched_row = jobs_df[jobs_df["job_title"] == best["job_title"]].iloc[0]
                        st.session_state["auto_jd_text"] = (
                            f"{matched_row['job_title']} at {matched_row['company']} ({matched_row['location']})\n"
                            f"Experience: {matched_row['experience_required']}\n"
                            f"Skills: {matched_row['skills']}\n\n{matched_row['description']}"
                        )
                        st.session_state["auto_jd_url"] = str(matched_row.get("source_url", ""))
                        st.success(f"Auto-matched JD: {matched_row['job_title']} ({best['overall_match_pct']}% fit)")
                else:
                    st.warning("Upload or paste a resume first to auto-match a job description.")
            jd_value = st.session_state.get("auto_jd_text", default_jd)
            if not active_source_url:
                active_source_url = st.session_state.get("auto_jd_url", "")
        elif job_source == "Scrape Role (Live)":
            rc1, rc2 = st.columns([2.5, 1])
            with rc1:
                target_role_input = st.text_input(
                    "Enter Target Role",
                    placeholder="e.g., NLP Engineer, Machine Learning, Python...",
                    label_visibility="collapsed",
                )
            with rc2:
                scrape_role_btn = st.button("Scrape Role", width="stretch")

            if scrape_role_btn:
                if not target_role_input.strip():
                    st.warning("Enter a role name first.")
                else:
                    try:
                        with st.spinner(f"Scraping live jobs for '{target_role_input}'..."):
                            scraped_list = scrape_jobs_by_role(target_role_input, max_results=5)
                            if scraped_list:
                                jobs_df = append_jobs_to_dataset(scraped_list)
                                st.session_state["scraped_role_job"] = scraped_list[0]
                                st.success(f"Scraped {len(scraped_list)} jobs and saved URLs to CSV.")
                            else:
                                st.warning("No live results returned. Try 'Python' or 'Machine Learning'.")
                    except Exception as exc:
                        st.error(f"Live scrape failed: {exc}")

            if "scraped_role_job" in st.session_state:
                s_job = st.session_state["scraped_role_job"]
                active_source_url = s_job.get("source_url", "")
                jd_value = (
                    f"{s_job['job_title']} at {s_job['company']} ({s_job['location']})\n"
                    f"Experience: {s_job['experience_required']}\n"
                    f"Skills: {s_job['skills']}\n\n{s_job['description']}"
                )
            else:
                jd_value = default_jd
        elif job_source == "Scrape Job URL":
            uc1, uc2 = st.columns([2.5, 1])
            with uc1:
                top_scrape_url = st.text_input(
                    "Paste Job URL",
                    placeholder="https://www.python.org/jobs/...",
                    label_visibility="collapsed",
                )
            with uc2:
                scrape_url_btn = st.button("Scrape URL", width="stretch")

            if scrape_url_btn:
                if not top_scrape_url.strip():
                    st.warning("Enter a URL first.")
                else:
                    try:
                        with st.spinner("Scraping job posting with BeautifulSoup..."):
                            scraped_rec = scrape_job_posting(top_scrape_url)
                            jobs_df = append_job_to_dataset(scraped_rec)
                            st.session_state["scraped_url_job"] = scraped_rec
                            st.success(f"Scraped {scraped_rec['job_title']} and saved to CSV.")
                    except Exception as exc:
                        st.error(f"Could not scrape URL: {exc}")

            if "scraped_url_job" in st.session_state:
                u_job = st.session_state["scraped_url_job"]
                active_source_url = u_job.get("source_url", "")
                jd_value = (
                    f"{u_job['job_title']} at {u_job['company']}\n"
                    f"Skills: {u_job['skills']}\n\n{u_job['description']}"
                )
            else:
                jd_value = default_jd
        elif job_source == "Structured CSV Dataset":
            job_options = [f"{row['job_title']} — {row['company']}" for _, row in jobs_df.iterrows()]
            selected_job_idx = st.selectbox("Select Job from CSV", range(len(job_options)), format_func=lambda i: job_options[i], label_visibility="collapsed")
            row = jobs_df.iloc[selected_job_idx]
            active_source_url = str(row.get("source_url", ""))
            jd_value = (
                f"{row['job_title']} at {row['company']} ({row['location']})\n"
                f"Experience: {row['experience_required']}\n"
                f"Skills: {row['skills']}\n\n{row['description']}"
            )
        else:
            jd_value = default_jd

        # Clear auto-matched override when switching scenarios
        if selected_scenario in SAMPLE_SCENARIOS and job_source == "Scenario / Paste Text" and "auto_jd_text" not in st.session_state:
            jd_value = default_jd

        jd_text_input = st.text_area(
            "Job Description Text",
            value=jd_value,
            height=220 if job_source != "Scenario / Paste Text" else 265,
            placeholder="Paste target job description...",
        )
        if active_source_url:
            st.caption(f"Source URL: {active_source_url}")

run_btn = st.button("Run SmartMatch Analysis", type="primary", width="stretch")

if "has_run" not in st.session_state:
    st.session_state.has_run = True if selected_scenario in SAMPLE_SCENARIOS else False
if run_btn:
    st.session_state.has_run = True


# ---------------------------------------------------------------------------
# Execute Pipeline
# ---------------------------------------------------------------------------
if st.session_state.has_run:
    if uploaded_pdf is not None:
        if uploaded_pdf.name.lower().endswith(".pdf"):
            res_ext = extract_text_from_pdf(uploaded_pdf, engine=pdf_engine)
        else:
            res_ext = extract_from_plain_text(uploaded_pdf.read().decode("utf-8", errors="ignore"))
    else:
        res_ext = extract_from_plain_text(resume_text_input)

    jd_ext = extract_from_plain_text(jd_text_input)

    if not res_ext.text.strip() or not jd_ext.text.strip():
        st.warning("Provide both a Resume and a Job Description to run the analysis.")
        st.stop()

    with st.spinner("Analyzing with spaCy NER, BoW/TF-IDF, Logistic Regression, and all-MiniLM-L6-v2..."):
        spacy_nlp = get_cached_spacy()
        embedder = get_cached_embedder()

        res_prep = preprocess_text(res_ext.text, remove_stopwords=remove_stopwords, apply_lemmatization=apply_lemmatization, nlp_model=spacy_nlp)
        jd_prep = preprocess_text(jd_ext.text, remove_stopwords=remove_stopwords, apply_lemmatization=apply_lemmatization, nlp_model=spacy_nlp)

        res_profile = extract_entities_and_skills(res_ext.text, nlp_model=spacy_nlp)
        jd_profile = extract_entities_and_skills(jd_ext.text, nlp_model=spacy_nlp)
        gap_report = analyze_skill_gap(res_profile, jd_profile)

        res_cls = classify_role(res_ext.text)
        jd_cls = classify_role(jd_ext.text)

        lexical_report = analyze_bow_and_tfidf(res_prep.cleaned_text, jd_prep.cleaned_text, ngram_max=ngram_max)

        sem_report = compute_semantic_match(
            resume_text=res_ext.text,
            jd_text=jd_ext.text,
            skill_coverage_pct=gap_report.skill_coverage_pct,
            tfidf_similarity_pct=lexical_report.tfidf_similarity_pct,
            model=embedder,
            weights=norm_weights,
        )
        recommended_jobs = recommend_jobs_from_dataset(
            resume_text=res_ext.text,
            resume_skills=res_profile.all_skills,
            jobs_df=jobs_df,
            model=embedder,
            top_k=len(jobs_df),
        )
        ats_score_pct, ats_checks = _evaluate_ats_readiness(res_ext.text, res_prep, res_profile)

    # Hero Match Score Summary Banner with SVG Ring
    ring_svg = render_score_ring_svg(sem_report.composite_score_pct, "#C8FF29", size=92, label="Fit")
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sm-card" style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1.25rem;padding:1.25rem 1.6rem;">
            <div style="display:flex;align-items:center;gap:1.1rem;">
                {ring_svg}
                <div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;">Composite SmartMatch</div>
                    <div style="margin-top:0.35rem;">
                        <span style="display:inline-block;padding:0.26rem 0.85rem;border-radius:999px;font-size:0.78rem;font-weight:700;background:#C8FF29;color:#0B0C0E;">{sem_report.match_verdict}</span>
                    </div>
                </div>
            </div>
            <div style="display:flex;gap:1.8rem;flex-wrap:wrap;">
                <div><div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:#94A3B8;">SEMANTIC</div><div style="font-size:1.3rem;font-weight:700;color:#C8FF29;">{sem_report.semantic_score_pct}%</div></div>
                <div><div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:#94A3B8;">SKILL COVERAGE</div><div style="font-size:1.3rem;font-weight:700;color:#FFFFFF;">{gap_report.skill_coverage_pct}%</div></div>
                <div><div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:#94A3B8;">TF-IDF / BoW</div><div style="font-size:1.3rem;font-weight:700;color:#CBD5E1;">{lexical_report.tfidf_similarity_pct}% / {lexical_report.bow_similarity_pct}%</div></div>
                <div><div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;color:#94A3B8;">ML ROLE CLASS</div><div style="font-size:1.05rem;font-weight:600;color:#D9FF66;">{html.escape(res_cls.predicted_category)}</div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_skills, tab_mining, tab_lexical, tab_scrape, tab_export = st.tabs(
        [
            "Overview",
            "Skill-Gap & ATS",
            "Text Mining Lab",
            "BoW & TF-IDF",
            "Scraper & Dataset",
            "Method & Export",
        ]
    )

    # TAB 1: Overview
    with tab_overview:
        ov_left, ov_right = st.columns([1.25, 1], gap="large")
        with ov_left:
            with st.container(border=True):
                st.plotly_chart(
                    build_score_comparison_chart(
                        sem_report.semantic_score_pct,
                        gap_report.skill_coverage_pct,
                        lexical_report.tfidf_similarity_pct,
                        lexical_report.bow_similarity_pct,
                        lexical_report.jaccard_similarity_pct,
                    ),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with ov_right:
            res_yrs_str = f"{res_profile.years_of_experience} yrs" if res_profile.years_of_experience is not None else "Not detected"
            jd_yrs_str = f"{jd_profile.years_of_experience}+ yrs" if jd_profile.years_of_experience is not None else "Not specified"
            deg_str = ", ".join(res_profile.education_degrees) or "Not detected"
            fld_str = ", ".join(res_profile.education_fields) or "General"
            orgs_str = ", ".join(res_profile.organizations[:4]) or "None extracted"
            st.markdown(
                f"""
                <div class="sm-card">
                    <div class="sm-card-title">Profile & Entity Summary (spaCy NER)</div>
                    <p style="margin:0.25rem 0;font-size:0.88rem;"><b>Experience:</b> {res_yrs_str} &nbsp;(JD Target: {jd_yrs_str})</p>
                    <p style="margin:0.25rem 0;font-size:0.88rem;"><b>ML Role Fit:</b> {res_cls.predicted_category} ({res_cls.confidence_pct}%)</p>
                    <p style="margin:0.25rem 0;font-size:0.88rem;"><b>Education:</b> {deg_str} — {fld_str}</p>
                    <p style="margin:0.25rem 0;font-size:0.88rem;"><b>Organizations:</b> {orgs_str}</p>
                    <p style="margin:0.25rem 0 0 0;font-size:0.82rem;color:#64748B;">Parser: {res_ext.engine_used} ({res_ext.word_count} words) · ATS Readiness: {ats_score_pct}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Recommended Jobs from Structured Dataset")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            lvl_options = ["All Levels"] + sorted({str(r.get("experience_level", "Mid-Level")) for r in recommended_jobs})
            sel_lvl = st.selectbox("Experience Level", lvl_options)
        with f_col2:
            mode_options = ["All Work Modes"] + sorted({str(r.get("work_mode", "Hybrid")) for r in recommended_jobs})
            sel_mode = st.selectbox("Work Mode", mode_options)

        filtered_recs = [
            r for r in recommended_jobs
            if (sel_lvl == "All Levels" or r.get("experience_level") == sel_lvl)
            and (sel_mode == "All Work Modes" or r.get("work_mode") == sel_mode)
        ]
        if filtered_recs:
            # NOVA-style 3-column Job Match Cards
            top_cards = filtered_recs[:3]
            card_cols = st.columns(len(top_cards), gap="medium")
            for idx, r in enumerate(top_cards):
                with card_cols[idx]:
                    card_ring = render_score_ring_svg(r["overall_match_pct"], "#C8FF29", size=82, label="Match")
                    st.markdown(
                        f"""
                        <div class="nv-job-card">
                            <div style="min-width:0;">
                                <div class="nv-job-title">{html.escape(str(r['job_title']))}</div>
                                <div class="nv-job-comp">{html.escape(str(r['company']))} · {html.escape(str(r.get('location', '')))}</div>
                                <div class="nv-chip-row">
                                    <span class="nv-chip">{html.escape(str(r.get('salary_range', 'Competitive')))}</span>
                                    <span class="nv-chip muted">{html.escape(str(r.get('work_mode', 'Hybrid')))}</span>
                                    <span class="nv-chip muted">{html.escape(str(r.get('experience_level', '')))}</span>
                                </div>
                            </div>
                            {card_ring}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

            rec_df = pd.DataFrame(
                [
                    {
                        "Job Title": r["job_title"],
                        "Company": r["company"],
                        "Level": r.get("experience_level", ""),
                        "Mode": r.get("work_mode", ""),
                        "Salary / Stipend": r.get("salary_range", ""),
                        "Overall Fit (%)": r["overall_match_pct"],
                        "Semantic (%)": r["semantic_pct"],
                        "Skill Match (%)": r["skill_match_pct"],
                        "Missing Skills": ", ".join(r["missing_skills"][:4]) or "None",
                        "Source URL": r.get("source_url", ""),
                    }
                    for r in filtered_recs
                ]
            )
            st.dataframe(
                rec_df,
                width="stretch",
                hide_index=True,
                column_config={"Source URL": st.column_config.LinkColumn("Source URL", display_text="Open Job")},
            )
        else:
            st.info("No jobs match the selected Experience Level and Work Mode filters.")

        st.markdown("#### Semantic Requirement Alignment (all-MiniLM-L6-v2)")
        if sem_report.alignments:
            align_filter = st.radio("Filter Requirements", ["All", "Strong Match", "Partial Match", "Weak / Gap"], horizontal=True)
            filtered_aligns = [a for a in sem_report.alignments if align_filter == "All" or a.status == align_filter]
            align_df = pd.DataFrame(
                [
                    {
                        "Status": a.status,
                        "Similarity (%)": a.similarity_pct,
                        "JD Requirement": a.jd_requirement,
                        "Best Resume Evidence": a.best_resume_evidence,
                    }
                    for a in filtered_aligns
                ]
            )
            st.dataframe(align_df, width="stretch", hide_index=True)
            st.download_button("Download Alignment CSV", data=align_df.to_csv(index=False), file_name="requirement_alignment.csv", mime="text/csv")

    # TAB 2: Skill-Gap & ATS
    with tab_skills:
        s_left, s_right = st.columns(2, gap="large")
        with s_left:
            with st.container(border=True):
                st.markdown(f"##### Matched Skills ({len(gap_report.matched_skills)})")
                if gap_report.matched_by_category:
                    for cat, skills in gap_report.matched_by_category.items():
                        st.caption(cat)
                        render_skill_pills(skills, variant="match")
                else:
                    render_skill_pills([], variant="match", empty_text="No overlapping skills found.")

        with s_right:
            with st.container(border=True):
                st.markdown(f"##### Missing Skills ({len(gap_report.missing_skills)})")
                if gap_report.missing_by_category:
                    for cat, skills in gap_report.missing_by_category.items():
                        st.caption(cat)
                        render_skill_pills(skills, variant="miss")
                else:
                    st.success("Zero skill gaps. Candidate covers 100% of extracted JD skills.")

        with st.container(border=True):
            st.markdown("##### Bonus Candidate Skills")
            render_skill_pills(gap_report.extra_skills, variant="extra", empty_text="No additional skills beyond JD.")

        if gap_report.category_coverage:
            with st.container(border=True):
                st.plotly_chart(build_category_coverage_chart(gap_report.category_coverage), width="stretch", config={"displayModeBar": False})

        a_col, r_col = st.columns(2, gap="large")
        with a_col:
            with st.container(border=True):
                st.markdown(f"##### ATS Resume Readiness Audit ({ats_score_pct}%)")
                for label, ok, tip in ats_checks:
                    badge = "PASS" if ok else "FIX"
                    note = "Verified" if ok else tip
                    st.markdown(f"- **`{badge}`** **{label}** — {note}")
        with r_col:
            with st.container(border=True):
                st.markdown("##### Missing Skill Action Roadmap")
                if gap_report.missing_skills:
                    for sk in gap_report.missing_skills[:5]:
                        hint = _SKILL_ROADMAP_HINTS.get(sk, f"Build a mini-project demonstrating {sk} and quantify results on your resume.")
                        st.markdown(f"- **{sk}:** {hint}")
                else:
                    st.success("All JD skills covered. Focus on quantifying impact in your top projects.")

    # TAB 3: Text Mining Lab
    with tab_mining:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Raw Tokens", str(res_prep.raw_token_count), f"{res_ext.word_count} words")
        with m2:
            render_kpi_card("Clean Lemmas", str(res_prep.clean_token_count), f"{res_prep.noise_reduction_pct}% noise removed", "#C8FF29")
        with m3:
            render_kpi_card("Stopwords Removed", str(len(res_prep.stopwords_removed)), "Unique noise words", "#D9FF66")
        with m4:
            render_kpi_card("Lexical Diversity", str(res_prep.lexical_diversity), f"{res_prep.unique_lemmas} unique lemmas", "#FFFFFF")

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### Stage-by-Stage Preprocessing Pipeline")
        stages_data = [
            ("1. Raw Extracted Text", f"{res_ext.word_count} words", res_ext.text[:360]),
            ("2. Tokenization & Normalization", f"{res_prep.raw_token_count} tokens", " | ".join(res_prep.raw_tokens[:30])),
            ("3. Stopword Removal", f"{len(res_prep.tokens_no_stop)} tokens", " | ".join(res_prep.tokens_no_stop[:30])),
            ("4. Stemming (PorterStemmer)", f"{len(res_prep.stems)} stems", " | ".join(res_prep.stems[:30])),
            ("5. Lemmatization (spaCy / WordNet)", f"{res_prep.clean_token_count} lemmas", " | ".join(res_prep.lemmas[:30])),
        ]
        for stg_title, stg_count, stg_output in stages_data:
            st.markdown(
                f"""
                <div class="sm-card" style="padding:0.85rem 1.1rem;margin-bottom:0.6rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                        <span style="font-weight:700;color:#FFFFFF;font-size:0.9rem;">{stg_title}</span>
                        <span style="background:rgba(200,255,41,0.14);color:#C8FF29;font-weight:700;font-size:0.74rem;padding:0.18rem 0.6rem;border-radius:999px;">{stg_count}</span>
                    </div>
                    <div class="sm-mono">{html.escape(stg_output)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        prep_c1, prep_c2 = st.columns(2, gap="large")
        with prep_c1:
            with st.container(border=True):
                st.markdown(f"##### Stopwords Removed ({len(res_prep.stopwords_removed)} unique)")
                render_skill_pills(res_prep.stopwords_removed[:30], variant="extra", empty_text="Stopword removal disabled")
                st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
                st.markdown("##### POS Tag Distribution")
                render_skill_pills([f"{k}: {v}" for k, v in list(res_prep.pos_distribution.items())[:8]], variant="match", empty_text="No POS tags")
        with prep_c2:
            with st.container(border=True):
                st.markdown("##### Stemming vs Lemmatization Comparison")
                stem_lemma_rows = []
                seen_tok = set()
                for tok, stm, lem in zip(res_prep.tokens_no_stop, res_prep.stems, res_prep.lemmas):
                    if tok not in seen_tok and (tok != stm or tok != lem or stm != lem):
                        seen_tok.add(tok)
                        stem_lemma_rows.append({"Original": tok, "Stem (Porter)": stm, "Lemma": lem})
                    if len(stem_lemma_rows) >= 12:
                        break
                if stem_lemma_rows:
                    st.dataframe(pd.DataFrame(stem_lemma_rows), width="stretch", hide_index=True)
                else:
                    st.info("Tokens already in base form.")

    # TAB 4: BoW & TF-IDF
    with tab_lexical:
        l1, l2 = st.columns(2, gap="large")
        with l1:
            with st.container(border=True):
                st.plotly_chart(build_horizontal_bar(lexical_report.top_resume_tfidf, "Top Resume Terms (TF-IDF)", "#C8FF29", "TF-IDF"), width="stretch", config={"displayModeBar": False})
        with l2:
            with st.container(border=True):
                st.plotly_chart(build_horizontal_bar(lexical_report.top_jd_tfidf, "Top JD Terms (TF-IDF)", "#7B9085", "TF-IDF"), width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("##### High-Impact ATS Keyword Gaps (Missing in Resume)")
            render_skill_pills([t for t, _ in lexical_report.ats_keyword_gaps[:12]], variant="miss", empty_text="No major TF-IDF keyword gaps.")

        st.markdown("#### Bag-of-Words (BoW) & TF-IDF Term Matrix")
        status_filter = st.multiselect("Filter Term Status", ["Matched", "Missing in Resume", "Resume Only"], default=["Matched", "Missing in Resume"])
        filtered_df = lexical_report.bow_comparison_df[lexical_report.bow_comparison_df["Status"].isin(status_filter)]
        st.dataframe(filtered_df, width="stretch", hide_index=True)
        st.download_button("Download BoW & TF-IDF Matrix (CSV)", data=filtered_df.to_csv(index=False), file_name="bow_tfidf_matrix.csv", mime="text/csv")

    # TAB 5: Scraper & Dataset
    with tab_scrape:
        mode_s1, mode_s2 = st.columns(2, gap="large")
        with mode_s1:
            with st.container(border=True):
                st.markdown("##### Scrape Specific Job URL (BeautifulSoup)")
                scrape_url = st.text_input("Job Posting URL", placeholder="https://example.com/jobs/nlp-engineer")
                if st.button("Scrape URL & Save to CSV", width="stretch"):
                    if not scrape_url.strip():
                        st.warning("Enter a valid URL first.")
                    else:
                        try:
                            with st.spinner("Scraping job posting..."):
                                scraped_record = scrape_job_posting(scrape_url)
                                jobs_df = append_job_to_dataset(scraped_record)
                            st.success(f"Scraped {scraped_record['job_title']} and saved to CSV.")
                        except Exception as exc:
                            st.error(f"Could not scrape URL: {exc}")

        with mode_s2:
            with st.container(border=True):
                st.markdown("##### Search & Scrape Live Jobs by Role")
                role_query = st.text_input("Target Role Keyword", placeholder="e.g., NLP, Machine Learning, Python")
                if st.button("Search Role & Save URLs to CSV", width="stretch"):
                    if not role_query.strip():
                        st.warning("Enter a role keyword first.")
                    else:
                        try:
                            with st.spinner(f"Scraping live jobs for '{role_query}'..."):
                                scraped_list = scrape_jobs_by_role(role_query, max_results=5)
                                if scraped_list:
                                    jobs_df = append_jobs_to_dataset(scraped_list)
                                    st.success(f"Scraped {len(scraped_list)} jobs and saved URLs to CSV.")
                                else:
                                    st.warning("No jobs found for that query.")
                        except Exception as exc:
                            st.error(f"Role scrape failed: {exc}")

        st.markdown(f"#### Structured Jobs Dataset (`data/jobs_dataset.csv` · {len(jobs_df)} rows)")
        display_cols = [c for c in ["job_title", "company", "location", "experience_level", "work_mode", "salary_range", "skills", "source_url", "scraped_at"] if c in jobs_df.columns]
        st.dataframe(
            jobs_df[display_cols],
            width="stretch",
            hide_index=True,
            column_config={"source_url": st.column_config.LinkColumn("Scraped Source URL")},
        )

    # TAB 6: Method & Export
    with tab_export:
        md_report = _build_markdown_report(res_ext, res_profile, jd_profile, gap_report, lexical_report, sem_report, res_cls)
        json_payload = {
            "composite_score_pct": sem_report.composite_score_pct,
            "match_verdict": sem_report.match_verdict,
            "semantic_similarity_pct": sem_report.semantic_score_pct,
            "skill_coverage_pct": gap_report.skill_coverage_pct,
            "tfidf_similarity_pct": lexical_report.tfidf_similarity_pct,
            "bow_similarity_pct": lexical_report.bow_similarity_pct,
            "jaccard_similarity_pct": lexical_report.jaccard_similarity_pct,
            "predicted_role": res_cls.predicted_category,
            "matched_skills": gap_report.matched_skills,
            "missing_skills": gap_report.missing_skills,
            "extra_skills": gap_report.extra_skills,
        }
        e1, e2 = st.columns(2)
        with e1:
            st.download_button("Download Executive Report (Markdown)", data=md_report, file_name="smartmatch_report.md", mime="text/markdown", width="stretch")
        with e2:
            st.download_button("Download Structured Data (JSON)", data=json.dumps(json_payload, indent=2), file_name="smartmatch_report.json", mime="application/json", width="stretch")

        with st.container(border=True):
            st.markdown("##### Method & NLP Architecture")
            st.markdown(
                """
                1. **Web Scraping & Dataset:** `BeautifulSoup` + `Requests` parse job postings into a structured `Pandas` CSV (`data/jobs_dataset.csv`) with Source URLs.
                2. **Document Extraction:** `PyMuPDF` (with `pdfplumber` fallback) extracts clean text from PDF resumes.
                3. **Text Mining & Preprocessing:** PII/URL masking → tech-aware tokenization → stopword removal → **PorterStemmer** stemming → **spaCy** lemmatization & POS tagging.
                4. **Text Representation:**
                   - **Bag-of-Words (BoW)** & **Jaccard Token Overlap**
                   - **TF-IDF:** $\\text{TF-IDF}(t, d) = (1 + \\log(\\text{tf}_{t,d})) \\cdot \\log\\left(\\frac{1 + N}{1 + \\text{df}_t}\\right)$
                   - **Dense Embeddings (`all-MiniLM-L6-v2`):** 384-dimensional transformer embeddings capturing semantic meaning beyond exact keyword overlap.
                5. **NLP & ML:** **spaCy NER** (`en_core_web_sm`) + 7-category skill taxonomy + **Logistic Regression** job role classifier.
                6. **Cosine Similarity:** $\\cos(\\theta) = \\frac{A \\cdot B}{\\|A\\|\\|B\\|}$ scaled to $0\\text{--}100\\%$ for document matching, evidence alignment, and job recommendations.
                """
            )
        st.markdown("#### Report Preview")
        st.markdown(md_report)
