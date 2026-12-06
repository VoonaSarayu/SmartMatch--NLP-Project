"""NOVA-inspired 'YOUR JOB MATCH' dark obsidian, sage-glass, and neon-lime UI components."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st


def inject_custom_css() -> None:
    """Inject NOVA-style dark obsidian + sage frosted-glass + neon-lime (#C8FF29) CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #F8FAFC;
        }
        h1, h2, h3, h4, h5, .nv-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            letter-spacing: -0.025em;
            color: #FFFFFF;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; }

        .stApp {
            background-color: #0B0C0E;
            color: #F8FAFC;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 3.5rem;
            max-width: 1200px;
        }

        /* NOVA Sage-Slate Frosted Hero */
        .nv-hero {
            background:
                radial-gradient(at 78% 18%, rgba(200, 255, 41, 0.16) 0px, transparent 48%),
                radial-gradient(at 22% 80%, rgba(120, 145, 132, 0.35) 0px, transparent 55%),
                linear-gradient(135deg, #27312E 0%, #465750 48%, #63736B 100%);
            border-radius: 22px;
            padding: 1.65rem 2rem;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.16);
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
        }
        .nv-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 1.2rem;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .nv-logo {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.08em;
            color: #FFFFFF;
        }
        .nv-ai-pill {
            display: inline-block;
            background: rgba(200, 255, 41, 0.16);
            border: 1px solid rgba(200, 255, 41, 0.55);
            color: #D9FF66;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
        }
        .nv-hero-grid {
            display: grid;
            grid-template-columns: 1.15fr 1fr;
            gap: 1.5rem;
            align-items: center;
        }
        .nv-hero h1 {
            font-size: 2.55rem;
            font-weight: 700;
            line-height: 1.05;
            margin: 0;
            color: #FFFFFF;
            text-transform: uppercase;
        }
        .nv-hero p {
            color: rgba(248, 250, 252, 0.82);
            font-size: 0.92rem;
            margin: 0.65rem 0 0 0;
            line-height: 1.5;
            max-width: 480px;
        }

        /* Frosted Glass Widgets inside Hero */
        .nv-glass-stack {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem;
        }
        .nv-glass {
            background: rgba(255, 255, 255, 0.11);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 16px;
            padding: 0.9rem 1.05rem;
            color: #FFFFFF;
        }
        .nv-glass.wide {
            grid-column: span 2;
        }
        .nv-glass-lbl {
            font-size: 0.72rem;
            color: rgba(255, 255, 255, 0.76);
            font-weight: 500;
        }
        .nv-glass-val {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 0.15rem;
            line-height: 1.1;
        }
        .nv-seg-bar {
            display: flex;
            background: rgba(11, 12, 14, 0.45);
            border-radius: 999px;
            padding: 0.2rem;
            margin-top: 0.55rem;
            gap: 0.2rem;
        }
        .nv-seg {
            flex: 1;
            text-align: center;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.24rem 0.4rem;
            border-radius: 999px;
            color: rgba(255, 255, 255, 0.75);
        }
        .nv-seg.active {
            background: #C8FF29;
            color: #0B0C0E;
        }

        /* Buttons */
        div.stButton > button[kind="primary"] {
            background: #C8FF29 !important;
            color: #0B0C0E !important;
            border: none !important;
            border-radius: 999px !important;
            padding: 0.65rem 1.5rem !important;
            font-weight: 700 !important;
            font-size: 0.94rem !important;
            box-shadow: 0 6px 20px rgba(200, 255, 41, 0.25) !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #D9FF66 !important;
            transform: translateY(-1px) !important;
        }
        div.stButton > button[kind="secondary"] {
            background: #141619 !important;
            color: #E2E8F0 !important;
            border: 1px solid #262A30 !important;
            border-radius: 999px !important;
            font-weight: 500 !important;
            font-size: 0.82rem !important;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #C8FF29 !important;
            color: #C8FF29 !important;
        }

        /* NOVA Job Recommendation Cards */
        .nv-job-card {
            background: #131518;
            border: 1px solid #23272D;
            border-radius: 18px;
            padding: 1.15rem 1.2rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.9rem;
            height: 100%;
            transition: border-color 0.18s ease, transform 0.18s ease;
        }
        .nv-job-card:hover {
            border-color: #C8FF29;
            transform: translateY(-2px);
        }
        .nv-job-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .nv-job-comp {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 0.18rem;
        }
        .nv-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.65rem;
        }
        .nv-chip {
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: rgba(200, 255, 41, 0.12);
            color: #D9FF66;
            border: 1px solid rgba(200, 255, 41, 0.28);
        }
        .nv-chip.muted {
            background: #1D2026;
            color: #CBD5E1;
            border-color: #2D323B;
        }

        /* Dark KPI & Section Cards */
        .sm-kpi {
            background: #131518;
            border: 1px solid #23272D;
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            height: 100%;
        }
        .sm-kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .sm-kpi-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-top: 0.2rem;
        }
        .sm-kpi-sub {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 0.18rem;
        }
        .sm-card {
            background: #131518;
            border: 1px solid #23272D;
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
        }
        .sm-card-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 0.94rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.45rem;
        }
        .sm-mono {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.79rem;
            color: #CBD5E1;
            background: #0B0C0E;
            border: 1px solid #23272D;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
            line-height: 1.55;
            word-break: break-word;
        }

        /* Skill Pills */
        .sm-pill-wrap {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-top: 0.35rem;
        }
        .sm-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
        }
        .sm-pill-match {
            background: rgba(200, 255, 41, 0.14);
            color: #D9FF66;
            border: 1px solid rgba(200, 255, 41, 0.35);
        }
        .sm-pill-miss {
            background: rgba(244, 63, 94, 0.14);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }
        .sm-pill-extra {
            background: #1D2026;
            color: #CBD5E1;
            border: 1px solid #2D323B;
        }

        /* Dark Segmented Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: #131518;
            padding: 0.38rem;
            border-radius: 999px;
            border: 1px solid #23272D;
        }
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.44rem 1rem;
            font-weight: 600;
            font-size: 0.83rem;
            color: #94A3B8;
            border: none !important;
        }
        .stTabs [aria-selected="true"] {
            background: #C8FF29 !important;
            color: #0B0C0E !important;
        }

        @media (max-width: 900px) {
            .nv-hero-grid { grid-template-columns: 1fr; }
            .nv-hero h1 { font-size: 1.9rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_score_ring_svg(score_pct: float, color: str = "#C8FF29", size: int = 86, label: str = "Match") -> str:
    """Return a crisp glowing neon-lime circular progress ring."""
    c = size // 2
    radius = c - 8
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - max(0.0, min(100.0, score_pct)) / 100.0)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="flex-shrink:0;">'
        f'<circle cx="{c}" cy="{c}" r="{radius}" fill="none" stroke="#262A30" stroke-width="7"/>'
        f'<circle cx="{c}" cy="{c}" r="{radius}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}" '
        f'transform="rotate(-90 {c} {c})"/>'
        f'<text x="{c}" y="{c + 1}" text-anchor="middle" font-family="Space Grotesk, sans-serif" '
        f'font-size="{17 if size >= 80 else 14}" font-weight="700" fill="#FFFFFF">{score_pct:.0f}%</text>'
        f'<text x="{c}" y="{c + 14}" text-anchor="middle" font-family="Inter, sans-serif" '
        f'font-size="9" fill="#94A3B8">{html.escape(label)}</text>'
        f'</svg>'
    )


def render_skill_pills(items: list[str], variant: str = "match", empty_text: str = "None detected") -> None:
    if not items:
        st.markdown(f"<span style='color:#64748B;font-size:0.84rem;'>{html.escape(empty_text)}</span>", unsafe_allow_html=True)
        return
    cls = f"sm-pill sm-pill-{variant}"
    pills_html = "".join(f"<span class='{cls}'>{html.escape(item)}</span>" for item in items)
    st.markdown(f"<div class='sm-pill-wrap'>{pills_html}</div>", unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, sub: str = "", accent_color: str = "#C8FF29") -> None:
    st.markdown(
        f"""
        <div class="sm-kpi">
            <div class="sm-kpi-label">{html.escape(label)}</div>
            <div class="sm-kpi-value" style="color:{accent_color};">{html.escape(value)}</div>
            <div class="sm-kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_score_comparison_chart(
    semantic_pct: float,
    skill_pct: float,
    tfidf_pct: float,
    bow_pct: float,
    jaccard_pct: float = 0.0,
) -> go.Figure:
    labels = [
        "Jaccard Token Overlap",
        "Bag-of-Words (BoW) Cosine",
        "TF-IDF Weighted Cosine",
        "Skill Dictionary Coverage",
        "Semantic (all-MiniLM-L6-v2)",
    ]
    values = [jaccard_pct, bow_pct, tfidf_pct, skill_pct, semantic_pct]
    colors = ["#334155", "#475569", "#7B9085", "#99C93C", "#C8FF29"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont={"color": "#E2E8F0"},
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text="Similarity & Coverage Breakdown", font=dict(size=14, color="#FFFFFF")),
        xaxis=dict(range=[0, 114], title="", gridcolor="#1E2228", ticksuffix="%", tickfont={"color": "#94A3B8"}),
        yaxis=dict(title="", tickfont={"color": "#E2E8F0"}),
        height=265,
        margin=dict(l=10, r=35, t=40, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#F8FAFC"},
    )
    return fig


def build_category_coverage_chart(category_coverage: dict[str, float]) -> go.Figure:
    if not category_coverage:
        return go.Figure()
    cats = list(category_coverage.keys())
    vals = list(category_coverage.values())
    colors = ["#C8FF29" if v >= 75 else ("#7B9085" if v >= 45 else "#FB7185") for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=cats,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.0f}%" for v in vals],
            textposition="outside",
            textfont={"color": "#E2E8F0"},
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text="Skill Coverage by Category", font=dict(size=14, color="#FFFFFF")),
        xaxis=dict(range=[0, 115], title="", gridcolor="#1E2228", ticksuffix="%", tickfont={"color": "#94A3B8"}),
        yaxis=dict(tickfont={"color": "#E2E8F0"}),
        height=max(230, 42 * len(cats) + 65),
        margin=dict(l=10, r=30, t=40, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#F8FAFC"},
    )
    return fig


def build_horizontal_bar(items: list[tuple[str, float | int]], title: str, color: str = "#C8FF29", x_label: str = "Score") -> go.Figure:
    if not items:
        return go.Figure()
    top = list(reversed(items[:10]))
    labels = [x[0] for x in top]
    values = [x[1] for x in top]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=color,
            text=[f"{v:.3f}" if isinstance(v, float) else str(v) for v in values],
            textposition="outside",
            textfont={"color": "#E2E8F0"},
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#FFFFFF")),
        xaxis=dict(title=x_label, gridcolor="#1E2228", tickfont={"color": "#94A3B8"}),
        yaxis=dict(tickfont={"color": "#E2E8F0"}),
        height=305,
        margin=dict(l=10, r=35, t=40, b=26),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter", "color": "#F8FAFC"},
    )
    return fig
