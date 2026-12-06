"""Step 3: Semantic Similarity Scoring using all-MiniLM-L6-v2 (Sentence-Transformers)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RequirementAlignment:
    """Evidence-backed alignment between a JD requirement line and the best-matching Resume line."""

    jd_requirement: str
    best_resume_evidence: str
    similarity_pct: float
    status: str  # "Strong Match", "Partial Match", "Weak / Gap"


@dataclass
class SemanticMatchReport:
    """Full semantic similarity and composite SmartMatch scoring report."""

    semantic_score_pct: float
    composite_score_pct: float
    match_verdict: str
    verdict_color: str
    model_name: str
    alignments: list[RequirementAlignment]
    well_covered_count: int
    weak_gap_count: int


def load_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load the SentenceTransformer embedding model (preferring local cache when offline)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def _split_meaningful_lines(text: str, min_words: int = 5, max_items: int = 25) -> list[str]:
    """Split document text into meaningful bullet/sentence units for granular semantic alignment."""
    raw_lines = re.split(r"[\n]+|(?<=[.!?])\s+", text or "")
    cleaned: list[str] = []
    for line in raw_lines:
        s = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
        if len(s.split()) >= min_words and len(s) <= 320:
            cleaned.append(s)
    # Deduplicate while preserving order
    return list(dict.fromkeys(cleaned))[:max_items]


def compute_semantic_match(
    resume_text: str,
    jd_text: str,
    skill_coverage_pct: float,
    tfidf_similarity_pct: float,
    model=None,
    model_name: str = "all-MiniLM-L6-v2",
    weights: tuple[float, float, float] = (0.55, 0.25, 0.20),
) -> SemanticMatchReport:
    """Compute all-MiniLM-L6-v2 cosine similarity, sentence-level evidence, and composite score."""
    if not (resume_text or "").strip() or not (jd_text or "").strip():
        return SemanticMatchReport(
            semantic_score_pct=0.0,
            composite_score_pct=0.0,
            match_verdict="Insufficient Input",
            verdict_color="#64748B",
            model_name=model_name,
            alignments=[],
            well_covered_count=0,
            weak_gap_count=0,
        )

    embedder = model if model is not None else load_embedding_model(model_name)

    # 1. Document-level semantic similarity
    doc_embeddings = embedder.encode([resume_text, jd_text], normalize_embeddings=True)
    raw_cos = float(cosine_similarity([doc_embeddings[0]], [doc_embeddings[1]])[0][0])
    semantic_score_pct = round(max(0.0, min(100.0, raw_cos * 100)), 1)

    # 2. Granular sentence/requirement-level alignment
    jd_lines = _split_meaningful_lines(jd_text, min_words=5, max_items=18)
    res_lines = _split_meaningful_lines(resume_text, min_words=4, max_items=35)

    alignments: list[RequirementAlignment] = []
    well_covered = 0
    weak_gaps = 0

    if jd_lines and res_lines:
        jd_embs = embedder.encode(jd_lines, normalize_embeddings=True)
        res_embs = embedder.encode(res_lines, normalize_embeddings=True)
        sim_matrix = np.matmul(jd_embs, res_embs.T)

        for idx, jd_req in enumerate(jd_lines):
            best_res_idx = int(np.argmax(sim_matrix[idx]))
            best_sim = round(max(0.0, min(100.0, float(sim_matrix[idx][best_res_idx]) * 100)), 1)
            if best_sim >= 52.0:
                status = "Strong Match"
                well_covered += 1
            elif best_sim >= 35.0:
                status = "Partial Match"
                well_covered += 1
            else:
                status = "Weak / Gap"
                weak_gaps += 1

            alignments.append(
                RequirementAlignment(
                    jd_requirement=jd_req,
                    best_resume_evidence=res_lines[best_res_idx],
                    similarity_pct=best_sim,
                    status=status,
                )
            )
        alignments.sort(key=lambda a: a.similarity_pct, reverse=True)

    # 3. Composite SmartMatch Score
    w_sem, w_skill, w_tfidf = weights
    composite = round(
        max(
            0.0,
            min(
                100.0,
                w_sem * semantic_score_pct + w_skill * skill_coverage_pct + w_tfidf * tfidf_similarity_pct,
            ),
        ),
        1,
    )

    if composite >= 75.0:
        verdict, color = "Strong Fit", "#10B981"
    elif composite >= 58.0:
        verdict, color = "Good Fit", "#2563EB"
    elif composite >= 40.0:
        verdict, color = "Moderate Fit (Skill Gaps)", "#F59E0B"
    else:
        verdict, color = "Low Fit (Significant Gaps)", "#EF4444"

    return SemanticMatchReport(
        semantic_score_pct=semantic_score_pct,
        composite_score_pct=composite,
        match_verdict=verdict,
        verdict_color=color,
        model_name=model_name,
        alignments=alignments,
        well_covered_count=well_covered,
        weak_gap_count=weak_gaps,
    )


def recommend_jobs_from_dataset(
    resume_text: str,
    resume_skills: list[str],
    jobs_df,
    model=None,
    top_k: int = 5,
) -> list[dict]:
    """Rank jobs from the structured CSV dataset by semantic similarity + skill overlap."""
    if jobs_df is None or jobs_df.empty or not (resume_text or "").strip():
        return []

    embedder = model if model is not None else load_embedding_model("all-MiniLM-L6-v2")
    res_emb = embedder.encode([resume_text], normalize_embeddings=True)[0]
    job_texts = [
        f"{row.get('job_title', '')}. {row.get('skills', '')}. {row.get('description', '')}"
        for _, row in jobs_df.iterrows()
    ]
    job_embs = embedder.encode(job_texts, normalize_embeddings=True)
    sims = np.matmul(job_embs, res_emb)

    res_skill_set = {s.lower() for s in resume_skills}
    recommendations: list[dict] = []
    for idx, (_, row) in enumerate(jobs_df.iterrows()):
        sem_pct = round(max(0.0, min(100.0, float(sims[idx]) * 100)), 1)
        raw_skills = [s.strip() for s in str(row.get("skills", "")).split(",") if s.strip()]
        matched = [s for s in raw_skills if s.lower() in res_skill_set]
        missing = [s for s in raw_skills if s.lower() not in res_skill_set]
        skill_pct = round((len(matched) / len(raw_skills)) * 100, 1) if raw_skills else 0.0
        overall = round(0.65 * sem_pct + 0.35 * skill_pct, 1)

        recommendations.append(
            {
                "job_title": row.get("job_title", ""),
                "company": row.get("company", ""),
                "location": row.get("location", ""),
                "category": row.get("category", ""),
                "work_mode": row.get("work_mode", "Hybrid"),
                "salary_range": row.get("salary_range", "Competitive"),
                "experience_level": row.get("experience_level", "Mid-Level"),
                "source_url": row.get("source_url", ""),
                "overall_match_pct": overall,
                "semantic_pct": sem_pct,
                "skill_match_pct": skill_pct,
                "matched_skills": matched,
                "missing_skills": missing,
            }
        )

    recommendations.sort(key=lambda r: r["overall_match_pct"], reverse=True)
    return recommendations[:top_k]
