"""Classical Text Mining: Bag-of-Words (BoW) and TF-IDF Similarity & Keyword Gap Engine."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class LexicalMiningReport:
    """Outputs from BoW and TF-IDF vectorization & comparison."""

    bow_similarity_pct: float
    tfidf_similarity_pct: float
    jaccard_similarity_pct: float
    vocabulary_size: int
    top_resume_tfidf: list[tuple[str, float]]
    top_jd_tfidf: list[tuple[str, float]]
    ats_keyword_gaps: list[tuple[str, float]]
    bow_comparison_df: pd.DataFrame


def analyze_bow_and_tfidf(
    resume_cleaned: str,
    jd_cleaned: str,
    ngram_max: int = 2,
) -> LexicalMiningReport:
    """Compute BoW & TF-IDF cosine similarities, top weighted keywords, and ATS keyword gaps."""
    docs = [resume_cleaned or "", jd_cleaned or ""]
    if not docs[0].strip() or not docs[1].strip():
        empty_df = pd.DataFrame(columns=["Term", "Resume Count", "JD Count", "Resume TF-IDF", "JD TF-IDF"])
        return LexicalMiningReport(
            bow_similarity_pct=0.0,
            tfidf_similarity_pct=0.0,
            jaccard_similarity_pct=0.0,
            vocabulary_size=0,
            top_resume_tfidf=[],
            top_jd_tfidf=[],
            ats_keyword_gaps=[],
            bow_comparison_df=empty_df,
        )

    # 1. Bag of Words (CountVectorizer)
    bow_vec = CountVectorizer(ngram_range=(1, ngram_max), token_pattern=r"(?u)\b[a-zA-Z0-9+#.-]{2,}\b")
    bow_matrix = bow_vec.fit_transform(docs)
    bow_sim = float(cosine_similarity(bow_matrix[0:1], bow_matrix[1:2])[0][0])

    # 2. TF-IDF (TfidfVectorizer with sublinear TF scaling)
    tfidf_vec = TfidfVectorizer(
        ngram_range=(1, ngram_max),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9+#.-]{2,}\b",
    )
    tfidf_matrix = tfidf_vec.fit_transform(docs)
    tfidf_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])

    # 3. Jaccard Similarity on unique lemmatized unigrams
    res_set = set((resume_cleaned or "").split())
    jd_set = set((jd_cleaned or "").split())
    union_len = len(res_set | jd_set)
    jaccard_sim = (len(res_set & jd_set) / union_len) if union_len > 0 else 0.0

    feature_names = tfidf_vec.get_feature_names_out()
    res_tfidf_scores = tfidf_matrix[0].toarray().flatten()
    jd_tfidf_scores = tfidf_matrix[1].toarray().flatten()

    bow_features = bow_vec.get_feature_names_out()
    res_bow_counts = bow_matrix[0].toarray().flatten()
    jd_bow_counts = bow_matrix[1].toarray().flatten()

    # Map BoW counts by term
    bow_map = {
        term: (int(rc), int(jc))
        for term, rc, jc in zip(bow_features, res_bow_counts, jd_bow_counts)
    }

    # Top TF-IDF terms for Resume and JD
    res_pairs = sorted(
        [(term, round(float(score), 4)) for term, score in zip(feature_names, res_tfidf_scores) if score > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    jd_pairs = sorted(
        [(term, round(float(score), 4)) for term, score in zip(feature_names, jd_tfidf_scores) if score > 0],
        key=lambda x: x[1],
        reverse=True,
    )

    # ATS Keyword Gaps: high-TF-IDF terms in JD that are absent in Resume
    ats_gaps = sorted(
        [
            (term, round(float(jd_s), 4))
            for term, res_s, jd_s in zip(feature_names, res_tfidf_scores, jd_tfidf_scores)
            if jd_s > 0 and res_s == 0
        ],
        key=lambda x: x[1],
        reverse=True,
    )

    # Build combined comparison DataFrame sorted by JD TF-IDF importance
    rows = []
    for term, res_s, jd_s in zip(feature_names, res_tfidf_scores, jd_tfidf_scores):
        rc, jc = bow_map.get(term, (0, 0))
        rows.append(
            {
                "Term / N-gram": term,
                "Resume BoW": rc,
                "JD BoW": jc,
                "Resume TF-IDF": round(float(res_s), 4),
                "JD TF-IDF": round(float(jd_s), 4),
                "Status": "Matched" if (rc > 0 and jc > 0) else ("Missing in Resume" if jc > 0 else "Resume Only"),
            }
        )

    df = pd.DataFrame(rows).sort_values(by=["JD TF-IDF", "JD BoW"], ascending=False).head(30).reset_index(drop=True)

    return LexicalMiningReport(
        bow_similarity_pct=round(max(0.0, min(100.0, bow_sim * 100)), 1),
        tfidf_similarity_pct=round(max(0.0, min(100.0, tfidf_sim * 100)), 1),
        jaccard_similarity_pct=round(max(0.0, min(100.0, jaccard_sim * 100)), 1),
        vocabulary_size=len(feature_names),
        top_resume_tfidf=res_pairs[:15],
        top_jd_tfidf=jd_pairs[:15],
        ats_keyword_gaps=ats_gaps[:15],
        bow_comparison_df=df,
    )
