"""End-to-end unit tests for the SmartMatch NLP pipeline."""

from src.extractor import extract_from_plain_text, extract_text_from_pdf
from src.job_classifier import classify_role
from src.ner_skills import analyze_skill_gap, extract_entities_and_skills
from src.preprocessor import preprocess_text
from src.sample_data import SAMPLE_SCENARIOS, generate_sample_pdf_bytes
from src.scraper import ensure_jobs_dataset
from src.semantic_matcher import compute_semantic_match, recommend_jobs_from_dataset
from src.vectorizers import analyze_bow_and_tfidf


def test_pdf_extraction_roundtrip():
    sample = next(iter(SAMPLE_SCENARIOS.values()))["resume"]
    pdf_bytes = generate_sample_pdf_bytes(sample)
    result = extract_text_from_pdf(pdf_bytes, engine="auto")
    assert result.page_count >= 1
    assert result.word_count > 30
    assert "Python" in result.text


def test_preprocessing_and_text_mining():
    sample = next(iter(SAMPLE_SCENARIOS.values()))["resume"]
    report = preprocess_text(sample, remove_stopwords=True, apply_lemmatization=True)
    assert report.raw_token_count > report.clean_token_count > 0
    assert report.noise_reduction_pct > 0
    assert len(report.top_unigrams) > 0
    assert len(report.top_bigrams) > 0


def test_ner_skills_and_gap_analysis():
    scenario = next(iter(SAMPLE_SCENARIOS.values()))
    res_prof = extract_entities_and_skills(scenario["resume"])
    jd_prof = extract_entities_and_skills(scenario["jd"])
    gap = analyze_skill_gap(res_prof, jd_prof)

    assert "Python" in gap.matched_skills
    assert gap.skill_coverage_pct > 50.0
    assert res_prof.years_of_experience is not None
    assert "Master's Degree" in res_prof.education_degrees


def test_bow_and_tfidf_vectorizers():
    scenario = next(iter(SAMPLE_SCENARIOS.values()))
    res_clean = preprocess_text(scenario["resume"]).cleaned_text
    jd_clean = preprocess_text(scenario["jd"]).cleaned_text
    lexical = analyze_bow_and_tfidf(res_clean, jd_clean)

    assert 0.0 <= lexical.bow_similarity_pct <= 100.0
    assert 0.0 <= lexical.tfidf_similarity_pct <= 100.0
    assert lexical.vocabulary_size > 10
    assert not lexical.bow_comparison_df.empty


def test_semantic_similarity_scoring():
    scenario = next(iter(SAMPLE_SCENARIOS.values()))
    res_ext = extract_from_plain_text(scenario["resume"])
    jd_ext = extract_from_plain_text(scenario["jd"])
    sem = compute_semantic_match(
        resume_text=res_ext.text,
        jd_text=jd_ext.text,
        skill_coverage_pct=80.0,
        tfidf_similarity_pct=55.0,
    )
    assert 0.0 <= sem.semantic_score_pct <= 100.0
    assert 0.0 <= sem.composite_score_pct <= 100.0
    assert len(sem.alignments) > 0


def test_stemming_classification_and_recommendations():
    scenario = next(iter(SAMPLE_SCENARIOS.values()))
    prep = preprocess_text(scenario["resume"])
    assert len(prep.stems) > 0

    cls_res = classify_role(scenario["resume"])
    assert cls_res.predicted_category == "NLP & On-Device AI"
    assert cls_res.confidence_pct > 25.0

    jobs_df = ensure_jobs_dataset()
    assert len(jobs_df) >= 8
    assert {"source_url", "experience_level", "work_mode", "salary_range"}.issubset(jobs_df.columns)
    prof = extract_entities_and_skills(scenario["resume"])
    recs = recommend_jobs_from_dataset(scenario["resume"], prof.all_skills, jobs_df, top_k=3)
    assert len(recs) == 3
    assert recs[0]["overall_match_pct"] >= recs[1]["overall_match_pct"]
    assert recs[0]["source_url"]
