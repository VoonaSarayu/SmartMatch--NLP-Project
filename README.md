# SmartMatch: Semantic Resume-to-Job Matcher & Skill-Gap Analyzer

SmartMatch is an end-to-end NLP & Text Mining web application built with **Streamlit**, **PyMuPDF / pdfplumber**, **spaCy**, **Scikit-learn (BoW & TF-IDF)**, and **Sentence-Transformers (`all-MiniLM-L6-v2`)**.

## 4-Step Pipeline Architecture
1. **Text Extraction (`src/extractor.py`)**: Extracts and normalizes clean text from uploaded PDF resumes using **PyMuPDF (`fitz`)** with automatic **pdfplumber** fallback.
2. **Text Mining & Preprocessing (`src/preprocessor.py`)**: Performs PII/URL masking, tech-aware tokenization, stopword removal, lemmatization, POS distribution, and Unigram/Bigram frequency analysis.
3. **Entity & Skill Extraction (`src/ner_skills.py`)**: Uses **spaCy NER** (`en_core_web_sm` + rule-based fallback) and a categorized technical skill taxonomy to extract skills, degrees, organizations, and years of experience.
4. **Lexical & Semantic Scoring (`src/vectorizers.py`, `src/semantic_matcher.py`)**:
   - **Bag-of-Words (BoW)** & **TF-IDF** cosine similarity + ATS keyword gap detection.
   - **Semantic Embeddings (`all-MiniLM-L6-v2`)** cosine similarity + sentence-level evidence alignment.
   - **Actionable Output (`app.py`)**: Interactive executive dashboard with Match Gauge, Matched vs Missing Skill pills, Text Mining Lab, BoW/TF-IDF Explorer, and Markdown/JSON report export.

## Quick Start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

## Running Tests

```bash
pytest -v
```
