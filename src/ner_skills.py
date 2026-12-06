"""Step 2: Entity & Skill Extraction using spaCy NER + Custom Categorized Skill Dictionary."""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

# Categorized technical & domain skill taxonomy (canonical_name -> aliases)
SKILL_TAXONOMY: dict[str, dict[str, list[str]]] = {
    "Programming Languages": {
        "Python": ["python", "python3"],
        "C++": ["c++", "cpp"],
        "C": ["c language", "embedded c"],
        "C#": ["c#", "csharp"],
        "Java": ["java"],
        "JavaScript": ["javascript", "js"],
        "TypeScript": ["typescript", "ts"],
        "Go": ["golang", "go language"],
        "Rust": ["rust"],
        "Kotlin": ["kotlin"],
        "Swift": ["swift"],
        "R": ["r language", "r programming"],
        "SQL": ["sql", "t-sql", "pl/sql"],
        "Scala": ["scala"],
        "Bash / Shell": ["bash", "shell scripting", "powershell"],
    },
    "AI, ML & NLP": {
        "Natural Language Processing": ["nlp", "natural language processing"],
        "spaCy": ["spacy"],
        "NLTK": ["nltk"],
        "Transformers": ["transformers", "huggingface transformers", "hugging face"],
        "Sentence-Transformers": ["sentence-transformers", "sentence transformers", "all-minilm-l6-v2", "minilm"],
        "BERT / RoBERTa": ["bert", "roberta", "distilbert"],
        "Large Language Models (LLM)": ["llm", "llms", "large language model", "large language models"],
        "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
        "Prompt Engineering": ["prompt engineering", "few-shot", "chain-of-thought"],
        "Fine-Tuning / LoRA": ["fine-tuning", "finetuning", "lora", "qlora", "peft"],
        "PyTorch": ["pytorch", "torch"],
        "TensorFlow": ["tensorflow", "tf"],
        "Keras": ["keras"],
        "Scikit-learn": ["scikit-learn", "sklearn"],
        "XGBoost / LightGBM": ["xgboost", "lightgbm", "catboost"],
        "Computer Vision": ["computer vision", "opencv", "yolo", "object detection", "image segmentation"],
        "LangChain / LlamaIndex": ["langchain", "llamaindex", "langgraph"],
        "Embeddings & Vector Search": ["embeddings", "word embeddings", "cosine similarity", "semantic search"],
        "Topic Modeling / LDA": ["topic modeling", "lda", "nmf"],
        "Text Mining / TF-IDF": ["text mining", "tf-idf", "tfidf", "bag of words", "bow", "ner", "named entity recognition"],
    },
    "Data Science & Analytics": {
        "Pandas": ["pandas"],
        "NumPy": ["numpy"],
        "SciPy": ["scipy"],
        "Matplotlib / Seaborn": ["matplotlib", "seaborn"],
        "Plotly": ["plotly"],
        "Tableau": ["tableau"],
        "Power BI": ["power bi", "powerbi"],
        "Feature Engineering": ["feature engineering", "feature selection"],
        "A/B Testing": ["a/b testing", "ab testing", "hypothesis testing"],
        "Statistical Modeling": ["statistical modeling", "statistics", "regression", "classification", "clustering"],
        "Data Visualization": ["data visualization", "dashboards"],
    },
    "Web & App Frameworks": {
        "Streamlit": ["streamlit"],
        "FastAPI": ["fastapi"],
        "Flask": ["flask"],
        "Django": ["django"],
        "React": ["react", "reactjs", "react.js"],
        "Next.js": ["nextjs", "next.js"],
        "Node.js": ["nodejs", "node.js"],
        "Spring Boot": ["spring boot", "springboot"],
        "REST API": ["rest api", "restful", "rest apis"],
        "GraphQL": ["graphql"],
    },
    "Cloud, MLOps & DevOps": {
        "AWS": ["aws", "amazon web services", "sagemaker", "ec2", "s3", "lambda"],
        "Azure": ["azure", "azure ml"],
        "GCP": ["gcp", "google cloud", "vertex ai", "bigquery"],
        "Docker": ["docker", "containerization"],
        "Kubernetes": ["kubernetes", "k8s"],
        "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins", "gitlab ci"],
        "Git": ["git", "github", "gitlab"],
        "MLflow / Weights & Biases": ["mlflow", "weights & biases", "wandb"],
        "Terraform": ["terraform"],
        "Linux": ["linux", "ubuntu"],
    },
    "Databases & Vector Stores": {
        "PostgreSQL": ["postgresql", "postgres"],
        "MySQL": ["mysql"],
        "MongoDB": ["mongodb", "mongo"],
        "Redis": ["redis"],
        "FAISS": ["faiss"],
        "Pinecone": ["pinecone"],
        "ChromaDB": ["chromadb", "chroma"],
        "Elasticsearch": ["elasticsearch", "opensearch"],
        "Apache Spark": ["spark", "pyspark", "apache spark"],
        "Apache Kafka": ["kafka", "apache kafka"],
        "Snowflake": ["snowflake"],
    },
    "On-Device AI, Systems & Architecture": {
        "ONNX": ["onnx", "onnx runtime"],
        "TensorRT": ["tensorrt"],
        "TFLite / Edge AI": ["tflite", "tensorflow lite", "edge ai", "on-device ai", "on-device ml"],
        "Model Quantization / Pruning": ["quantization", "pruning", "knowledge distillation", "model compression"],
        "Android": ["android", "android sdk", "jetpack compose"],
        "Embedded Systems": ["embedded systems", "iot", "rtos", "arm"],
        "Microservices": ["microservices", "distributed systems"],
        "System Design": ["system design", "scalability", "low latency"],
        "Data Structures & Algorithms": ["data structures", "algorithms", "dsa", "leetcode"],
        "Object-Oriented Programming": ["object-oriented programming", "oop", "oops"],
        "Agile / Scrum": ["agile", "scrum"],
        "Unit Testing / Pytest": ["pytest", "unit testing", "tdd"],
    },
}

_DEGREE_PATTERNS = [
    (r"\b(?:ph\.?\s*d\.?|doctorate|doctor of philosophy)\b", "Ph.D. / Doctorate"),
    (r"\b(?:m\.?\s*tech|m\.?\s*s\.?|m\.?\s*sc\.?|master(?:'s)?(?:\s+of\s+(?:science|technology|engineering|computer\s+applications))?|mca|mba)\b", "Master's Degree"),
    (r"\b(?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*s\.?|b\.?\s*sc\.?|bachelor(?:'s)?(?:\s+of\s+(?:science|technology|engineering))?|bca)\b", "Bachelor's Degree"),
]

_EDUCATION_FIELDS = [
    "computer science", "artificial intelligence", "machine learning", "data science",
    "electronics and communication", "electrical engineering", "information technology",
    "software engineering", "mathematics", "statistics", "computational linguistics",
    "robotics", "computer engineering",
]


@dataclass
class ExtractedProfile:
    """Entities, skills, education, and experience extracted from a document."""

    skills_by_category: dict[str, list[str]]
    all_skills: list[str]
    education_degrees: list[str]
    education_fields: list[str]
    organizations: list[str]
    locations: list[str]
    years_of_experience: float | None
    experience_mentions: list[str]
    ner_engine: str


@dataclass
class SkillGapReport:
    """Comparison of skills, experience, and education between Resume and JD."""

    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]
    matched_by_category: dict[str, list[str]]
    missing_by_category: dict[str, list[str]]
    category_coverage: dict[str, float]
    skill_coverage_pct: float
    resume_years: float | None
    jd_required_years: float | None
    experience_gap_years: float | None


def _match_skill_in_text(text_lower: str, alias: str) -> bool:
    """Match skill alias using safe word boundaries (handling c++, c#, .js, etc.)."""
    escaped = re.escape(alias.lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return bool(re.search(pattern, text_lower))


def extract_skills(text: str) -> tuple[dict[str, list[str]], list[str]]:
    """Extract categorized technical skills using the custom skill dictionary."""
    text_lower = (text or "").lower()
    skills_by_cat: dict[str, list[str]] = {}
    all_skills: list[str] = []

    for category, skill_map in SKILL_TAXONOMY.items():
        found_in_cat: list[str] = []
        for canonical, aliases in skill_map.items():
            if any(_match_skill_in_text(text_lower, alias) for alias in aliases):
                found_in_cat.append(canonical)
                all_skills.append(canonical)
        if found_in_cat:
            skills_by_cat[category] = sorted(found_in_cat)

    return skills_by_cat, sorted(set(all_skills))


def extract_education(text: str) -> tuple[list[str], list[str]]:
    """Extract degree levels and academic fields."""
    text_lower = (text or "").lower()
    degrees: list[str] = []
    for pattern, label in _DEGREE_PATTERNS:
        if re.search(pattern, text_lower):
            degrees.append(label)

    fields = [
        field.title()
        for field in _EDUCATION_FIELDS
        if re.search(rf"\b{re.escape(field)}\b", text_lower)
    ]
    return list(dict.fromkeys(degrees)), list(dict.fromkeys(fields))


def extract_years_of_experience(text: str) -> tuple[float | None, list[str]]:
    """Estimate years of experience from explicit mentions and date ranges."""
    if not text:
        return None, []

    mentions: list[str] = []
    explicit_values: list[float] = []

    # Explicit patterns like "5+ years", "3-5 yrs of experience", "minimum 4 years"
    exp_pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(?:[-–to]+\s*(\d+(?:\.\d+)?))?\s*\+?\s*(?:years?|yrs?)\b",
        re.IGNORECASE,
    )
    for match in exp_pattern.finditer(text):
        low = float(match.group(1))
        high = float(match.group(2)) if match.group(2) else None
        if low <= 40:  # Ignore unrealistic numbers like "2024 years"
            mentions.append(match.group(0).strip())
            explicit_values.append(low if high is None else low)

    # Date range patterns like "2020 - 2024", "Jan 2021 - Present"
    current_year = datetime.datetime.now().year
    range_pattern = re.compile(
        r"\b(20\d{2}|19\d{2})\s*[-–to]+\s*(20\d{2}|19\d{2}|present|current|now)\b",
        re.IGNORECASE,
    )
    range_years: list[float] = []
    for match in range_pattern.finditer(text):
        start_y = int(match.group(1))
        end_raw = match.group(2).lower()
        end_y = current_year if end_raw in {"present", "current", "now"} else int(end_raw)
        if 1990 <= start_y <= end_y <= current_year + 1:
            span = max(0.5, float(end_y - start_y))
            if span <= 35:
                range_years.append(span)
                mentions.append(match.group(0).strip())

    if explicit_values:
        estimated = max(explicit_values)
    elif range_years:
        estimated = round(min(sum(range_years), 35.0), 1)
    else:
        estimated = None

    return estimated, list(dict.fromkeys(mentions))[:8]


def extract_entities_and_skills(text: str, nlp_model=None) -> ExtractedProfile:
    """Run spaCy NER + custom skill/education/experience extraction."""
    skills_by_cat, all_skills = extract_skills(text)
    degrees, fields = extract_education(text)
    years_exp, exp_mentions = extract_years_of_experience(text)

    orgs: list[str] = []
    locs: list[str] = []
    ner_engine = "Regex + Rule-Based NER"

    nlp = nlp_model
    if nlp is None:
        try:
            import spacy

            nlp = spacy.load("en_core_web_sm")
        except Exception:
            nlp = None

    if nlp is not None:
        ner_engine = "spaCy (en_core_web_sm) + Custom Taxonomy"
        doc = nlp((text or "")[:15000])
        for ent in doc.ents:
            clean_ent = ent.text.strip().replace("\n", " ")
            if len(clean_ent) < 2 or len(clean_ent) > 50:
                continue
            if ent.label_ == "ORG" and clean_ent not in all_skills:
                orgs.append(clean_ent)
            elif ent.label_ in {"GPE", "LOC"}:
                locs.append(clean_ent)

    return ExtractedProfile(
        skills_by_category=skills_by_cat,
        all_skills=all_skills,
        education_degrees=degrees,
        education_fields=fields,
        organizations=list(dict.fromkeys(orgs))[:12],
        locations=list(dict.fromkeys(locs))[:8],
        years_of_experience=years_exp,
        experience_mentions=exp_mentions,
        ner_engine=ner_engine,
    )


def analyze_skill_gap(
    resume_profile: ExtractedProfile,
    jd_profile: ExtractedProfile,
) -> SkillGapReport:
    """Compare Resume profile vs Job Description profile to compute skill & experience gaps."""
    res_set = set(resume_profile.all_skills)
    jd_set = set(jd_profile.all_skills)

    matched = sorted(res_set & jd_set)
    missing = sorted(jd_set - res_set)
    extra = sorted(res_set - jd_set)

    matched_by_cat: dict[str, list[str]] = {}
    missing_by_cat: dict[str, list[str]] = {}
    category_coverage: dict[str, float] = {}

    for cat, jd_skills in jd_profile.skills_by_category.items():
        cat_matched = [s for s in jd_skills if s in res_set]
        cat_missing = [s for s in jd_skills if s not in res_set]
        if cat_matched:
            matched_by_cat[cat] = cat_matched
        if cat_missing:
            missing_by_cat[cat] = cat_missing
        category_coverage[cat] = round((len(cat_matched) / len(jd_skills)) * 100, 1) if jd_skills else 100.0

    skill_coverage_pct = round((len(matched) / len(jd_set)) * 100, 1) if jd_set else 100.0

    exp_gap = None
    if resume_profile.years_of_experience is not None and jd_profile.years_of_experience is not None:
        exp_gap = round(resume_profile.years_of_experience - jd_profile.years_of_experience, 1)

    return SkillGapReport(
        matched_skills=matched,
        missing_skills=missing,
        extra_skills=extra,
        matched_by_category=matched_by_cat,
        missing_by_category=missing_by_cat,
        category_coverage=category_coverage,
        skill_coverage_pct=skill_coverage_pct,
        resume_years=resume_profile.years_of_experience,
        jd_required_years=jd_profile.years_of_experience,
        experience_gap_years=exp_gap,
    )
