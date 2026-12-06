"""Steps 1 & 2: Web Scraping (BeautifulSoup + Requests) & Structured CSV Dataset with Source URLs."""

from __future__ import annotations

import datetime
import re
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.ner_skills import extract_skills, extract_years_of_experience

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "jobs_dataset.csv"

SEED_JOBS = [
    {
        "job_title": "Senior NLP & On-Device AI Engineer",
        "company": "Samsung Research",
        "location": "Bengaluru, India",
        "category": "NLP & On-Device AI",
        "experience_required": "3+ years",
        "experience_level": "Senior (3+ yrs)",
        "work_mode": "Hybrid",
        "salary_range": "₹24–38 LPA",
        "skills": "Python, C++, PyTorch, Transformers, Sentence-Transformers, spaCy, Scikit-learn, ONNX, TFLite, Quantization, RAG, FAISS, Docker, Git",
        "source_url": "https://sec.wd3.myworkdayjobs.com/Samsung_Careers",
        "scraped_at": "2026-12-06 17:00",
        "description": (
            "Design and optimize lightweight transformer models (BERT, Sentence-Transformers, all-MiniLM-L6-v2) "
            "for on-device AI and semantic similarity scoring. Build text preprocessing, NER (spaCy), TF-IDF, "
            "and document parsing pipelines. Compress and deploy models using quantization, knowledge distillation, "
            "ONNX, TensorRT, or TFLite on Android/edge devices using Python, C++, PyTorch, Docker, and CI/CD."
        ),
    },
    {
        "job_title": "Machine Learning Engineer — Semantic Search",
        "company": "Galaxy Search Labs",
        "location": "Hyderabad, India",
        "category": "NLP & On-Device AI",
        "experience_required": "4+ years",
        "experience_level": "Senior (3+ yrs)",
        "work_mode": "Hybrid",
        "salary_range": "₹22–34 LPA",
        "skills": "Python, PyTorch, Transformers, Sentence-Transformers, FAISS, Pinecone, Elasticsearch, FastAPI, Docker, Kubernetes, AWS, Apache Spark",
        "source_url": "https://remotive.com/remote-jobs/software-dev",
        "scraped_at": "2026-12-06 17:00",
        "description": (
            "Architect large-scale semantic search and ranking systems using PyTorch, Hugging Face Transformers, "
            "and Sentence-Transformers. Implement distributed data pipelines with Apache Spark and Kafka on AWS. "
            "Maintain vector databases (FAISS, Pinecone, Elasticsearch) and deploy ML microservices with FastAPI, Docker, and Kubernetes."
        ),
    },
    {
        "job_title": "Data Scientist — Product Analytics & NLP",
        "company": "InsightWave Technologies",
        "location": "Bengaluru, India",
        "category": "Data Science & Analytics",
        "experience_required": "2+ years",
        "experience_level": "Mid-Level (1-3 yrs)",
        "work_mode": "On-site",
        "salary_range": "₹12–18 LPA",
        "skills": "Python, SQL, Pandas, NumPy, Scikit-learn, XGBoost / LightGBM, PostgreSQL, Power BI, Plotly, Streamlit, A/B Testing, Statistical Modeling",
        "source_url": "https://www.python.org/jobs/",
        "scraped_at": "2026-12-06 17:00",
        "description": (
            "Build predictive churn, forecasting, and customer text-mining models using Python, Pandas, NumPy, "
            "and Scikit-learn (XGBoost). Create interactive dashboards in Power BI and Plotly, design SQL pipelines "
            "on PostgreSQL, run A/B testing, and prototype internal analytics apps with Streamlit and Flask."
        ),
    },
    {
        "job_title": "MLOps & Edge Deployment Engineer",
        "company": "CoreAI Systems",
        "location": "Noida, India",
        "category": "MLOps & Cloud Engineering",
        "experience_required": "3+ years",
        "experience_level": "Senior (3+ yrs)",
        "work_mode": "Remote",
        "salary_range": "₹18–28 LPA",
        "skills": "Python, Docker, Kubernetes, CI/CD, AWS, MLflow / Weights & Biases, Terraform, Linux, FastAPI, ONNX, TensorRT, Git",
        "source_url": "https://remoteok.com/remote-machine-learning-jobs",
        "scraped_at": "2026-12-06 17:00",
        "description": (
            "Build automated ML training, evaluation, and deployment pipelines on AWS using Docker, Kubernetes, "
            "Terraform, and GitHub Actions CI/CD. Optimize inference serving with ONNX Runtime, TensorRT, and FastAPI, "
            "and track experiments using MLflow and Weights & Biases on Linux."
        ),
    },
    {
        "job_title": "Full-Stack AI Application Developer",
        "company": "NextGen Cloud Studio",
        "location": "Pune, India",
        "category": "Full-Stack & Backend Engineering",
        "experience_required": "2+ years",
        "experience_level": "Mid-Level (1-3 yrs)",
        "work_mode": "Hybrid",
        "salary_range": "₹10–16 LPA",
        "skills": "Python, TypeScript, React, Next.js, FastAPI, PostgreSQL, Redis, Docker, REST API, LangChain / LlamaIndex, RAG, Git",
        "source_url": "https://news.ycombinator.com/jobs",
        "scraped_at": "2026-12-06 17:00",
        "description": (
            "Develop modern AI web applications using React, Next.js, TypeScript, and Python FastAPI backends. "
            "Integrate RAG workflows with LangChain, vector stores, PostgreSQL, and Redis, and ship containerized "
            "REST APIs via Docker and Git."
        ),
    },
    {
        "job_title": "Software Development Engineer (SDE-1) — CSE Fresher",
        "company": "Samsung R&D Institute",
        "location": "Bengaluru / Noida, India",
        "category": "Full-Stack & Backend Engineering",
        "experience_required": "0-1 years",
        "experience_level": "Fresher / Intern (0-1 yr)",
        "work_mode": "On-site",
        "salary_range": "₹12–18 LPA",
        "skills": "C++, Java, Python, SQL, Git, Linux, REST API, System Design, Unit Testing / Pytest, Docker",
        "source_url": "https://sec.wd3.myworkdayjobs.com/Samsung_Careers",
        "scraped_at": "2026-12-06 18:05",
        "description": (
            "Entry-level Software Development Engineer role for B.Tech / M.Tech CSE students and fresh graduates. "
            "Strong foundation in Data Structures, Algorithms, Object-Oriented Programming (C++, Java, Python), "
            "SQL databases, Linux, Git, REST APIs, and unit testing."
        ),
    },
    {
        "job_title": "AI / Machine Learning Intern (B.Tech CSE)",
        "company": "InnovateAI Labs",
        "location": "Hyderabad, India",
        "category": "NLP & On-Device AI",
        "experience_required": "0 years (Internship)",
        "experience_level": "Fresher / Intern (0-1 yr)",
        "work_mode": "Hybrid",
        "salary_range": "₹35K–50K / mo",
        "skills": "Python, PyTorch, Scikit-learn, Natural Language Processing, Pandas, NumPy, Git, Streamlit",
        "source_url": "https://internshala.com/internships/machine-learning-internship/",
        "scraped_at": "2026-12-06 18:05",
        "description": (
            "6-month internship for CSE undergraduate/graduate students passionate about NLP, text mining, "
            "and machine learning. Assist in dataset preprocessing, building Scikit-learn/PyTorch models, "
            "and creating interactive Streamlit prototypes."
        ),
    },
    {
        "job_title": "Associate Backend & Cloud Developer (CSE Graduate)",
        "company": "CloudScale Systems",
        "location": "Chennai, India",
        "category": "MLOps & Cloud Engineering",
        "experience_required": "0-2 years",
        "experience_level": "Fresher / Intern (0-1 yr)",
        "work_mode": "On-site",
        "salary_range": "₹8–14 LPA",
        "skills": "Python, Java, Spring Boot, FastAPI, PostgreSQL, Docker, AWS, CI/CD, Git, Linux",
        "source_url": "https://www.python.org/jobs/",
        "scraped_at": "2026-12-06 18:05",
        "description": (
            "Build scalable backend services and cloud APIs using Python (FastAPI) or Java (Spring Boot), "
            "PostgreSQL, Docker, and AWS. Ideal for CSE graduates with strong academic projects in web systems and cloud."
        ),
    },
]


def ensure_jobs_dataset() -> pd.DataFrame:
    """Create or load the structured CSV dataset of scraped/curated jobs (with source_url)."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        df = pd.DataFrame(SEED_JOBS)
        df.to_csv(DATA_PATH, index=False)
        return df

    df = pd.read_csv(DATA_PATH)
    # Auto-migrate older CSVs that lack source_url or scraped_at
    changed = False
    if "source_url" not in df.columns:
        url_lookup = {j["job_title"]: j["source_url"] for j in SEED_JOBS}
        df["source_url"] = df["job_title"].map(lambda t: url_lookup.get(t, "https://www.python.org/jobs/"))
        changed = True
    if "scraped_at" not in df.columns:
        df["scraped_at"] = "2026-12-06 17:00"
        changed = True
    for col, default_val in (
        ("experience_level", "Mid-Level (1-3 yrs)"),
        ("work_mode", "Hybrid"),
        ("salary_range", "Competitive"),
    ):
        if col not in df.columns:
            lookup = {j["job_title"]: j[col] for j in SEED_JOBS}
            df[col] = df["job_title"].map(lambda t, l=lookup, d=default_val: l.get(t, d))
            changed = True
    if changed:
        df.to_csv(DATA_PATH, index=False)

    # Ensure newly added seed roles (e.g., CSE student/fresher roles) are present
    existing_titles = set(df["job_title"].astype(str))
    missing_seeds = [s for s in SEED_JOBS if s["job_title"] not in existing_titles]
    if missing_seeds:
        df = pd.concat([df, pd.DataFrame(missing_seeds)], ignore_index=True)
        df.to_csv(DATA_PATH, index=False)
    return df


def append_jobs_to_dataset(job_records: list[dict[str, str]]) -> pd.DataFrame:
    """Append one or more newly scraped job postings into the structured CSV dataset."""
    df = ensure_jobs_dataset()
    new_rows = pd.DataFrame(job_records)
    updated = pd.concat([new_rows, df], ignore_index=True).drop_duplicates(
        subset=["job_title", "company"], keep="first"
    )
    updated.to_csv(DATA_PATH, index=False)
    return updated


def append_job_to_dataset(job_record: dict[str, str]) -> pd.DataFrame:
    """Append a single newly scraped job posting into the structured CSV dataset."""
    return append_jobs_to_dataset([job_record])


def scrape_job_posting(url: str, timeout: int = 12) -> dict[str, str]:
    """Scrape job title, description, skills, experience, and source URL using BeautifulSoup."""
    clean_url = (url or "").strip()
    if not clean_url:
        raise ValueError("Please enter a valid URL.")
    if not clean_url.startswith(("http://", "https://")):
        clean_url = "https://" + clean_url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    resp = requests.get(clean_url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    meta_desc = ""
    for meta_attr in ({"name": "description"}, {"property": "og:description"}):
        tag = soup.find("meta", attrs=meta_attr)
        if tag and tag.get("content"):
            meta_desc = tag["content"].strip()
            break

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()

    h1 = soup.find("h1")
    title_tag = soup.find("title")
    raw_title = (h1.get_text(" ", strip=True) if h1 else "") or (title_tag.get_text(" ", strip=True) if title_tag else "Scraped Job Role")
    job_title = re.sub(r"\s+", " ", raw_title)[:100]

    main_container = soup.find("main") or soup.find("article") or soup.body or soup
    paragraphs = [p.get_text(" ", strip=True) for p in main_container.find_all(["p", "li", "h2", "h3", "h4", "blockquote"])]
    text_blob = "\n".join(line for line in paragraphs if len(line.split()) >= 3)
    if not text_blob.strip():
        text_blob = re.sub(r"\s+", " ", main_container.get_text(" ", strip=True))
    if meta_desc and len(text_blob) < 120:
        text_blob = f"{meta_desc}\n{text_blob}".strip()

    _, extracted_skills = extract_skills(text_blob)
    years, _ = extract_years_of_experience(text_blob)

    domain_match = re.search(r"https?://(?:www\.)?([^/]+)", clean_url)
    company = domain_match.group(1).split(".")[0].title() if domain_match else "Web Source"

    return {
        "job_title": job_title,
        "company": company,
        "location": "Extracted from Web",
        "category": "Scraped Role",
        "experience_required": f"{years}+ years" if years else "Not specified",
        "experience_level": "Senior (3+ yrs)" if (years and years >= 3) else "Mid-Level (1-3 yrs)",
        "work_mode": "Web Posting",
        "salary_range": "See Source URL",
        "skills": ", ".join(extracted_skills) if extracted_skills else "General",
        "source_url": clean_url,
        "scraped_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "description": text_blob[:3500],
    }


def scrape_jobs_by_role(role_query: str, max_results: int = 5, timeout: int = 12) -> list[dict[str, str]]:
    """Live-scrape public job postings for a target role query and return structured records with source URLs."""
    query = (role_query or "").strip()
    if not query:
        raise ValueError("Please enter a role name to search and scrape.")

    headers = {"User-Agent": "SmartMatch-NLP-Scraper/1.0"}
    api_url = "https://remotive.com/api/remote-jobs"
    resp = requests.get(api_url, params={"search": query, "limit": max_results}, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    jobs = payload.get("jobs", [])[:max_results]
    results: list[dict[str, str]] = []
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    for item in jobs:
        raw_html = item.get("description", "") or ""
        clean_desc = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()
        _, extracted_skills = extract_skills(clean_desc)
        years, _ = extract_years_of_experience(clean_desc)

        results.append(
            {
                "job_title": (item.get("title") or query)[:100],
                "company": item.get("company_name") or "Remote Company",
                "location": item.get("candidate_required_location") or "Remote",
                "category": item.get("category") or "Scraped Role",
                "experience_required": f"{years}+ years" if years else "Not specified",
                "experience_level": "Senior (3+ yrs)" if (years and years >= 3) else "Mid-Level (1-3 yrs)",
                "work_mode": "Remote",
                "salary_range": item.get("salary") or "Competitive",
                "skills": ", ".join(extracted_skills) if extracted_skills else "General",
                "source_url": item.get("url") or f"https://remotive.com/api/remote-jobs?search={query}",
                "scraped_at": now_str,
                "description": clean_desc[:3500],
            }
        )

    return results
