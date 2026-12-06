"""Curated realistic sample Resume & Job Description pairs (plus in-memory PDF generator)."""

from __future__ import annotations

SAMPLE_SCENARIOS: dict[str, dict[str, str]] = {
    "Samsung Research — On-Device NLP & AI Engineer (Strong Fit)": {
        "resume": """AARAV SHARMA
Senior NLP & Machine Learning Engineer | Bengaluru, India
aarav.sharma@email.com | https://github.com/aarav-nlp

SUMMARY
Machine Learning and NLP Engineer with 4+ years of experience building low-latency language models, semantic search pipelines, and on-device AI solutions in Python and C++.

EXPERIENCE
Senior ML Engineer — Mobile AI Labs (2022 - Present)
- Engineered an on-device semantic search and intent classification engine using Sentence-Transformers (all-MiniLM-L6-v2), ONNX Runtime, and PyTorch, reducing inference latency by 42%.
- Built named entity recognition (NER) and text mining pipelines with spaCy, NLTK, TF-IDF, and Scikit-learn for automated document understanding.
- Applied model quantization and knowledge distillation to deploy transformer models on Android devices via TFLite.
- Containerized training and evaluation microservices using Docker, FastAPI, Git, and CI/CD (GitHub Actions).

NLP Engineer — DataPulse Analytics (2020 - 2022)
- Developed RAG (Retrieval-Augmented Generation) chatbots using LangChain, FAISS, and Hugging Face Transformers.
- Implemented Bag-of-Words, TF-IDF, and cosine similarity scoring for resume screening and enterprise search.
- Wrote automated unit tests with pytest and collaborated in Agile/Scrum sprints.

EDUCATION
M.Tech in Computer Science (Artificial Intelligence), IIIT Hyderabad (2018 - 2020)
B.Tech in Electronics and Communication Engineering, NIT Surathkal (2014 - 2018)

SKILLS
Python, C++, SQL, PyTorch, Transformers, Sentence-Transformers, spaCy, NLTK, Scikit-learn, ONNX, TFLite, Quantization, RAG, FAISS, FastAPI, Docker, Git, Linux, Pytest""",
        "jd": """Samsung Research — Senior NLP & On-Device AI Engineer
Location: Bengaluru | Experience: 3+ years

About the Role:
We are seeking an experienced NLP & Machine Learning Engineer to build next-generation on-device intelligence, semantic understanding, and text mining pipelines for Galaxy AI experiences.

Key Responsibilities:
- Design and optimize lightweight transformer models (BERT, Sentence-Transformers, all-MiniLM-L6-v2) for on-device AI and semantic similarity scoring.
- Build robust text preprocessing, NER (spaCy), TF-IDF, and document parsing pipelines for real-time user workflows.
- Compress and deploy neural models using model quantization, knowledge distillation, ONNX, TensorRT, or TFLite on Android / edge devices.
- Collaborate with cross-functional teams using Python, C++, PyTorch, Docker, Kubernetes, and CI/CD pipelines.

Required Qualifications:
- Bachelor's or Master's degree in Computer Science, Artificial Intelligence, or Electronics and Communication.
- 3+ years of hands-on experience with Python, PyTorch, Hugging Face Transformers, spaCy, and Scikit-learn.
- Strong foundation in NLP, Cosine Similarity, Embeddings, RAG, and Vector Search (FAISS).
- Experience with ONNX, TFLite, Quantization, and C++ for low-latency edge deployment.
- Familiarity with Docker, Git, Linux, and Unit Testing (pytest).""",
    },
    "Machine Learning Engineer — Search & Recommendations (Skill-Gap Demo)": {
        "resume": """PRIYA NAIR
Data Scientist & Python Developer | Hyderabad, India
priya.nair@email.com

SUMMARY
Data Scientist with 2.5 years of experience in statistical modeling, exploratory data analysis, and classical machine learning pipelines.

EXPERIENCE
Data Scientist — InsightWave (2022 - Present)
- Built customer churn and demand forecasting models using Python, Pandas, NumPy, and Scikit-learn (XGBoost, Random Forest).
- Created interactive executive dashboards in Power BI, Matplotlib, and Plotly for product stakeholders.
- Designed SQL queries on PostgreSQL and performed A/B testing for marketing campaigns.
- Built prototype internal web apps using Streamlit and Flask.

EDUCATION
B.Tech in Computer Science, VIT Vellore (2018 - 2022)

SKILLS
Python, SQL, Pandas, NumPy, Scikit-learn, XGBoost, PostgreSQL, Power BI, Plotly, Streamlit, Flask, Git, A/B Testing""",
        "jd": """Senior Machine Learning Engineer — Semantic Search & Recommendations
Experience: 4+ years

Responsibilities:
- Architect large-scale semantic search and ranking systems using PyTorch, Hugging Face Transformers, and Sentence-Transformers.
- Implement distributed data pipelines with Apache Spark and Kafka on AWS (SageMaker, S3).
- Build and maintain vector databases (FAISS, Pinecone, Elasticsearch) for low-latency retrieval.
- Deploy production ML microservices with FastAPI, Docker, Kubernetes, and MLflow.

Requirements:
- 4+ years of industry experience in Machine Learning and NLP.
- Strong proficiency in Python, PyTorch, Transformers, Embeddings, and Cosine Similarity.
- Production experience with AWS, Docker, Kubernetes, CI/CD, and Apache Spark.
- Master's or Bachelor's degree in Computer Science or Data Science.""",
    },
    "CSE Fresher — Software Development Engineer (SDE-1)": {
        "resume": """ROHAN VERMA
B.Tech Computer Science & Engineering (2022 - 2026) | NIT Trichy
rohan.verma@email.com | https://github.com/rohan-cse

SUMMARY
Final-year B.Tech CSE student with strong foundations in Data Structures & Algorithms, Object-Oriented Programming, Backend APIs, and Machine Learning projects.

EXPERIENCE & PROJECTS
Software Engineering Intern — TechNova (May 2025 - Jul 2025)
- Built REST APIs in Python (FastAPI) and PostgreSQL, reducing query latency by 28%.
- Wrote unit tests with pytest and containerized services using Docker and Git on Linux.

Academic NLP Project — Smart Campus Assistant
- Implemented TF-IDF, cosine similarity, and Scikit-learn text classification in Python.

EDUCATION
B.Tech in Computer Science and Engineering, NIT Trichy (2022 - 2026)

SKILLS
C++, Java, Python, SQL, Data Structures, Algorithms, OOP, FastAPI, PostgreSQL, Docker, Git, Linux, REST API, Pytest, Scikit-learn""",
        "jd": """Samsung R&D Institute — Software Development Engineer (SDE-1)
Location: Bengaluru / Noida | Experience: 0-1 years (CSE Fresher)

Responsibilities:
- Design and implement scalable backend services and system components in C++, Java, or Python.
- Write clean, well-tested code using unit testing (pytest), Git, Linux, and Docker.
- Collaborate with engineering teams on REST APIs, SQL databases, and system design.

Requirements:
- B.Tech / M.Tech in Computer Science or Electronics.
- Strong command of Data Structures, Algorithms, Object-Oriented Programming (OOP), and System Design.
- Hands-on experience with C++, Java, Python, SQL, Git, and Docker.""",
    },
    "AI / ML Intern — Data Science & NLP (B.Tech CSE)": {
        "resume": """ANANYA REDDY
B.Tech CSE (AI & Data Science) | IIIT Bangalore
ananya.reddy@email.com | https://github.com/ananya-ai

SUMMARY
CSE undergraduate passionate about Natural Language Processing, Data Science, and interactive ML web applications.

PROJECTS
Sentiment & Topic Analyzer (2025)
- Built a text mining pipeline using NLTK, spaCy, TF-IDF, and Scikit-learn for product review classification (89% accuracy).
- Created an interactive Streamlit dashboard with Plotly visualizations and Pandas data processing.

EDUCATION
B.Tech in Computer Science (Artificial Intelligence), IIIT Bangalore (2022 - 2026)

SKILLS
Python, SQL, Pandas, NumPy, Scikit-learn, NLTK, spaCy, TF-IDF, Streamlit, Plotly, Git""",
        "jd": """InnovateAI Labs — AI / Machine Learning Intern (B.Tech CSE)
Location: Hyderabad | Experience: 0 years (Internship)

Responsibilities:
- Assist in text preprocessing, dataset curation, and NLP model training using Python, PyTorch, and Scikit-learn.
- Build semantic similarity prototypes using Sentence-Transformers, Pandas, and NumPy.
- Present model metrics in interactive Streamlit dashboards.

Requirements:
- Pursuing B.Tech / M.Tech in Computer Science or Artificial Intelligence.
- Familiarity with Python, Natural Language Processing, PyTorch, Scikit-learn, Pandas, NumPy, and Git.""",
    },
}


def generate_sample_pdf_bytes(text: str) -> bytes:
    """Create a clean, valid PDF in memory from plain text using PyMuPDF for testing PDF upload."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    rect = pymupdf.Rect(50, 50, 545, 792)
    page.insert_textbox(rect, text, fontsize=10.5, fontname="helv", align=0)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
