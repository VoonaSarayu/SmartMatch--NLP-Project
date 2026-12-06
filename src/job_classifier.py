"""Step 6: NLP & Machine Learning — Job Role Classification (TF-IDF + Logistic Regression)."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_TRAINING_CORPUS: list[tuple[str, str]] = [
    ("natural language processing spacy nltk transformers bert sentence transformers llm rag embeddings cosine similarity text mining tf-idf on-device ai quantization onnx tflite pytorch", "NLP & On-Device AI"),
    ("nlp engineer language model tokenizing lemmatization ner named entity recognition huggingface langchain faiss vector search", "NLP & On-Device AI"),
    ("on-device machine learning android edge ai model compression knowledge distillation tensorrt cpp python pytorch", "NLP & On-Device AI"),
    ("data scientist pandas numpy scikit-learn xgboost statistical modeling hypothesis testing ab testing sql postgresql power bi tableau plotly matplotlib", "Data Science & Analytics"),
    ("exploratory data analysis feature engineering regression classification clustering forecasting dashboard analytics streamlit", "Data Science & Analytics"),
    ("mlops cloud engineer docker kubernetes ci cd github actions aws sagemaker azure gcp terraform linux mlflow weights biases", "MLOps & Cloud Engineering"),
    ("distributed systems microservices model serving fastapi rest api monitoring deployment automation", "MLOps & Cloud Engineering"),
    ("full stack developer react nextjs typescript javascript nodejs fastapi django flask postgresql redis graphql rest api", "Full-Stack & Backend Engineering"),
    ("frontend backend software engineer web application microservices system design agile scrum unit testing", "Full-Stack & Backend Engineering"),
]


@dataclass
class JobClassificationResult:
    """Predicted job role category and class probability distribution."""

    predicted_category: str
    confidence_pct: float
    probabilities: dict[str, float]


def classify_role(text: str) -> JobClassificationResult:
    """Classify a resume or job description into its primary engineering role category."""
    if not (text or "").strip():
        return JobClassificationResult(
            predicted_category="Unclassified",
            confidence_pct=0.0,
            probabilities={},
        )

    texts = [doc for doc, _ in _TRAINING_CORPUS]
    labels = [lbl for _, lbl in _TRAINING_CORPUS]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train = vectorizer.fit_transform(texts)
    clf = LogisticRegression(C=2.5, max_iter=500)
    clf.fit(X_train, labels)

    X_test = vectorizer.transform([text.lower()])
    probs = clf.predict_proba(X_test)[0]
    classes = clf.classes_

    prob_map = {
        cls: round(float(p) * 100, 1)
        for cls, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    }
    top_cls = next(iter(prob_map))
    return JobClassificationResult(
        predicted_category=top_cls,
        confidence_pct=prob_map[top_cls],
        probabilities=prob_map,
    )
