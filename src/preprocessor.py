"""Text Mining & NLP Preprocessing pipeline (tokenization, cleaning, stopwords, lemmatization, N-grams)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Comprehensive English stopword set (used as zero-network fallback + merged with NLTK/spaCy)
_BASE_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had",
    "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "yourself", "yourselves", "etc", "via", "using",
    "also", "well", "within", "across", "including", "based", "strong", "ability",
}

# Tech tokens we want to preserve intact during tokenization
_TECH_TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9]+(?:[+#./-][a-zA-Z0-9+#]+)*"
)


@dataclass
class PreprocessingReport:
    """Outputs and text-mining telemetry from the preprocessing pipeline."""

    raw_text: str
    normalized_text: str
    cleaned_text: str
    raw_tokens: list[str]
    tokens_no_stop: list[str]
    stopwords_removed: list[str]
    stems: list[str]
    lemmas: list[str]
    raw_token_count: int
    clean_token_count: int
    unique_lemmas: int
    noise_reduction_pct: float
    lexical_diversity: float
    top_unigrams: list[tuple[str, int]]
    top_bigrams: list[tuple[str, int]]
    pos_distribution: dict[str, int]
    emails_found: list[str]
    urls_found: list[str]


def _get_stopwords() -> set[str]:
    stops = set(_BASE_STOPWORDS)
    try:
        from nltk.corpus import stopwords

        stops.update(stopwords.words("english"))
    except Exception:
        pass
    return stops


def _simple_lemmatize(token: str) -> str:
    """Lightweight deterministic fallback lemmatizer if NLTK WordNet/spaCy isn't available."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        if stem.endswith(("nn", "tt", "pp", "dd", "gg", "mm")):
            return stem[:-1]
        return stem
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "js", "ts")):
        return token[:-1]
    return token


def _simple_stem(token: str) -> str:
    """Lightweight fallback stemmer if NLTK PorterStemmer is unavailable."""
    for suffix in ("ational", "tional", "ization", "fulness", "iveness", "ousness", "ments", "ment", "ness", "ing", "ed", "ly", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _get_porter_stemmer():
    try:
        from nltk.stem import PorterStemmer

        return PorterStemmer()
    except Exception:
        return None


def _get_spacy_nlp():
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def _get_nltk_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
        # Probe to ensure wordnet corpus is downloaded
        lem.lemmatize("running")
        return lem
    except Exception:
        return None


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    apply_lemmatization: bool = True,
    nlp_model=None,
) -> PreprocessingReport:
    """Run full text mining & preprocessing pipeline on input text."""
    raw_text = text or ""

    # 1. Extract & mask PII/URLs before tokenizing
    emails_found = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", raw_text)
    urls_found = re.findall(r"https?://\S+|www\.\S+", raw_text)

    normalized = raw_text.lower()
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # 2. Tokenization (preserving tech symbols like c++, node.js, ci/cd)
    raw_tokens = _TECH_TOKEN_PATTERN.findall(normalized)
    raw_token_count = len(raw_tokens)

    # Filter pure numbers & 1-char noise (keep 'c', 'r')
    filtered_tokens = [
        t for t in raw_tokens
        if not t.isdigit() and (len(t) > 1 or t in {"c", "r"})
    ]

    # 3. Stopword removal
    stopwords = _get_stopwords() if remove_stopwords else set()
    tokens_no_stop = [t for t in filtered_tokens if t not in stopwords]
    stopwords_removed = list(dict.fromkeys(t for t in filtered_tokens if t in stopwords))

    # 3b. Stemming (PorterStemmer)
    stemmer = _get_porter_stemmer()
    stems = [stemmer.stem(tok) if stemmer else _simple_stem(tok) for tok in tokens_no_stop]

    # 4. Lemmatization & POS tagging
    pos_counts: Counter[str] = Counter()
    nlp = nlp_model if nlp_model is not None else _get_spacy_nlp()

    if nlp is not None and apply_lemmatization:
        doc = nlp(" ".join(tokens_no_stop[:5000]))
        lemmas = []
        for tok in doc:
            pos_counts[tok.pos_] += 1
            lemma = tok.lemma_.lower().strip()
            if lemma and lemma not in stopwords and not tok.is_punct and not tok.is_space:
                lemmas.append(lemma)
    else:
        nltk_lem = _get_nltk_lemmatizer() if apply_lemmatization else None
        lemmas = []
        for tok in tokens_no_stop:
            if apply_lemmatization:
                lemma = nltk_lem.lemmatize(tok) if nltk_lem else _simple_lemmatize(tok)
            else:
                lemma = tok
            lemmas.append(lemma)
            # Heuristic POS bucket when spaCy model is unavailable
            if tok.endswith(("ing", "ed", "ize", "ate")):
                pos_counts["VERB"] += 1
            elif tok.endswith(("tion", "ment", "ness", "ity", "er", "or")):
                pos_counts["NOUN"] += 1
            elif tok.endswith(("ive", "ous", "al", "ic", "able")):
                pos_counts["ADJ"] += 1
            else:
                pos_counts["NOUN/TECH"] += 1

    clean_token_count = len(lemmas)
    unique_lemmas = len(set(lemmas))
    noise_reduction_pct = (
        round(((raw_token_count - clean_token_count) / raw_token_count) * 100, 1)
        if raw_token_count > 0
        else 0.0
    )
    lexical_diversity = (
        round(unique_lemmas / clean_token_count, 3)
        if clean_token_count > 0
        else 0.0
    )

    # 5. Unigrams & Bigrams
    unigram_counts = Counter(lemmas)
    bigrams = [f"{lemmas[i]} {lemmas[i + 1]}" for i in range(len(lemmas) - 1)]
    bigram_counts = Counter(bigrams)

    return PreprocessingReport(
        raw_text=raw_text,
        normalized_text=normalized,
        cleaned_text=" ".join(lemmas),
        raw_tokens=raw_tokens,
        tokens_no_stop=tokens_no_stop,
        stopwords_removed=stopwords_removed,
        stems=stems,
        lemmas=lemmas,
        raw_token_count=raw_token_count,
        clean_token_count=clean_token_count,
        unique_lemmas=unique_lemmas,
        noise_reduction_pct=noise_reduction_pct,
        lexical_diversity=lexical_diversity,
        top_unigrams=unigram_counts.most_common(15),
        top_bigrams=bigram_counts.most_common(12),
        pos_distribution=dict(pos_counts.most_common()),
        emails_found=emails_found,
        urls_found=urls_found,
    )
