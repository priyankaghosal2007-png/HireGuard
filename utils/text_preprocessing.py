"""NLTK-based text cleaning and feature preparation utilities."""

from __future__ import annotations

import html
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import WhitespaceTokenizer, word_tokenize

# Fallback English stopwords in case NLTK corpus download is unavailable offline.
FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "this", "these", "those",
    "they", "them", "their", "you", "your", "we", "our", "us", "i", "me",
    "my", "can", "could", "would", "should", "shall", "may", "might", "do",
    "does", "did", "doing", "had", "having", "if", "into", "about", "above",
    "after", "again", "all", "am", "any", "because", "before", "being",
    "below", "between", "both", "but", "down", "during", "each", "few",
    "further", "here", "how", "more", "most", "other", "out", "over", "own",
    "same", "she", "so", "some", "such", "than", "then", "there", "through",
    "too", "under", "until", "up", "very", "what", "when", "where", "which",
    "while", "who", "whom", "why",
}

NEGATION_WORDS = {"no", "not", "nor", "never"}

_NLTK_READY = False
_STOPWORDS_SET: set[str] | None = None
_LEMMATIZER: WordNetLemmatizer | None = None
_WS_TOKENIZER = WhitespaceTokenizer()


def ensure_nltk_resources(download_if_missing: bool = True) -> None:
    """Ensure required NLTK corpora are loaded, downloading quietly if needed."""
    global _NLTK_READY, _STOPWORDS_SET, _LEMMATIZER
    if _NLTK_READY:
        return

    tmp_nltk_dir = str(Path(tempfile.gettempdir()) / "nltk_data")
    if tmp_nltk_dir not in nltk.data.path:
        nltk.data.path.append(tmp_nltk_dir)

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if download_if_missing:
                try:
                    download_dir = tmp_nltk_dir if (os.getenv("VERCEL") or os.getenv("VERCEL_ENV")) else None
                    nltk.download(package_name, download_dir=download_dir, quiet=True)
                except Exception:
                    pass

    try:
        loaded_sw = set(stopwords.words("english")) - NEGATION_WORDS
    except LookupError:
        loaded_sw = FALLBACK_STOPWORDS

    _STOPWORDS_SET = loaded_sw
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("jobs")
        _LEMMATIZER = lemmatizer
    except LookupError:
        _LEMMATIZER = None

    _NLTK_READY = True


def clean_text(text: Any) -> str:
    """Clean, normalize, tokenize, remove stopwords, and lemmatize raw text."""
    ensure_nltk_resources(download_if_missing=True)

    if text is None:
        return ""
    raw = str(text)
    if not raw.strip():
        return ""

    # Unescape HTML entities and strip HTML tags
    raw = html.unescape(raw)
    raw = re.sub(r"<[^>]+>", " ", raw)

    # Replace URLs and emails with structural tokens before removing symbols
    raw = re.sub(r"https?://\S+|www\.\S+", " urltoken ", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " emailtoken ", raw)

    # Normalize case and keep alphabetic words
    raw = raw.lower()
    raw = re.sub(r"[^a-z\s]", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()

    if not raw:
        return ""

    # Since punctuation was stripped above, WhitespaceTokenizer matches word_tokenize
    # at a fraction of the CPU cost on large datasets.
    tokens = _WS_TOKENIZER.tokenize(raw)

    sw = _STOPWORDS_SET or FALLBACK_STOPWORDS
    cleaned_tokens: list[str] = []
    for token in tokens:
        if len(token) <= 1 or token in sw:
            continue
        if _LEMMATIZER is not None:
            token = _lemmatize_cached(token)
        cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)


@lru_cache(maxsize=50000)
def _lemmatize_cached(token: str) -> str:
    """Memoized WordNet lemmatization for fast batch preprocessing."""
    if _LEMMATIZER is None:
        return token
    try:
        return _LEMMATIZER.lemmatize(token)
    except LookupError:
        return token


def combine_job_fields(record: dict[str, Any]) -> str:
    """Combine structured job posting fields into one text string for vectorization."""
    parts: list[str] = []
    ordered_keys = [
        "title",
        "employment_type",
        "location",
        "department",
        "salary_range",
        "salary",
        "company_name",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "industry",
        "function",
    ]
    for key in ordered_keys:
        val = record.get(key)
        if val is not None:
            val_str = str(val).strip()
            if val_str and val_str.lower() != "nan":
                parts.append(val_str)
    return " ".join(parts)
