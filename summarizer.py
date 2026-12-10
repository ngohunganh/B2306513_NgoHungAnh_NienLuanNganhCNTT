import re
import numpy as np
import networkx as nx
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    """Chuẩn hoá khoảng trắng, loại bỏ ký tự thừa."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> list:
    """Tách câu dựa trên dấu kết thúc câu (., !, ?)."""
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if len(s.strip()) > 0]


def tokenize_sentences(sentences: list) -> list:
    """Tách từ tiếng Việt cho từng câu bằng pyvi (nối từ ghép bằng dấu gạch dưới)."""
    return [ViTokenizer.tokenize(s) for s in sentences]


def build_similarity_matrix(tokenized_sentences: list) -> np.ndarray:
    """Vector hoá câu bằng TF-IDF rồi tính ma trận tương đồng cosine."""
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(tokenized_sentences)
    similarity_matrix = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(similarity_matrix, 0)
    return similarity_matrix


def rank_sentences(similarity_matrix: np.ndarray) -> dict:
    """Áp dụng thuật toán TextRank (PageRank trên đồ thị câu)."""
    graph = nx.from_numpy_array(similarity_matrix)
    scores = nx.pagerank(graph)
    return scores


def summarize(text: str, num_sentences: int = 2) -> str:
    """Hàm chính: nhận văn bản gốc, trả về bản tóm tắt gồm num_sentences câu."""
    text = clean_text(text)
    sentences = split_sentences(text)

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    tokenized = tokenize_sentences(sentences)
    try:
        similarity_matrix = build_similarity_matrix(tokenized)
        scores = rank_sentences(similarity_matrix)
    except Exception:
        return " ".join(sentences[:num_sentences])

    ranked_idx = sorted(scores, key=scores.get, reverse=True)[:num_sentences]
    ranked_idx.sort()

    summary = " ".join(sentences[i] for i in ranked_idx)
    return summary