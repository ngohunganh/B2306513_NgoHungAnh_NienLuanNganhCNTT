import re
import numpy as np
import networkx as nx
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Lazy-load mô hình SBERT để không tốn RAM nếu chỉ chạy baseline TF-IDF
_SBERT_MODEL = None
_SBERT_MODEL_NAME = "keepitreal/vietnamese-sbert"

# Danh sách từ viết tắt tiếng Việt/báo chí phổ biến tránh tách nhầm câu
ABBREVIATIONS = [
    "TP.", "PGS.", "TS.", "ThS.", "GS.", "BS.", "KS.", "CN.",
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Co.", "Ltd.",
    "TNHH.", "CP.", "Q.", "P.", "TX.", "TT.", "UBND.", "HĐND.",
    "TW.", "BCH.", "GS.TS.", "PGS.TS.", "v.v."
]


def get_sbert_model():
    """Khởi tạo và cache mô hình Vietnamese-SBERT trên CPU."""
    global _SBERT_MODEL
    if _SBERT_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _SBERT_MODEL = SentenceTransformer(_SBERT_MODEL_NAME, device="cpu")
    return _SBERT_MODEL


def clean_text(text: str) -> str:
    """Chuẩn hoá khoảng trắng, dấu ngoặc và ký tự thừa."""
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> list[str]:
    """Tách câu bảo vệ từ viết tắt, hỗ trợ cả văn bản chuẩn lẫn dữ liệu viết thường."""
    abbrevs = [
        "TP.", "PGS.", "TS.", "ThS.", "GS.", "BS.", "KS.",
        "UBND.", "HĐND.", "TNHH.", "CP.", "QĐ.", "NĐ.", "TT.",
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "vs.", "etc."
    ]
    protected = text
    for i, abbr in enumerate(abbrevs):
        protected = re.sub(re.escape(abbr), f"__ABBR_{i}__", protected, flags=re.IGNORECASE)

    # Tách theo dấu kết thúc câu (. ! ? …) theo sau là khoảng trắng và chữ cái (hoa hoặc thường)
    raw_sentences = re.split(r'(?<=[.!?…])\s+(?=[A-ZĐÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸa-zđàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹ"“])', protected)

    sentences = []
    for s in raw_sentences:
        for i, abbr in enumerate(abbrevs):
            s = s.replace(f"__ABBR_{i}__", abbr)
        s = s.strip()
        if len(s) > 1:  # bỏ qua các mảnh dấu câu đơn lẻ như "."
            sentences.append(s)
    return sentences


def tokenize_sentences(sentences: list[str]) -> list[str]:
    """Tách từ tiếng Việt bằng pyvi."""
    return [ViTokenizer.tokenize(s) for s in sentences]


def compute_tfidf_similarity(tokenized_sentences: list[str], tokenized_title: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Tính ma trận tương đồng TF-IDF giữa các câu và vector tương đồng với tiêu đề."""
    corpus = tokenized_sentences + ([tokenized_title] if tokenized_title else [])
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    sent_vectors = tfidf_matrix[:len(tokenized_sentences)]
    sim_matrix = cosine_similarity(sent_vectors)
    np.fill_diagonal(sim_matrix, 0.0)

    if tokenized_title:
        title_vector = tfidf_matrix[-1]
        title_sim = cosine_similarity(sent_vectors, title_vector).flatten()
    else:
        title_sim = np.zeros(len(tokenized_sentences))

    return sim_matrix, title_sim


def compute_sbert_similarity(tokenized_sentences: list[str], tokenized_title: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Gộp câu và tiêu đề vào 1 lần encode duy nhất để tăng tốc gấp đôi trên CPU."""
    model = get_sbert_model()
    inputs = tokenized_sentences + ([tokenized_title] if tokenized_title else [])
    embeddings = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)

    sent_embeddings = embeddings[:len(tokenized_sentences)]
    sim_matrix = np.clip(np.matmul(sent_embeddings, sent_embeddings.T), 0.0, 1.0)
    np.fill_diagonal(sim_matrix, 0.0)

    if tokenized_title:
        title_embedding = embeddings[-1]
        title_sim = np.clip(np.matmul(sent_embeddings, title_embedding), 0.0, 1.0)
    else:
        title_sim = np.zeros(len(tokenized_sentences))

    return sim_matrix, title_sim


def compute_position_weights(n_sentences: int) -> np.ndarray:
    """Trọng số vị trí bám sát đặc trưng kim tự tháp ngược của báo chí."""
    indices = np.arange(n_sentences, dtype=float)
    weights = np.exp(-0.25 * indices) + 0.15
    return weights / weights.sum()


def build_personalization_vector(
    n_sentences: int,
    title_sim: np.ndarray,
    use_title_bias: bool = True,
    use_position_bias: bool = True,
) -> dict[int, float] | None:
    """Tạo vector cá nhân hoá cho Personalized PageRank."""
    if not use_title_bias and not use_position_bias:
        return None

    score = np.ones(n_sentences, dtype=float)

    if use_position_bias:
        pos_w = compute_position_weights(n_sentences)
        score = score * (0.5 + pos_w * n_sentences)

    if use_title_bias and np.sum(title_sim) > 0:
        norm_title = title_sim / (np.max(title_sim) + 1e-8)
        score = score * (0.5 + norm_title)

    if np.sum(score) <= 0:
        return None

    score = score / np.sum(score)
    return {i: float(score[i]) for i in range(n_sentences)}


def select_sentences_mmr(
    scores: dict[int, float],
    sim_matrix: np.ndarray,
    num_sentences: int,
    lambda_param: float = 0.7,
) -> list[int]:
    """
    Maximal Marginal Relevance (MMR):
    Chọn câu vừa có điểm PageRank cao, vừa ít trùng lặp nội dung với các câu đã chọn.
    """
    n = len(scores)
    max_score = max(scores.values()) if scores else 1.0
    norm_scores = {i: (scores[i] / max_score if max_score > 0 else 0.0) for i in range(n)}

    selected = []
    candidates = list(range(n))

    while len(selected) < min(num_sentences, n) and candidates:
        best_idx = None
        best_mmr = -1e9

        for idx in candidates:
            relevance = norm_scores[idx]
            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(sim_matrix[idx][s] for s in selected)

            mmr_score = lambda_param * relevance - (1.0 - lambda_param) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        selected.append(best_idx)
        candidates.remove(best_idx)

    selected.sort()
    return selected


def summarize_with_details(
    text: str,
    num_sentences: int = 2,
    title: str = "",
    method: str = "hybrid",
    alpha: float = 0.75,
    use_title_bias: bool = True,
    use_position_bias: bool = True,
    use_mmr: bool = True,
    mmr_lambda: float = 0.85,
) -> dict:
    """
    Hàm tóm tắt đầy đủ trả về cả kết quả lẫn metadata phục vụ đánh giá và hiển thị UI.
    Các chế độ `method`:
      - "lead": Lấy num_sentences câu đầu tiên (Baseline 0)
      - "tfidf": TF-IDF + TextRank thuần (Baseline 1)
      - "sbert": Vietnamese-SBERT + TextRank
      - "hybrid": Kết hợp (alpha * SBERT + (1 - alpha) * TF-IDF) + Title/Position Bias + MMR
    """
    text = clean_text(text)
    title = clean_text(title)
    sentences = split_sentences(text)
    n_sentences = len(sentences)

    if n_sentences == 0:
        return {
            "summary": "",
            "sentences": [],
            "selected_indices": [],
            "scores": [],
            "method": method,
            "compression_ratio": 0.0,
        }

    if n_sentences <= num_sentences or method == "lead":
        selected_idx = list(range(min(num_sentences, n_sentences)))
        summary = " ".join(sentences[i] for i in selected_idx)
        dummy_scores = [1.0 if i in selected_idx else 0.0 for i in range(n_sentences)]
        return {
            "summary": summary,
            "sentences": sentences,
            "selected_indices": selected_idx,
            "scores": dummy_scores,
            "method": method,
            "compression_ratio": round(len(summary.split()) / max(len(text.split()), 1), 4),
        }

    tokenized_sents = tokenize_sentences(sentences)
    tokenized_title = ViTokenizer.tokenize(title) if title else ""

    try:
        if method == "tfidf":
            sim_matrix, title_sim = compute_tfidf_similarity(tokenized_sents, tokenized_title)
        elif method == "sbert":
            sim_matrix, title_sim = compute_sbert_similarity(tokenized_sents, tokenized_title)
        elif method == "hybrid":
            tfidf_sim, tfidf_title = compute_tfidf_similarity(tokenized_sents, tokenized_title)
            sbert_sim, sbert_title = compute_sbert_similarity(tokenized_sents, tokenized_title)
            sim_matrix = alpha * sbert_sim + (1.0 - alpha) * tfidf_sim
            title_sim = alpha * sbert_title + (1.0 - alpha) * tfidf_title
        else:
            raise ValueError(f"Phương pháp không hợp lệ: {method}")

        # Áp dụng cá nhân hóa cho sbert/hybrid (hoặc khi bật cờ bias)
        apply_title = use_title_bias and method in ("sbert", "hybrid")
        apply_pos = use_position_bias and method in ("sbert", "hybrid")
        personalization = build_personalization_vector(
            n_sentences, title_sim, use_title_bias=apply_title, use_position_bias=apply_pos
        )

        graph = nx.from_numpy_array(sim_matrix)
        scores = nx.pagerank(graph, personalization=personalization, max_iter=200)

        if use_mmr and method in ("sbert", "hybrid"):
            selected_idx = select_sentences_mmr(scores, sim_matrix, num_sentences, lambda_param=mmr_lambda)
        else:
            selected_idx = sorted(scores, key=scores.get, reverse=True)[:num_sentences]
            selected_idx.sort()

    except Exception:
        selected_idx = list(range(num_sentences))
        scores = {i: 0.0 for i in range(n_sentences)}

    summary = " ".join(sentences[i] for i in selected_idx)
    score_list = [round(float(scores.get(i, 0.0)), 6) for i in range(n_sentences)]

    return {
        "summary": summary,
        "sentences": sentences,
        "selected_indices": selected_idx,
        "scores": score_list,
        "method": method,
        "compression_ratio": round(len(summary.split()) / max(len(text.split()), 1), 4),
    }


def summarize(text: str, num_sentences: int = 2, title: str = "", method: str = "hybrid") -> str:
    """Hàm tương thích ngược với giao diện cũ, mặc định dùng mô hình Hybrid cải tiến."""
    result = summarize_with_details(text=text, num_sentences=num_sentences, title=title, method=method)
    return result["summary"]