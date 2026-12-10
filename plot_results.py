import os
import csv
import matplotlib.pyplot as plt
import numpy as np

# Cấu hình font hiển thị tiếng Việt rõ nét trên Windows
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

METHOD_LABELS = {
    "lead": "Lead-2\n(2 câu đầu)",
    "tfidf": "TF-IDF\n+ TextRank",
    "sbert": "Vietnamese-SBERT\n+ TextRank",
    "hybrid": "Hybrid\n(Đề xuất)",
}


def load_csv(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file: {path}. Hãy chạy evaluate.py trước.")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_ablation_comparison(rows: list[dict], out_path: str):
    """Biểu đồ cột nhóm so sánh ROUGE-1, ROUGE-2, ROUGE-L giữa các mô hình."""
    methods = [METHOD_LABELS.get(r["method"], r["method"]) for r in rows]
    r1 = [float(r["rouge1"]) for r in rows]
    r2 = [float(r["rouge2"]) for r in rows]
    rl = [float(r["rougeL"]) for r in rows]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=300)
    rects1 = ax.bar(x - width, r1, width, label="ROUGE-1", color="#2563eb")
    rects2 = ax.bar(x, r2, width, label="ROUGE-2", color="#60a5fa")
    rects3 = ax.bar(x + width, rl, width, label="ROUGE-L", color="#0f172a")

    ax.set_ylabel("Điểm F1 trung bình", fontsize=11, fontweight="bold")
    ax.set_title("So sánh hiệu năng các phương pháp tóm tắt văn bản tiếng Việt", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10)
    ax.set_ylim(0, max(r1 + r2 + rl) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="upper right")

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ so sánh mô hình: {out_path}")


def plot_category_breakdown(rows: list[dict], out_path: str, top_n: int = 10):
    """Biểu đồ cột ngang đánh giá mô hình Hybrid theo từng chuyên mục báo chí."""
    rows = sorted(rows, key=lambda r: int(r["count"]), reverse=True)[:top_n]
    rows.reverse()  # Đảo ngược để chuyên mục nhiều bài nhất nằm trên cùng

    labels = [f"{r['label']} (n={r['count']})" for r in rows]
    r1 = [float(r["rouge1"]) for r in rows]
    rl = [float(r["rougeL"]) for r in rows]

    y = np.arange(len(labels))
    height = 0.35

    fig, ax = plt.subplots(figsize=(9, max(4.5, len(labels) * 0.55)), dpi=300)
    rects1 = ax.barh(y + height / 2, r1, height, label="ROUGE-1", color="#2563eb")
    rects2 = ax.barh(y - height / 2, rl, height, label="ROUGE-L", color="#93c5fd")

    ax.set_xlabel("Điểm F1 trung bình", fontsize=11, fontweight="bold")
    ax.set_title("Hiệu năng mô hình Hybrid theo từng chuyên mục báo chí", fontsize=13, fontweight="bold", pad=12)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlim(0, max(r1 + rl) * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="lower right")

    for rects in (rects1, rects2):
        for rect in rects:
            w = rect.get_width()
            ax.annotate(
                f"{w:.4f}",
                xy=(w, rect.get_y() + rect.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ theo chuyên mục: {out_path}")


def main():
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    ablation_rows = load_csv(os.path.join(out_dir, "ablation_comparison.csv"))
    category_rows = load_csv(os.path.join(out_dir, "hybrid_by_category.csv"))

    plot_ablation_comparison(ablation_rows, os.path.join(out_dir, "chart_ablation_rouge.png"))
    plot_category_breakdown(category_rows, os.path.join(out_dir, "chart_category_rouge.png"))


if __name__ == "__main__":
    main()