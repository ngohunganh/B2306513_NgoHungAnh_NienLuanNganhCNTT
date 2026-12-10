import os
import csv
import sys
import time
import random
import argparse
from collections import defaultdict

from pyvi import ViTokenizer
from rouge_score import rouge_scorer
from summarizer import summarize

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def load_test_rows(path: str, limit: int | None = None, seed: int = 42) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("dataset") != "test":
                continue
            parts = row["content"].split("---$$$---")
            if len(parts) != 3:
                continue
            title, sapo, body = (p.strip() for p in parts)
            if len(body) < 50 or len(sapo) < 10:
                continue
            rows.append({
                "title": title,
                "sapo": sapo,
                "body": body,
                "label": (row.get("label") or "Khac").strip(),
            })

    if limit is not None and limit < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def normalize_vi_for_rouge(text: str) -> str:
    """Tách từ tiếng Việt và chuẩn hoá chữ thường để rouge_scorer tính đúng đơn vị từ."""
    return ViTokenizer.tokenize(text.lower().strip())


def evaluate_method(rows: list[dict], method: str, num_sentences: int, scorer) -> tuple[dict, dict]:
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    by_label = defaultdict(lambda: {"count": 0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0})

    start = time.time()
    for row in rows:
        pred = summarize(
            row["body"],
            num_sentences=num_sentences,
            title=row["title"],
            method=method,
        )
        norm_sapo = normalize_vi_for_rouge(row["sapo"])
        norm_pred = normalize_vi_for_rouge(pred)

        scores = scorer.score(norm_sapo, norm_pred)
        label = row["label"]
        by_label[label]["count"] += 1

        for key in totals:
            val = scores[key].fmeasure
            totals[key] += val
            by_label[label][key] += val

    elapsed = time.time() - start
    n = len(rows)

    overall = {
        "method": method,
        "count": n,
        "rouge1": totals["rouge1"] / n if n else 0.0,
        "rouge2": totals["rouge2"] / n if n else 0.0,
        "rougeL": totals["rougeL"] / n if n else 0.0,
        "total_time": elapsed,
        "avg_time": elapsed / n if n else 0.0,
    }
    return overall, by_label


def save_results_csv(overall_list: list[dict], label_stats: dict, out_dir: str = "results"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Lưu bảng so sánh tổng quan các phương pháp
    compare_path = os.path.join(out_dir, "ablation_comparison.csv")
    with open(compare_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "count", "rouge1", "rouge2", "rougeL", "total_time", "avg_time"],
        )
        writer.writeheader()
        for item in overall_list:
            writer.writerow({
                "method": item["method"],
                "count": item["count"],
                "rouge1": f"{item['rouge1']:.4f}",
                "rouge2": f"{item['rouge2']:.4f}",
                "rougeL": f"{item['rougeL']:.4f}",
                "total_time": f"{item['total_time']:.2f}",
                "avg_time": f"{item['avg_time']:.4f}",
            })

    # 2. Lưu bảng chi tiết theo chuyên mục của mô hình cuối cùng (hybrid)
    label_path = os.path.join(out_dir, "hybrid_by_category.csv")
    with open(label_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label", "count", "rouge1", "rouge2", "rougeL"],
        )
        writer.writeheader()
        for label, stat in sorted(label_stats.items(), key=lambda x: x[1]["count"], reverse=True):
            c = stat["count"]
            writer.writerow({
                "label": label,
                "count": c,
                "rouge1": f"{stat['rouge1'] / c:.4f}" if c else "0.0000",
                "rouge2": f"{stat['rouge2'] / c:.4f}" if c else "0.0000",
                "rougeL": f"{stat['rougeL'] / c:.4f}" if c else "0.0000",
            })

    print(f"\nDa luu ket qua thuc nghiem vao thu muc '{out_dir}/'")


def main():
    parser = argparse.ArgumentParser(description="Danh gia & so sanh cac mo hinh tom tat van ban")
    parser.add_argument("--data", type=str, default="merged_data.csv")
    parser.add_argument("--limit", type=int, default=200, help="So bai test toi da (dung None de chay het)")
    parser.add_argument("--num-sentences", type=int, default=2)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["lead", "tfidf", "sbert", "hybrid"],
        help="Danh sach phuong phap can doi chung",
    )
    args = parser.parse_args()

    rows = load_test_rows(args.data, limit=args.limit)
    print(f"Da tai {len(rows)} bai bao kiem thu tu '{args.data}'.\n")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    overall_results = []
    last_label_stats = {}

    header = f"{'Phuong phap':<12} | {'ROUGE-1':>8} | {'ROUGE-2':>8} | {'ROUGE-L':>8} | {'TB/bai (s)':>10}"
    print(header)
    print("-" * len(header))

    for method in args.methods:
        overall, by_label = evaluate_method(rows, method, args.num_sentences, scorer)
        overall_results.append(overall)
        last_label_stats = by_label
        print(
            f"{method:<12} | {overall['rouge1']:>8.4f} | {overall['rouge2']:>8.4f} | "
            f"{overall['rougeL']:>8.4f} | {overall['avg_time']:>10.4f}"
        )

    save_results_csv(overall_results, last_label_stats)


if __name__ == "__main__":
    main()