import csv
import sys
import time
import random
import argparse

from rouge_score import rouge_scorer
from summarizer import summarize

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def load_test_rows(path, limit=None, seed=42):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["dataset"] != "test":
                continue
            parts = row["content"].split("---$$$---")
            if len(parts) != 3:
                continue
            title, sapo, body = (p.strip() for p in parts)
            if len(body) < 50 or len(sapo) < 10:
                continue
            rows.append({"title": title, "sapo": sapo, "body": body, "label": row["label"]})
    if limit is not None and limit < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-sentences", type=int, default=2)
    args = parser.parse_args()

    rows = load_test_rows("merged_data.csv", limit=args.limit)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = 0
    start = time.time()

    for row in rows:
        pred = summarize(row["body"], num_sentences=args.num_sentences)
        scores = scorer.score(row["sapo"], pred)
        for key in totals:
            totals[key] += scores[key].fmeasure
        n += 1

    elapsed = time.time() - start

    print(f"So bai danh gia: {n}")
    print(f"Thoi gian chay: {elapsed:.1f}s ({elapsed/n:.2f}s/bai)" if n else "n/a")
    for key, total in totals.items():
        print(f"{key} F1 trung binh: {total/n:.4f}" if n else f"{key}: n/a")


if __name__ == "__main__":
    main()
