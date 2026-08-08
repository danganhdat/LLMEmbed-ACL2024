# -*- coding: utf-8 -*-
"""Tổng hợp kết quả từ results/results.jsonl thành bảng so sánh với paper.

Không train ở đây (dùng main.py để train từng task); script này chỉ gom + in bảng.

  python run_experiment.py                 # bảng markdown ra stdout + results/summary.md
"""
import argparse
import json
import os

# Baseline paper — method Cat+Co+Avg+Cat (accuracy).
PAPER_ACC = {"sst2": 0.9576, "mr": 0.9549, "agnews": 0.9583, "r8": 0.9822, "r52": 0.9568}
TASK_ORDER = ["sst2", "mr", "mr_std", "imdb", "agnews", "r8", "r52"]


def load_results(path):
    # Giữ bản ghi MỚI NHẤT cho mỗi (config, task).
    latest = {}
    if not os.path.exists(path):
        return latest
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            latest[(r["config"], r["task"])] = r
    return latest


def fmt(r):
    if r is None:
        return "—"
    acc = r.get("acc")
    f1 = r.get("f1", r.get("macro_f1"))
    return f"{acc:.4f} / {f1:.4f}" if f1 is not None else f"{acc:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.jsonl")
    ap.add_argument("--out", default="results/summary.md")
    args = ap.parse_args()

    latest = load_results(args.results)
    configs = sorted({c for (c, _t) in latest})
    tasks = [t for t in TASK_ORDER if any((c, t) in latest for c in configs)]

    header = ["task", "paper(Cat+Co+Avg+Cat)"] + configs
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for t in tasks:
        paper = f"{PAPER_ACC[t]:.4f}" if t in PAPER_ACC else "—"
        row = [t, paper] + [fmt(latest.get((c, t))) for c in configs]
        lines.append("| " + " | ".join(row) + " |")
    table = "\n".join(lines)

    print(table)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# LLMEmbed — bảng so sánh (acc / F1)\n\n" + table + "\n")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
