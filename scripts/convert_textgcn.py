# -*- coding: utf-8 -*-
"""Chuẩn bị dữ liệu MR / R8 / R52 về JSON {"text": [...], "label": [...]}.

Nguồn: corpus TextGCN (github.com/yao8839836/text_gcn). R8/R52 có split cố định
KHỚP đúng size trong paper (R8 5485/2189, R52 6532/2568) -> gần chắc là nguồn gốc.

Định dạng TextGCN:
  data/<name>.txt          : mỗi dòng "doc_id \\t train|test \\t label"
  data/corpus/<name>.clean.txt : text đã làm sạch, 1 dòng / doc (căn theo index)

Cách dùng (chạy nơi có mạng):
  python scripts/convert_textgcn.py                 # tải cả mr, R8, R52
  python scripts/convert_textgcn.py --tasks R8 R52  # chỉ vài tập
  python scripts/convert_textgcn.py --data-root dataset

CẢNH BÁO MR: paper báo MR 40000/10000 (tổng 50k), KHÔNG khớp MR chuẩn (~10.6k).
Nhiều khả năng "MR" của paper thực chất là IMDB. Script này tạo MR chuẩn từ TextGCN
(mr_std ~ tương đương). Nếu muốn khớp con số paper, dùng task 'imdb' trong
common/data.py (HF stanfordnlp/imdb, 25k/25k) và re-split 40k/10k.
"""
import argparse
import json
import os
import urllib.request

RAW = "https://raw.githubusercontent.com/yao8839836/text_gcn/master/data"

# task_name_textgcn -> thư mục output (khớp TASK_REGISTRY trong common/data.py)
OUT_DIR = {"mr": "MR", "R8": "R8", "R52": "R52"}


def fetch(url):
    print(f"  GET {url}")
    with urllib.request.urlopen(url) as r:
        return r.read().decode("utf-8", errors="replace").splitlines()


def convert(name, data_root):
    meta = fetch(f"{RAW}/{name}.txt")
    texts = fetch(f"{RAW}/corpus/{name}.clean.txt")
    if len(meta) != len(texts):
        print(f"  [warn] {name}: meta {len(meta)} dòng != text {len(texts)} dòng; "
              f"căn theo min.")
    n = min(len(meta), len(texts))

    label_set = sorted({meta[i].split("\t")[2] for i in range(n) if len(meta[i].split("\t")) >= 3})
    label2id = {lab: i for i, lab in enumerate(label_set)}

    splits = {"train": {"text": [], "label": []}, "test": {"text": [], "label": []}}
    for i in range(n):
        parts = meta[i].split("\t")
        if len(parts) < 3:
            continue
        split = "train" if parts[1] == "train" else "test"
        splits[split]["text"].append(texts[i].strip())
        splits[split]["label"].append(label2id[parts[2]])

    out = os.path.join(data_root, OUT_DIR[name])
    os.makedirs(out, exist_ok=True)
    for split in ("train", "test"):
        with open(os.path.join(out, f"{split}.json"), "w", encoding="utf-8") as f:
            json.dump(splits[split], f, ensure_ascii=False)
    print(f"  {name}: {len(label2id)} lớp | "
          f"train {len(splits['train']['label'])} | test {len(splits['test']['label'])} "
          f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["mr", "R8", "R52"],
                    choices=list(OUT_DIR))
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "dataset"))
    args = ap.parse_args()
    for name in args.tasks:
        print(f"[{name}]")
        convert(name, args.data_root)


if __name__ == "__main__":
    main()
