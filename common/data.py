# -*- coding: utf-8 -*-
"""Load dataset tập trung (thay 3 khối load lặp trong các rep_extract.py gốc).

Thêm dataset = thêm 1 entry vào TASK_REGISTRY (+ file JSON nếu kind == "json").
max_len / step KHÔNG ở đây vì phụ thuộc model, không phụ thuộc dataset
(đặt trong LLMSpec.per_task_len / EncoderSpec).
"""
import json
import os
from dataclasses import dataclass

DATA_ROOT = os.environ.get("DATA_ROOT", "dataset")


@dataclass
class TaskSpec:
    name: str
    class_num: int
    kind: str                 # "hf" | "json"
    # kind == "hf"
    hf_id: str = ""
    hf_config: str = ""
    text_col: str = "text"
    label_col: str = "label"
    train_split: str = "train"
    test_split: str = "test"
    # kind == "json": đọc <json_dir>/{train,test}.json dạng {"text": [...], "label": [...]}
    json_dir: str = ""


TASK_REGISTRY = {
    # SST-2: dùng validation làm test (test split của HF ẩn nhãn = -1), khớp code gốc.
    "sst2": TaskSpec("sst2", 2, "hf", hf_id="stanfordnlp/sst2",
                     text_col="sentence", test_split="validation"),
    "agnews": TaskSpec("agnews", 4, "hf", hf_id="fancyzhx/ag_news", text_col="text"),
    "mr": TaskSpec("mr", 2, "json", json_dir=os.path.join(DATA_ROOT, "MR")),
    "r8": TaskSpec("r8", 8, "json", json_dir=os.path.join(DATA_ROOT, "R8")),
    "r52": TaskSpec("r52", 52, "json", json_dir=os.path.join(DATA_ROOT, "R52")),
    # Biến thể MR để so 2 nguồn (xem plan, mục "MR — cảnh báo dữ liệu"):
    "mr_std": TaskSpec("mr_std", 2, "hf",
                       hf_id="cornell-movie-review-data/rotten_tomatoes", text_col="text"),
    "imdb": TaskSpec("imdb", 2, "hf", hf_id="stanfordnlp/imdb", text_col="text"),
}


def load_task_split(task, mode, spec=None):
    """mode ∈ {"train", "test"} -> (sents: list[str], labels: list[int])."""
    spec = spec or TASK_REGISTRY[task]
    if spec.kind == "hf":
        from datasets import load_dataset
        split = spec.train_split if mode == "train" else spec.test_split
        kwargs = {"name": spec.hf_config} if spec.hf_config else {}
        ds = load_dataset(spec.hf_id, **kwargs)[split]
        sents = list(ds[spec.text_col])
        labels = list(ds[spec.label_col])
    elif spec.kind == "json":
        path = os.path.join(spec.json_dir, f"{mode}.json")
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        sents, labels = d["text"], d["label"]
    else:
        raise ValueError(f"kind không hỗ trợ: {spec.kind}")
    return sents, labels
