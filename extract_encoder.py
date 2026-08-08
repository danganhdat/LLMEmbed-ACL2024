# -*- coding: utf-8 -*-
"""Trích xuất embedding encoder tổng quát (thay bert_embedding/ + roberta_embedding/).

Dùng AutoModel cho mọi encoder. Pooling theo config: pooler (BERT) | cls (RoBERTa/
DeBERTa) | mean (e5/bge, mean có attention-mask).

Ví dụ (encoder thứ 0 = BERT, thứ 1 = RoBERTa trong config):
    python extract_encoder.py --config configs/repro.yaml --encoder-index 0 --task sst2
    python extract_encoder.py --config configs/repro.yaml --encoder-index 1 --task sst2
"""
import argparse
import os

import torch
from tqdm import trange
from transformers import AutoModel, AutoTokenizer

from common.config import load_config, emb_dir
from common.data import load_task_split
from common.extract import log_env, masked_mean, save_reps


def pool(out, enc, pooling):
    if pooling == "pooler":
        return out.pooler_output
    if pooling == "cls":
        return out.last_hidden_state[:, 0, :]
    if pooling == "mean":
        return masked_mean(out.last_hidden_state, enc["attention_mask"])
    raise ValueError(f"pooling không hỗ trợ: {pooling}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder-index", type=int, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = cfg.encoders[args.encoder_index]
    device = args.device
    log_env(device)

    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(spec.id, token=token)
    model = AutoModel.from_pretrained(spec.id, token=token).to(device)
    model.eval()

    out_dir = emb_dir(cfg, f"enc{args.encoder_index}", args.task)
    modes = ["train", "test"] if args.split == "both" else [args.split]
    for mode in modes:
        sents, _ = load_task_split(args.task, mode)
        if spec.prefix:
            sents = [spec.prefix + s for s in sents]
        reps = []
        for i in trange(0, len(sents), spec.step, desc=f"{args.task}/{mode}"):
            batch = sents[i:i + spec.step]
            enc = tokenizer(batch, return_tensors="pt", max_length=spec.max_len,
                            padding="max_length", truncation=True).to(device)
            with torch.no_grad():
                out = model(**enc)
                reps.append(pool(out, enc, spec.pooling).float().cpu())
        reps = torch.cat(reps)
        print(f"{args.task} {mode} enc{args.encoder_index} reps: {tuple(reps.shape)}")
        save_reps(out_dir, mode, reps, None,
                  meta={"model": spec.id, "pooling": spec.pooling, "shape": list(reps.shape)})


if __name__ == "__main__":
    main()
