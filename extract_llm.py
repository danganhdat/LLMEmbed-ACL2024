# -*- coding: utf-8 -*-
"""Trích xuất embedding LLM tổng quát (thay llama2_embedding/rep_extract.py).

Dùng cho bất kỳ causal LM nào (LLaMA2-7B, Qwen3-8B, ...). Chiều ẩn Dl được suy
từ output, KHÔNG hardcode 4096.

Ví dụ:
    python extract_llm.py --config configs/repro.yaml --task sst2 --device cuda:0
"""
import argparse
import os

import torch
from tqdm import trange
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.config import load_config, emb_dir
from common.data import load_task_split
from common.extract import log_env, pool_llm_last_layers, save_reps


def get_len_step(spec, task, mode):
    d = spec.per_task_len.get(task)
    if not d:
        return 512, 8
    v = d.get(mode) or d.get("train")
    return int(v[0]), int(v[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = cfg.llm
    device = args.device
    log_env(device)

    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(spec.id, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        spec.id,
        token=token,
        trust_remote_code=True,
        torch_dtype=getattr(torch, spec.dtype),
        output_hidden_states=True,
        device_map=device,
    )
    model.eval()

    out_dir = emb_dir(cfg, "llm", args.task)
    modes = ["train", "test"] if args.split == "both" else [args.split]
    for mode in modes:
        sents, labels = load_task_split(args.task, mode)
        max_len, step = get_len_step(spec, args.task, mode)
        reps = []
        for i in trange(0, len(sents), step, desc=f"{args.task}/{mode}"):
            batch = sents[i:i + step]
            enc = tokenizer(batch, return_tensors="pt", max_length=max_len,
                            padding="max_length", truncation=True).to(device)
            with torch.no_grad():
                out = model(**enc)
                reps.append(pool_llm_last_layers(out.hidden_states, spec.n_layers).cpu())
        reps = torch.cat(reps)
        print(f"{args.task} {mode} llm reps: {tuple(reps.shape)}")
        save_reps(out_dir, mode, reps, labels,
                  meta={"model": spec.id, "n_layers": spec.n_layers,
                        "dtype": spec.dtype, "shape": list(reps.shape),
                        "max_len": max_len, "step": step})


if __name__ == "__main__":
    main()
