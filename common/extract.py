# -*- coding: utf-8 -*-
"""Tiện ích dùng chung cho extraction (LLM & encoder)."""
import json
import os

import torch


def log_env(device):
    print(f"torch {torch.__version__} | cuda_available={torch.cuda.is_available()} | device={device}")
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
        print(f"GPU: {torch.cuda.get_device_name(idx)}")


def pool_llm_last_layers(hidden_states, n_layers):
    """Mean-pool token của n_layers lớp ẩn cuối -> [B, n_layers, H]. Khớp code gốc."""
    reps = []
    for layer in range(-1, -n_layers - 1, -1):
        reps.append(torch.mean(hidden_states[layer], dim=1))
    return torch.stack(reps, dim=1)


def masked_mean(last_hidden, attention_mask):
    """Mean-pool có mask (cho encoder kiểu e5/bge)."""
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def save_reps(out_dir, mode, reps, labels=None, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    torch.save(reps.cpu(), os.path.join(out_dir, f"{mode}_sents.pt"))
    if labels is not None:
        if not torch.is_tensor(labels):
            labels = torch.tensor(labels, dtype=torch.long)
        torch.save(labels, os.path.join(out_dir, f"{mode}_labels.pt"))
    if meta is not None:
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
