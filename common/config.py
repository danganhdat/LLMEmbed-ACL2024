# -*- coding: utf-8 -*-
"""Config-driven experiment definition.

Thay cho các path/model_id hardcode trong code gốc. Mỗi experiment = 1 file YAML
(xem configs/*.yaml). Chuỗi có dạng ${ENV} được resolve từ biến môi trường.
"""
import os
import re
from dataclasses import dataclass, field

import yaml

_ENV = re.compile(r"\$\{(\w+)\}")


def _resolve(v):
    """Đệ quy thay ${ENV} bằng giá trị biến môi trường (rỗng nếu chưa set)."""
    if isinstance(v, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, list):
        return [_resolve(x) for x in v]
    if isinstance(v, dict):
        return {k: _resolve(x) for k, x in v.items()}
    return v


@dataclass
class LLMSpec:
    id: str
    n_layers: int = 5
    dtype: str = "float16"
    pooling: str = "mean"
    # task -> {"train": [max_len, step], "test": [max_len, step]}
    per_task_len: dict = field(default_factory=dict)


@dataclass
class EncoderSpec:
    id: str
    pooling: str = "cls"        # cls | mean | pooler
    max_len: int = 512
    step: int = 512
    prefix: str = ""            # tiền tố câu (vd "query: " cho e5); rỗng = không thêm


@dataclass
class ExperimentConfig:
    name: str
    llm: LLMSpec
    encoders: list             # list[EncoderSpec]
    tasks: list
    proj_dim: int = 1024
    sigma: float = 1.0
    epoches: int = 20
    batch_size: int = 1024
    lr: float = 1e-4
    emb_root: str = "embeddings"
    # Nếu set, encoder embeddings dùng chung namespace này (độc lập LLM) -> tái dùng
    # giữa các experiment swap-LLM mà không phải extract encoder lại.
    enc_share: str = ""


def load_config(path):
    raw = _resolve(yaml.safe_load(open(path, "r", encoding="utf-8")))
    llm = LLMSpec(**raw.pop("llm"))
    encoders = [EncoderSpec(**e) for e in raw.pop("encoders")]
    return ExperimentConfig(llm=llm, encoders=encoders, **raw)


def emb_dir(cfg, model_key, task):
    """Nơi DUY NHẤT sinh path embedding.

    model_key: 'llm' | 'enc0' | 'enc1' | ...
    Encoder có thể dùng chung namespace cfg.enc_share để tái dùng giữa các LLM.
    """
    ns = cfg.name
    if model_key != "llm" and cfg.enc_share:
        ns = cfg.enc_share
    return os.path.join(cfg.emb_root, ns, model_key, task)
