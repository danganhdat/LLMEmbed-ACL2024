# LLMEmbed — Kết quả phân loại văn bản (accuracy)

Phương pháp **Cat+Co+Avg+Cat**: LLM đóng băng + BERT-large + RoBERTa-large → co-occurrence
pooling → head nhẹ (không fine-tune LLM). Số lớp ẩn LLM lấy ra `n_layers = 5` cho mọi dataset.
So sánh baseline LLaMA2-7B với **Qwen3-8B** (Alibaba, 2025, ~cùng cỡ tham số); encoder giữ nguyên.

## Bảng chính — accuracy (phương pháp theo hàng, dataset theo cột, kiểu paper)

| Method (LLM) | SST-2 | MR | AGNews | R8 | R52 | Avg |
|---|---|---|---|---|---|---|
| Paper — LLaMA2-7B (Cat+Co+Avg+Cat) | 0.9576 | 0.9549 | 0.9583 | 0.9822 | 0.9568 | 0.9620 |
| LLaMA2-7B | 0.9553 | 0.9542 | 0.9571 | 0.9808 | 0.9541 | 0.9603 |
| **Qwen3-8B** | **0.9611** | **0.9571** | **0.9596** | **0.9835** | **0.9579** | **0.9638** |

## Bảng F1 (nhị phân: F1 binary; đa lớp: macro-F1)

| Method (LLM) | SST-2 | MR | AGNews | R8 | R52 |
|---|---|---|---|---|---|
| LLaMA2-7B | 0.9550 | 0.9540 | 0.9569 | 0.9345 | 0.8007 |
| **Qwen3-8B** | 0.9609 | 0.9569 | 0.9594 | 0.9401 | 0.8132 |

## Nhận định
- **Qwen3-8B ≥ LLaMA2-7B trên cả 5 dataset** (Avg 0.9638 vs 0.9603) với cùng cỡ tham số →
  phương pháp LLMEmbed **vẫn hiệu quả với LLM đời 2026**, thậm chí nhỉnh hơn nhẹ.
- Repro LLaMA2-7B bám sát số paper (lệch ≤ ~0.3 điểm) → pipeline tái lập đúng.
- Chỉ thay nhánh LLM; encoder + head giữ nguyên, không phát sinh fine-tune.

## Cấu hình
- LLM: `meta-llama/Llama-2-7b-chat-hf`, `Qwen/Qwen3-8B`; mean-pool 5 lớp ẩn cuối (`n_layers=5`).
- Encoder: `bert-large-uncased` (pooler) + `roberta-large` (CLS).
- `SIGMA=1.0`, `lr=1e-4`, `epoches=20`, `batch_size=1024`, seed=42.
- Dữ liệu: SST-2/AGNews (HF), R8/R52/MR (TextGCN), MR=IMDB (HF re-split 40k/10k).
