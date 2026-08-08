# Tái lập & kiểm chứng LLMEmbed (hướng dẫn chạy)

Pipeline 2 pha (giữ nguyên phương pháp **Cat+Co+Avg+Cat** của paper):
1. **Extraction** (cần GPU): LLM + 2 encoder → embedding `.pt`.
2. **Train head nhẹ** (rẻ): co-occurrence pooling → phân loại.

Mục tiêu: so **Qwen3-8B** (đời 2026, ~cùng cỡ tham số LLaMA2-7B) với baseline **LLaMA2-7B**
và bảng paper, trên **5 dataset gốc** (sst2, mr, agnews, r8, r52). Encoder **giữ nguyên**
BERT-large + RoBERTa-large.

## 0. Cài đặt (trên máy GPU thuê)
```bash
pip install -r requirements.txt
python -c "import torch; print('cuda:', torch.cuda.is_available())"   # phải True
export HF_TOKEN=hf_xxx        # cần cho LLaMA2 (gated); Qwen3 không cần
export DATA_ROOT=dataset      # nơi chứa MR/R8/R52 JSON (mặc định ./dataset)
```

## 1. Chuẩn bị dữ liệu
- SST-2, AGNews: tự tải qua `datasets` khi extract.
- MR/R8/R52:
```bash
python scripts/convert_textgcn.py            # tạo dataset/{MR,R8,R52}/{train,test}.json
```
> Lưu ý MR: paper báo 40k/10k (nghi là IMDB re-split), khác MR chuẩn ~10.6k.
> `convert_textgcn.py` tạo MR chuẩn (TextGCN). Muốn khớp số paper: dùng task `imdb`.

## 2. Smoke test (SST-2 trước — xác nhận pipeline)
```bash
# extract cho config repro
python extract_llm.py     --config configs/repro.yaml --task sst2 --device cuda:0
python extract_encoder.py --config configs/repro.yaml --encoder-index 0 --task sst2 --device cuda:0
python extract_encoder.py --config configs/repro.yaml --encoder-index 1 --task sst2 --device cuda:0
# train + eval
python main.py --config configs/repro.yaml --task sst2 --device cuda:0   # kỳ vọng acc ~0.95
```

## 3. Repro đầy đủ 5 dataset
```bash
for T in sst2 mr agnews r8 r52; do
  python extract_llm.py     --config configs/repro.yaml --task $T
  python extract_encoder.py --config configs/repro.yaml --encoder-index 0 --task $T
  python extract_encoder.py --config configs/repro.yaml --encoder-index 1 --task $T
  python main.py            --config configs/repro.yaml --task $T
done
```

## 4. Swap LLM = Qwen3-8B
Encoder dùng chung (`enc_share: base_encoders`) nên **không cần extract encoder lại** —
chỉ extract nhánh LLM Qwen3:
```bash
for T in sst2 mr agnews r8 r52; do
  python extract_llm.py --config configs/qwen3-8b.yaml --task $T   # KHÔNG gated
  python main.py        --config configs/qwen3-8b.yaml --task $T
done
```

## 5. Bảng so sánh cuối
```bash
python run_experiment.py     # in bảng acc/F1 + ghi results/summary.md
```

## Ghi chú
- `SIGMA`/`lr` không có trong paper → nếu repro lệch, sweep `sigma` trong config
  (thử {0.5, 1, 2}) và `lr` (1e-4, 5e-4) trên sst2 rồi khoá cho mọi task.
- Kết quả mỗi lần train được append vào `results/results.jsonl`
  (`run_experiment.py` lấy bản ghi mới nhất theo (config, task)).
- `python DownstreamModel.py` chạy self-test (không cần GPU): kiểm `fc1.in_features==4145`.
