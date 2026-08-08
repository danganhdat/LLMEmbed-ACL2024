import os

import torch
from torch.utils.data import Dataset


class MyDataset(Dataset):
    """Đọc embedding đã trích xuất. Hỗ trợ số encoder linh hoạt (không cố định l/b/r).

    llm_dir:      thư mục chứa {mode}_sents.pt của LLM ([N, L, Dl]) + {mode}_labels.pt
    encoder_dirs: list thư mục encoder, mỗi cái chứa {mode}_sents.pt ([N, Dej])
    label_dir:    nơi chứa labels (mặc định = llm_dir)
    """

    def __init__(self, mode, llm_dir, encoder_dirs, label_dir=None):
        self.l_sents_reps = torch.load(os.path.join(llm_dir, f"{mode}_sents.pt"))
        self.enc_sents_reps = [
            torch.load(os.path.join(d, f"{mode}_sents.pt")) for d in encoder_dirs
        ]
        label_dir = label_dir or llm_dir
        self.labels = torch.load(os.path.join(label_dir, f"{mode}_labels.pt"))
        self.sample_num = self.labels.shape[0]

    def __getitem__(self, index):
        encs = [e[index] for e in self.enc_sents_reps]
        return self.l_sents_reps[index], encs, self.labels[index]

    def __len__(self):
        return self.sample_num
