# -*- coding: utf-8 -*-
"""Train + eval đầu phân loại nhẹ (config-driven).

Ví dụ:
    python main.py --config configs/repro.yaml --task sst2 --device cuda:0
"""
import argparse
import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from DownstreamModel import DownstreamModel
from MyDataset import MyDataset
from model_op import Train, Test
from model_op_multi import Train_multi, Test_multi
from common.config import load_config, emb_dir
from common.data import TASK_REGISTRY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_config(args.config)
    task = args.task
    device = args.device
    class_num = TASK_REGISTRY[task].class_num

    llm_dir = emb_dir(cfg, 'llm', task)
    encoder_dirs = [emb_dir(cfg, f'enc{i}', task) for i in range(len(cfg.encoders))]

    train_data = MyDataset('train', llm_dir, encoder_dirs)
    test_data = MyDataset('test', llm_dir, encoder_dirs)
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Suy chiều từ tensor đã lưu (không hardcode).
    n_layers = train_data.l_sents_reps.shape[1]
    llm_dim = train_data.l_sents_reps.shape[2]
    encoder_dims = [e.shape[1] for e in train_data.enc_sents_reps]
    print(f"n_layers={n_layers} llm_dim={llm_dim} encoder_dims={encoder_dims} "
          f"class_num={class_num}")

    model = DownstreamModel(class_num, cfg.sigma, n_layers, llm_dim,
                            encoder_dims, cfg.proj_dim).to(device)
    loss_fn = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), cfg.lr)

    if class_num == 2:
        print('training ...')
        for epoch in range(cfg.epoches):
            print(f'--------------------------- epoch {epoch} ---------------------------')
            Train(train_loader, device, model, loss_fn, optimizer)
        print('\nevaluate ...')
        res = Test(test_loader, device, model, loss_fn)
    else:
        print('training ...')
        for epoch in range(cfg.epoches):
            print(f'--------------------------- epoch {epoch} ---------------------------')
            Train_multi(train_loader, device, model, loss_fn, optimizer)
        print('\nevaluate ...')
        res = Test_multi(test_loader, device, model, loss_fn)

    os.makedirs('results', exist_ok=True)
    record = {"config": cfg.name, "task": task, "sigma": cfg.sigma,
              "lr": cfg.lr, "epoches": cfg.epoches, **res}
    with open('results/results.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
    print("RESULT", json.dumps(record))


if __name__ == '__main__':
    main()
