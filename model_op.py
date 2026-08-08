import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm


# epoch - Train
def Train(dataloader, device, model, loss_fn, optimizer):
    loss_list, acc_list, f1_list = [], [], []

    for batch_i, (batch_l, batch_encs, batch_y) in enumerate(tqdm(dataloader)):
        batch_l = batch_l.to(device).float()
        batch_encs = [e.to(device).float() for e in batch_encs]
        batch_y = batch_y.to(device)

        model.train()
        pred = model(batch_l, batch_encs)
        loss = loss_fn(pred, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred_y = torch.max(pred, 1).indices
        acc = accuracy_score(batch_y.cpu(), pred_y.cpu())
        f1 = f1_score(batch_y.cpu(), pred_y.cpu())
        loss = loss.cpu()

        loss_list.append(loss.item())
        acc_list.append(acc)
        f1_list.append(f1)

    print(f'loss: {np.mean(loss_list):.4f}')
    print(f'acc: {np.mean(acc_list):.4f}')
    print(f'F1 Score: {np.mean(f1_list):.4f}')


def Test(dataloader, device, model, loss_fn):
    avg_loss = 0
    total_pred, total_y = [], []

    for batch_i, (batch_l, batch_encs, batch_y) in enumerate(tqdm(dataloader)):
        batch_l = batch_l.to(device).float()
        batch_encs = [e.to(device).float() for e in batch_encs]
        batch_y = batch_y.to(device)

        model.eval()
        with torch.no_grad():
            pred = model(batch_l, batch_encs)
            loss = loss_fn(pred, batch_y)
            avg_loss += loss.cpu().item()

        pred_y = torch.max(pred, 1).indices
        total_pred.append(pred_y.cpu())
        total_y.append(batch_y.cpu())

    avg_loss = avg_loss / (batch_i + 1)

    total_y = torch.cat(total_y)
    total_pred = torch.cat(total_pred)
    acc = accuracy_score(total_y, total_pred)
    f1 = f1_score(total_y, total_pred)

    print(f'avg loss: {avg_loss:.4f}')
    print(f'acc: {acc:.4f}')
    print(f'F1 Score: {f1:.4f}')
    return {"acc": float(acc), "f1": float(f1), "avg_loss": float(avg_loss)}
