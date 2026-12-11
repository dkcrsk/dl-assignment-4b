"""Q9: train the two-layer GCN on Cora (full batch) and tune the learning rate.

Default run = the main configuration of the assignment (hidden 32, Adam,
100 epochs, no dropout, no weight decay) over a learning-rate grid and 3 seeds.
The extra variant used in the report (closer to the paper's set-up) is
    python experiments/q9_cora.py --dropout 0.5 --weight-decay 5e-4 --variant dropout_wd
Results are appended to results/q9_cora.csv (one row per run) and
results/q9_cora_curves.csv (one row per epoch).
"""
import sys; sys.path.append(".")
import argparse
import os
import random
import time

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from gcn.graph_utils import cora_a_hat
from gcn.models import GCN

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, nargs="+",
                    default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--variant", default="plain")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

data = Planetoid(root='data/Planetoid', name='Cora')[0]
X = data.x.to(device)                         # (n, c) = (2708, 1433)
y = data.y.to(device)                         # (n,)
A_hat = cora_a_hat(data).to(device)           # (n, n) sparse
train_mask = data.train_mask.to(device)
val_mask = data.val_mask.to(device)
test_mask = data.test_mask.to(device)
num_classes = int(data.y.max()) + 1           # 7


def accuracy(logits, mask):
    return (logits[mask].argmax(dim=1) == y[mask]).float().mean().item()


def open_csv(path, header):
    new = not os.path.exists(path)
    f = open(path, "a")
    if new:
        f.write(header + "\n")
    return f


runs = open_csv("results/q9_cora.csv",
                "variant,lr,seed,epochs,dropout,weight_decay,best_val,best_epoch,"
                "final_val,final_train_acc,final_train_loss,test_acc,seconds")
curves = open_csv("results/q9_cora_curves.csv",
                  "variant,lr,seed,epoch,train_loss,train_acc,val_loss,val_acc,seconds")

for lr in args.lr:
    for seed in args.seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        model = GCN(X.shape[1], args.hidden, num_classes,
                    dropout=args.dropout).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr,
                               weight_decay=args.weight_decay)
        best_val, best_epoch = -1.0, 0
        t0 = time.time()
        for epoch in range(1, args.epochs + 1):
            te = time.time()
            # one full-batch training step
            model.train()
            logits = model(X, A_hat)                              # (n, k)
            loss = F.cross_entropy(logits[train_mask], y[train_mask])
            opt.zero_grad()
            loss.backward()
            opt.step()

            # evaluation after the step
            model.eval()
            with torch.no_grad():
                logits = model(X, A_hat)
                val_loss = F.cross_entropy(logits[val_mask], y[val_mask]).item()
                val_acc = accuracy(logits, val_mask)
                train_acc = accuracy(logits, train_mask)
            model.train()
            if val_acc > best_val:
                best_val, best_epoch = val_acc, epoch
            curves.write("%s,%g,%d,%d,%.6f,%.4f,%.6f,%.4f,%.4f\n" % (
                args.variant, lr, seed, epoch, loss.item(), train_acc,
                val_loss, val_acc, time.time() - te))
        curves.flush()

        # test accuracy of the final model (after the last epoch)
        model.eval()
        with torch.no_grad():
            logits = model(X, A_hat)
            test_acc = accuracy(logits, test_mask)
        secs = time.time() - t0
        runs.write("%s,%g,%d,%d,%g,%g,%.4f,%d,%.4f,%.4f,%.6f,%.4f,%.2f\n" % (
            args.variant, lr, seed, args.epochs, args.dropout,
            args.weight_decay, best_val, best_epoch, val_acc, train_acc,
            loss.item(), test_acc, secs))
        runs.flush()
        print("%s lr=%g seed=%d: loss %.4f, val %.3f (best %.3f @%d), "
              "test %.3f, %.1fs" % (args.variant, lr, seed, loss.item(),
                                    val_acc, best_val, best_epoch, test_acc,
                                    secs))

runs.close()
curves.close()
