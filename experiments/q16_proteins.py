"""Q16: train the GraphClassifier on PROTEINS.

Default run = the configuration of the assignment: hidden 32, Adam lr 1e-3,
BCEWithLogitsLoss, 5,000 epochs, one full batch of all training graphs
(the block-diagonal A_B from Q14), no dropout, no weight decay.
Other configurations, e.g. for the discussion:
    python experiments/q16_proteins.py --hidden 64 --dropout 0.2 --variant h64_drop
    python experiments/q16_proteins.py --standardize --variant std
    python experiments/q16_proteins.py --split-seed 1 --variant split1
--standardize: z-score the continuous node feature (column 0, range about
-538..798) with the mean/std of the training nodes; the other three
features are 0/1 and stay as they are.
--split-seed: seed of the random permutation in split_dataset (0 = Q12).
Put both in --variant, since the CSVs have no column for them.
Results are appended to results/q16_proteins.csv (one row per run) and
results/q16_proteins_curves.csv (one row per epoch).
"""
import sys; sys.path.append(".")
import argparse
import os
import random
import time

import torch
from torch_geometric.datasets import TUDataset

from gcn.batching import prepare_graphs_batch, split_dataset
from gcn.models import GraphClassifier

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, nargs="+", default=[0])
parser.add_argument("--epochs", type=int, default=5000)
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--variant", default="plain")
parser.add_argument("--standardize", action="store_true")
parser.add_argument("--split-seed", type=int, default=0)
args = parser.parse_args()

# torch.spmm on sparse COO is not reliably supported on MPS, so CUDA or CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
train_dataset, valid_dataset, test_dataset = split_dataset(dataset, seed=args.split_seed)  # Q12

# Q14: one block-diagonal batch per split, built once
splits = {}
for name, ds in [("train", train_dataset), ("valid", valid_dataset),
                 ("test", test_dataset)]:
    A_B, X, batch, y = prepare_graphs_batch(ds)
    splits[name] = (X.to(device), A_B.to(device), batch.to(device),
                    y.to(device), len(ds))
if args.standardize:
    # statistics from the training nodes only, applied to every split
    X_train = splits["train"][0]
    mu, sd = X_train[:, 0].mean(), X_train[:, 0].std()
    for name in splits:
        splits[name][0][:, 0] = (splits[name][0][:, 0] - mu) / sd
    print("standardized feature 0: mean %.2f, std %.2f" % (mu, sd))
X_tr, A_tr, b_tr, y_tr, n_tr = splits["train"]

loss_fn = torch.nn.BCEWithLogitsLoss()


def evaluate(model, name):
    """(loss, accuracy) on one split; prediction = 1 iff logit > 0."""
    X, A, b, y, n = splits[name]
    logits = model(X, A, b, num_graphs=n)
    acc = ((logits > 0).float() == y).float().mean().item()
    return loss_fn(logits, y).item(), acc


def open_csv(path, header):
    new = not os.path.exists(path)
    f = open(path, "a")
    if new:
        f.write(header + "\n")
    return f


os.makedirs("results", exist_ok=True)
runs = open_csv("results/q16_proteins.csv",
                "variant,seed,epochs,hidden,lr,dropout,weight_decay,"
                "final_train_loss,final_train_acc,final_val,final_test,"
                "best_val,best_epoch,test_at_best_val,seconds")
curves = open_csv("results/q16_proteins_curves.csv",
                  "variant,seed,epoch,train_loss,train_acc,val_loss,val_acc")

for seed in args.seeds:
    torch.manual_seed(seed)
    random.seed(seed)
    model = GraphClassifier(dataset.num_node_features, args.hidden, 1,
                            dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    best_val, best_epoch, test_at_best = -1.0, 0, 0.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        # one full-batch training step on all 890 training graphs
        model.train()
        logits = model(X_tr, A_tr, b_tr, num_graphs=n_tr)     # (890,)
        loss = loss_fn(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        # evaluation after the step
        model.eval()
        with torch.no_grad():
            train_loss, train_acc = evaluate(model, "train")
            val_loss, val_acc = evaluate(model, "valid")
            if val_acc > best_val:
                best_val, best_epoch = val_acc, epoch
                test_at_best = evaluate(model, "test")[1]
        curves.write("%s,%d,%d,%.6f,%.4f,%.6f,%.4f\n" % (
            args.variant, seed, epoch, loss.item(), train_acc, val_loss,
            val_acc))
        if epoch % 500 == 0:
            print("  epoch %4d: train loss %.4f acc %.3f | val loss %.4f acc %.3f"
                  % (epoch, loss.item(), train_acc, val_loss, val_acc))
    curves.flush()

    # test accuracy of the final model (after the last epoch)
    model.eval()
    with torch.no_grad():
        test_acc = evaluate(model, "test")[1]
    secs = time.time() - t0
    runs.write("%s,%d,%d,%d,%g,%g,%g,%.6f,%.4f,%.4f,%.4f,%.4f,%d,%.4f,%.1f\n" % (
        args.variant, seed, args.epochs, args.hidden, args.lr, args.dropout,
        args.weight_decay, train_loss, train_acc, val_acc, test_acc,
        best_val, best_epoch, test_at_best, secs))
    runs.flush()
    print("%s seed=%d: final val %.3f, test %.3f | best val %.3f @%d "
          "(test there %.3f) | %.0fs" % (args.variant, seed, val_acc, test_acc,
                                         best_val, best_epoch, test_at_best,
                                         secs))

runs.close()
curves.close()
