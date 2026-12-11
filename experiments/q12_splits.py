"""Q12: 80/10/10 split of PROTEINS with the indices given in the assignment."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import TUDataset

from gcn.batching import split_dataset

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
train_dataset, valid_dataset, test_dataset = split_dataset(dataset)

with open("results/q12_proteins.csv", "w") as f:
    f.write("split,graphs,label1_frac,first_index\n")
    torch.random.manual_seed(0)
    indices = torch.randperm(len(dataset))
    starts = {"train": 0, "valid": len(train_dataset),
              "test": len(train_dataset) + len(valid_dataset)}
    for name, ds in [("train", train_dataset), ("valid", valid_dataset),
                     ("test", test_dataset)]:
        ys = torch.cat([g.y for g in ds]).float()
        f.write("%s,%d,%.4f,%d\n" % (name, len(ds), ys.mean(),
                                     indices[starts[name]]))
        print("%-5s %4d graphs, fraction label 1: %.3f" % (name, len(ds), ys.mean()))
print("first 5 indices:", indices[:5].tolist())
