"""Q10: number of labelled nodes per split on Cora, and their proportions."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import Planetoid

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

data = Planetoid(root='data/Planetoid', name='Cora')[0]
n = data.num_nodes
tr, va, te = (int(m.sum()) for m in (data.train_mask, data.val_mask, data.test_mask))
labelled = tr + va + te
unused = n - labelled
per_class = torch.bincount(data.y[data.train_mask]).tolist()

rows = [("train", tr), ("val", va), ("test", te), ("no_split", unused), ("all", n)]
with open("results/q10_cora.csv", "w") as f:
    f.write("split,nodes,frac_of_all_nodes,frac_of_split_labels\n")
    for name, k in rows:
        share = "%.4f" % (k / labelled) if name in ("train", "val", "test") else ""
        f.write("%s,%d,%.4f,%s\n" % (name, k, k / n, share))
        print("%-8s %5d  %.4f of all nodes  %s of the labels used in splits"
              % (name, k, k / n, share or "-"))
    f.flush()
print("train / (val + test) = %.4f" % (tr / (va + te)))
print("train nodes per class:", per_class)
with open("results/q10_cora_train_per_class.csv", "w") as f:
    f.write("class,train_nodes\n")
    for c, k in enumerate(per_class):
        f.write("%d,%d\n" % (c, k))

# ---- why the GCN can work with few labels: neighbourhood statistics ---------
ei = data.edge_index
same = (data.y[ei[0]] == data.y[ei[1]]).float().mean().item()
# nodes within k hops of a training node (k = 1, 2: a 2-layer GCN sees 2 hops)
A = torch.sparse_coo_tensor(ei, torch.ones(ei.shape[1]), (n, n))
reach = data.train_mask.float()
hops = {}
for k in (1, 2):
    reach = ((torch.sparse.mm(A, reach.unsqueeze(1)).squeeze(1) + reach) > 0).float()
    hops[k] = reach.bool()
with open("results/q10_cora_neighbourhood.csv", "w") as f:
    f.write("item,value\n")
    f.write("same_label_edge_frac,%.4f\n" % same)
    for k in (1, 2):
        for name, m in [("val", data.val_mask), ("test", data.test_mask),
                        ("all", torch.ones(n, dtype=torch.bool))]:
            frac = (hops[k] & m).sum().item() / m.sum().item()
            f.write("%s_within_%d_hops_of_train,%.4f\n" % (name, k, frac))
    f.flush()
print(open("results/q10_cora_neighbourhood.csv").read())
