"""Tests for Q12 split_dataset."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import TUDataset

from gcn.batching import split_dataset

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
tr, va, te = split_dataset(dataset)
assert (len(tr), len(va), len(te)) == (890, 111, 112)

# the splits follow the permutation of the assignment, in order
torch.random.manual_seed(0)
indices = torch.randperm(len(dataset))
assert torch.equal(tr[0].x, dataset[int(indices[0])].x)
assert torch.equal(va[0].x, dataset[int(indices[890])].x)
assert torch.equal(te[-1].x, dataset[int(indices[-1])].x)

# disjoint and complete: compare the underlying indices
ids = lambda ds: set(ds.indices())
assert not (ids(tr) & ids(va)) and not (ids(tr) & ids(te)) and not (ids(va) & ids(te))
assert ids(tr) | ids(va) | ids(te) == set(range(len(dataset)))

# reproducible, and independent of the global RNG state before the call
torch.manual_seed(123); torch.rand(10)
tr2, va2, te2 = split_dataset(dataset)
assert ids(tr2) == ids(tr) and ids(te2) == ids(te)

# elements behave like single graphs (needed for Q13 get_a_norm)
g = tr[0]
assert g.edge_index.shape[0] == 2 and g.x.shape[1] == 4 and g.y.shape == (1,)

print("All tests passed")
