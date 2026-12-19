"""Tests for Q14 prepare_graphs_batch."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import TUDataset

from gcn.batching import prepare_graphs_batch, split_dataset
from gcn.graph_utils import get_a_norm, to_torch_sparse

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
train_dataset, valid_dataset, test_dataset = split_dataset(dataset)

# --- small batch: compare every block with the single-graph A_hat ----------
small = train_dataset[:3]
A_B, X, batch, y = prepare_graphs_batch(small)
sizes = [g.num_nodes for g in small]
N = sum(sizes)
assert A_B.layout == torch.sparse_coo and A_B.dtype == torch.float32
assert A_B.shape == (N, N)
assert X.shape == (N, 4) and X.dtype == torch.float32
assert batch.shape == (N,) and batch.dtype == torch.long
assert batch.tolist() == sum([[i] * s for i, s in enumerate(sizes)], [])
assert y.dtype == torch.float32 and y.tolist() == [float(g.y) for g in small]

dense = A_B.to_dense()
start = 0
for g, s in zip(small, sizes):
    block = dense[start:start + s, start:start + s]
    assert torch.allclose(block, to_torch_sparse(get_a_norm(g)).to_dense())
    assert torch.equal(X[start:start + s], g.x)
    start += s
# nothing outside the blocks
mask = batch[:, None] != batch[None, :]
assert dense[mask].abs().sum() == 0

# --- the three full splits ---------------------------------------------------
for name, ds in [("train", train_dataset), ("valid", valid_dataset),
                 ("test", test_dataset)]:
    A_B, X, batch, y = prepare_graphs_batch(ds)
    N = sum(g.num_nodes for g in ds)
    assert A_B.shape == (N, N) and X.shape == (N, 4) and batch.shape == (N,)
    assert y.shape == (len(ds),) and int(batch.max()) == len(ds) - 1
    assert A_B._nnz() == sum(g.num_edges for g in ds) + N
    print("%-5s %3d graphs, %5d nodes, A_B nnz %6d, label-1 frac %.3f"
          % (name, len(ds), N, A_B._nnz(), y.mean()))

print("All tests passed")
