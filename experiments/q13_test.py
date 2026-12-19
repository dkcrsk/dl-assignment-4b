"""Tests for Q13 get_a_norm."""
import sys; sys.path.append(".")
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset

from gcn.batching import split_dataset
from gcn.graph_utils import get_a_norm

# --- 4-node example graph of the assignment (edges 1-3, 2-3, 3-4) -----------
ei = torch.tensor([[0, 2, 1, 2, 2, 3], [2, 0, 2, 1, 3, 2]])
A_hat = get_a_norm(Data(edge_index=ei, num_nodes=4))
assert sp.issparse(A_hat) and A_hat.dtype == np.float32 and A_hat.shape == (4, 4)
At = np.array([[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]]) + np.eye(4)
d = At.sum(1)
assert np.allclose(A_hat.toarray(), At / np.sqrt(np.outer(d, d)), atol=1e-6)

# isolated node (no edges): still gets a row, with only the self-loop = 1
A_iso = get_a_norm(Data(edge_index=torch.tensor([[0, 1], [1, 0]]), num_nodes=3))
assert A_iso.shape == (3, 3) and A_iso.toarray()[2, 2] == 1.0

# --- a real protein ----------------------------------------------------------
dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
train_dataset, _, _ = split_dataset(dataset)
g = train_dataset[0]
A_hat = get_a_norm(g)
n = g.num_nodes
assert sp.issparse(A_hat) and A_hat.shape == (n, n) and A_hat.dtype == np.float32
# one nonzero per directed edge plus one self-loop per node
assert A_hat.nnz == g.num_edges + n
dense = A_hat.toarray()
assert np.allclose(dense, dense.T, atol=1e-6)           # symmetric
assert np.all(np.diag(dense) > 0)                        # self-loops
# dense reference
A = np.zeros((n, n)); A[g.edge_index[0].numpy(), g.edge_index[1].numpy()] = 1
At = A + np.eye(n); d = At.sum(1)
assert np.allclose(dense, At / np.sqrt(np.outer(d, d)), atol=1e-6)
# largest eigenvalue of A_hat is 1 (renormalization trick)
assert abs(np.linalg.eigvalsh(dense).max() - 1) < 1e-4

print("protein: %d nodes, %d edge_index columns, A_hat nnz %d"
      % (n, g.num_edges, A_hat.nnz))
print("All tests passed")
