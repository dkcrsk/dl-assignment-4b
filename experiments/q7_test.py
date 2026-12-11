"""Tests for the Q3/Q5/Q6 wrappers in gcn/graph_utils.py and Q7 GCNLayer."""
import sys; sys.path.append(".")
import math
import numpy as np
import torch
from torch_geometric.datasets import Planetoid

from gcn.graph_utils import (adjacency_and_degree, normalize_adjacency,
                             to_torch_sparse, cora_a_hat)
from gcn.models import GCNLayer

torch.manual_seed(0)

# --- graph_utils on the 4-node example graph of the assignment --------------
# edges 1-3, 2-3, 3-4 (0-based: 0-2, 1-2, 2-3), stored in both directions
ei = np.array([[0, 2, 1, 2, 2, 3], [2, 0, 2, 1, 3, 2]])
A, D = adjacency_and_degree(ei, 4)
assert np.allclose(A.toarray(), [[0, 0, 1, 0], [0, 0, 1, 0],
                                 [1, 1, 0, 1], [0, 0, 1, 0]])
assert np.allclose(D.diagonal(), [1, 1, 3, 1])
A_hat = normalize_adjacency(A)
At = A.toarray() + np.eye(4)
d = At.sum(1)
ref = At / np.sqrt(np.outer(d, d))                    # dense reference
assert np.allclose(A_hat.toarray(), ref, atol=1e-6)
assert np.allclose(to_torch_sparse(A_hat).to_dense().numpy(), ref, atol=1e-6)

# --- same numbers as the groupmates' notebook for Cora ----------------------
data = Planetoid(root='data/Planetoid', name='Cora')[0]
A_hat_t = cora_a_hat(data)
assert A_hat_t.layout == torch.sparse_coo and A_hat_t.dtype == torch.float32
assert A_hat_t.shape == (2708, 2708) and A_hat_t._nnz() == 13264
assert abs(A_hat_t.to_dense()[1, 2].item() - 1 / math.sqrt(24)) < 1e-6

# --- GCNLayer ---------------------------------------------------------------
layer = GCNLayer(1433, 16)
assert layer.W.shape == (1433, 16)
assert [p.shape for p in layer.parameters()] == [torch.Size([1433, 16])]
# kaiming_uniform_ with mode='fan_out' on (c, d): bound = sqrt(2)*sqrt(3/c)
bound = math.sqrt(2.0) * math.sqrt(3.0 / 1433)
assert layer.W.abs().max().item() <= bound + 1e-7
assert layer.W.abs().max().item() > 0.9 * bound

Z = layer(data.x, A_hat_t)
assert Z.shape == (2708, 16)
# compare with a slow dense reference: A_hat @ (X @ W)
Z_ref = A_hat_t.to_dense() @ (data.x @ layer.W)
assert torch.allclose(Z, Z_ref, atol=1e-5), (Z - Z_ref).abs().max()
# per-node formula for node 0: sum_j A_hat[0, j] x_j W
row0 = A_hat_t.to_dense()[0]
nb = row0.nonzero().flatten()
z0 = sum(row0[j] * (data.x[j] @ layer.W) for j in nb)
assert torch.allclose(Z[0], z0, atol=1e-5)

# gradients flow to W
Z.sum().backward()
assert layer.W.grad is not None and layer.W.grad.abs().sum() > 0

# works on the GPU too
if torch.cuda.is_available():
    l2 = GCNLayer(1433, 16).cuda()
    Zc = l2(data.x.cuda(), A_hat_t.cuda())
    assert torch.allclose(Zc.cpu(), A_hat_t.to_dense() @ (data.x @ l2.W.cpu()),
                          atol=1e-4)

print("All tests passed")
