"""Tests for Q8 GCN (two GCN layers with ReLU)."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import Planetoid

from gcn.graph_utils import cora_a_hat
from gcn.models import GCN, GCNLayer

torch.manual_seed(0)
data = Planetoid(root='data/Planetoid', name='Cora')[0]
A_hat = cora_a_hat(data)

model = GCN(1433, 32, 7)
assert isinstance(model.layer1, GCNLayer) and isinstance(model.layer2, GCNLayer)
assert model.layer1.W.shape == (1433, 32) and model.layer2.W.shape == (32, 7)
assert sum(p.numel() for p in model.parameters()) == 1433 * 32 + 32 * 7

out = model(data.x, A_hat)
assert out.shape == (2708, 7)

# reference: A (relu(A X W1)) W2
Ad = A_hat.to_dense()
ref = Ad @ (torch.relu(Ad @ (data.x @ model.layer1.W)) @ model.layer2.W)
assert torch.allclose(out, ref, atol=1e-5)

# ReLU really is applied (without it the output differs)
no_relu = Ad @ ((Ad @ (data.x @ model.layer1.W)) @ model.layer2.W)
assert not torch.allclose(out, no_relu, atol=1e-3)

# dropout=0 (default): train() and eval() give identical outputs
model.train(); o1 = model(data.x, A_hat)
model.eval();  o2 = model(data.x, A_hat)
assert torch.equal(o1, o2)

# optional dropout: on in train(), off in eval()
md = GCN(1433, 32, 7, dropout=0.5)
md.train(); a, b = md(data.x, A_hat), md(data.x, A_hat)
assert not torch.allclose(a, b)
md.eval(); a, b = md(data.x, A_hat), md(data.x, A_hat)
assert torch.equal(a, b)

# same seed -> same initial weights (reproducibility)
torch.manual_seed(1); m1 = GCN(1433, 32, 7)
torch.manual_seed(1); m2 = GCN(1433, 32, 7, dropout=0.5)
assert torch.equal(m1.layer1.W, m2.layer1.W)

# a graph with different size (block-diagonal use in Q14/Q15): 5 nodes
X = torch.randn(5, 1433)
I5 = torch.eye(5).to_sparse()
assert model(X, I5).shape == (5, 7)

print("All tests passed")
