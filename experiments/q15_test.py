"""Tests for Q15 GraphClassifier (GCN -> ReLU -> scatter max -> Linear)."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import TUDataset

from gcn.batching import prepare_graphs_batch, split_dataset
from gcn.graph_utils import get_a_norm, to_torch_sparse
from gcn.models import GCN, GraphClassifier, scatter_max

torch.manual_seed(0)

# --- scatter max -------------------------------------------------------------
src = torch.tensor([[1., -5.], [3., -2.], [-4., -1.], [0., -7.]])
idx = torch.tensor([0, 0, 1, 1])
assert torch.equal(scatter_max(src, idx, 2), torch.tensor([[3., -2.], [0., -1.]]))

# --- model structure ---------------------------------------------------------
model = GraphClassifier(4, 32, 1)
assert isinstance(model.gcn, GCN)
assert model.gcn.layer1.W.shape == (4, 32) and model.gcn.layer2.W.shape == (32, 32)
assert isinstance(model.linear, torch.nn.Linear)
assert model.linear.in_features == 32 and model.linear.out_features == 1

# --- forward on a batch of proteins -----------------------------------------
dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
train_dataset, _, _ = split_dataset(dataset)
small = train_dataset[:5]
A_B, X, batch, y = prepare_graphs_batch(small)
logits = model(X, A_B, batch)
assert logits.shape == (5,)                       # 1D, one logit per graph

# the batch trick: same logits as running each graph on its own
for i, g in enumerate(small):
    A = to_torch_sparse(get_a_norm(g))
    single = model(g.x, A, torch.zeros(g.num_nodes, dtype=torch.long))
    assert single.shape == (1,)                   # still 1D for one graph
    assert torch.allclose(single, logits[i:i + 1], atol=1e-5)

# manual reference for the pooling: max over each graph's node embeddings
H = torch.relu(model.gcn(X, A_B))
pooled = torch.stack([H[batch == i].max(0).values for i in range(5)])
assert torch.allclose(model.linear(pooled).squeeze(-1), logits, atol=1e-6)

# gradients reach all parameters
torch.nn.BCEWithLogitsLoss()(logits, y).backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0
           for p in model.parameters())

# two-output variant also works
assert GraphClassifier(4, 16, 2)(X, A_B, batch).shape == (5, 2)

print("logits:", logits.detach())
print("All tests passed")
