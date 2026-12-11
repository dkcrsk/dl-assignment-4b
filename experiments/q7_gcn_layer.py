"""Q7: one forward pass of a GCNLayer on Cora; prints the output shape."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import Planetoid

from gcn.graph_utils import cora_a_hat
from gcn.models import GCNLayer

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)
torch.manual_seed(0)

data = Planetoid(root='data/Planetoid', name='Cora')[0]
X = data.x.to(device)                       # (2708, 1433)
A_hat = cora_a_hat(data).to(device)         # (2708, 2708) sparse

layer = GCNLayer(data.num_node_features, 16).to(device)
Z = layer(X, A_hat)

print("X:", tuple(X.shape), "A_hat:", tuple(A_hat.shape), A_hat.layout)
print("W:", tuple(layer.W.shape))
print("Z:", tuple(Z.shape), Z.dtype)
print("W range: [%.4f, %.4f]" % (layer.W.min().item(), layer.W.max().item()))

with open("results/q7_cora.csv", "w") as f:
    f.write("in_features,out_features,z_rows,z_cols,w_min,w_max\n")
    f.write("%d,%d,%d,%d,%.4f,%.4f\n" % (data.num_node_features, 16,
            Z.shape[0], Z.shape[1], layer.W.min().item(), layer.W.max().item()))
