"""GCN models: Q7 GCNLayer, Q8 GCN (and later Q15 GraphClassifier)."""
import torch
from torch import nn


class GCNLayer(nn.Module):
    """Q7: one graph convolution Z = A_hat X W (no bias, no activation).

    in_features  c: number of input features per node
    out_features d: number of output features per node
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_features, out_features))  # (c, d)
        # W is stored as (c, d), so PyTorch's "fan_in" (size(1)) would be d.
        # mode='fan_out' uses size(0) = c, the true number of inputs per unit.
        nn.init.kaiming_uniform_(self.W, mode='fan_out')

    def forward(self, X, A_hat):
        # X: (n, c) dense, A_hat: (n, n) sparse COO
        XW = X @ self.W                     # (n, d)
        return torch.spmm(A_hat, XW)        # (n, d)


class GCN(nn.Module):
    """Q8: two GCN layers with a ReLU in between.

    Maps (n, in_features) -> (n, out_features); no pooling, no softmax, so the
    output can be used as logits (Q9) or as node embeddings (Q15).
    dropout: optional dropout on the input of each layer (default 0.0 keeps
    the plain model of the assignment).
    """

    def __init__(self, in_features, hidden_features, out_features,
                 dropout=0.0):
        super().__init__()
        self.layer1 = GCNLayer(in_features, hidden_features)
        self.layer2 = GCNLayer(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, A_hat):
        # X: (n, in), A_hat: (n, n) sparse
        H = torch.relu(self.layer1(self.dropout(X), A_hat))   # (n, hidden)
        return self.layer2(self.dropout(H), A_hat)            # (n, out)
