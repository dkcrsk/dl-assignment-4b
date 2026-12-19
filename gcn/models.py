"""GCN models: Q7 GCNLayer, Q8 GCN, Q15 GraphClassifier."""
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


def scatter_max(src, index, dim_size):
    """Max over the rows of src that share the same index: (N, h) -> (B, h).

    Uses torch_scatter.scatter (as in the assignment) if it is installed,
    otherwise PyTorch's built-in scatter_reduce, which gives the same result.
    """
    try:
        from torch_scatter import scatter
        return scatter(src, index, dim=0, dim_size=dim_size, reduce='max')
    except ImportError:
        out = src.new_zeros(dim_size, src.shape[1])
        idx = index.unsqueeze(1).expand_as(src)
        return out.scatter_reduce(0, idx, src, reduce='amax',
                                  include_self=False)


class GraphClassifier(nn.Module):
    """Q15: GCN -> ReLU -> scatter(max) per graph -> Linear.

    num_classes=1 gives one logit per graph (for BCEWithLogitsLoss), and the
    output is the 1D tensor (B,). With num_classes > 1 the output is (B, k).
    dropout: optional, passed on to the GCN (default 0.0 = assignment model).
    """

    def __init__(self, in_features, hidden_features, num_classes,
                 dropout=0.0):
        super().__init__()
        self.gcn = GCN(in_features, hidden_features, hidden_features,
                       dropout=dropout)
        self.linear = nn.Linear(hidden_features, num_classes)

    def forward(self, X, A_B, batch, num_graphs=None):
        # X: (N, c), A_B: (N, N) sparse block diagonal, batch: (N,) graph ids
        if num_graphs is None:
            num_graphs = int(batch.max()) + 1
        H = torch.relu(self.gcn(X, A_B))                       # (N, h)
        pooled = scatter_max(H, batch, num_graphs)             # (B, h)
        logits = self.linear(pooled)                           # (B, k)
        return logits.squeeze(-1) if logits.shape[-1] == 1 else logits
