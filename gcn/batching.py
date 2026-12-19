"""Datasets of graphs: Q12 split_dataset and Q14 prepare_graphs_batch."""
import scipy.sparse as sp
import torch

from gcn.graph_utils import get_a_norm, to_torch_sparse


def split_dataset(dataset, seed=0, train_frac=0.8, valid_frac=0.1):
    """Q12: 80/10/10 split using the random permutation from the assignment.

    Returns train_dataset, valid_dataset, test_dataset (PyG dataset subsets).
    With the defaults, PROTEINS (1113 graphs) gives 890 / 111 / 112 graphs.
    """
    torch.random.manual_seed(seed)
    indices = torch.randperm(len(dataset))

    n_train = int(train_frac * len(dataset))
    n_valid = int(valid_frac * len(dataset))

    train_dataset = dataset[indices[:n_train]]
    valid_dataset = dataset[indices[n_train:n_train + n_valid]]
    test_dataset = dataset[indices[n_train + n_valid:]]
    return train_dataset, valid_dataset, test_dataset


def prepare_graphs_batch(dataset):
    """Q14: one big disconnected graph out of all graphs in `dataset`.

    Returns
      A_B     (N, N) sparse torch COO: block-diagonal matrix of the A_hat's
      X       (N, c) float: node features of all graphs, stacked
      batch   (N,)   long: batch[v] = position i of the graph node v is from
      labels  (B,)   float: one label per graph
    where N is the total number of nodes and B = len(dataset).
    """
    adj_matrices = []
    feature_matrices = []
    batch_indices = []
    labels = []

    for i, graph in enumerate(dataset):
        adj_matrices.append(get_a_norm(graph))                            # Q13
        feature_matrices.append(graph.x)                                  # (n_i, c)
        batch_indices.append(torch.full((graph.num_nodes,), i,
                                        dtype=torch.long))                # (n_i,)
        labels.append(graph.y.float())                                    # (1,)

    A_B = to_torch_sparse(sp.block_diag(adj_matrices, format='coo'))      # Q6
    X = torch.cat(feature_matrices, dim=0)
    batch = torch.cat(batch_indices, dim=0)
    y = torch.cat(labels, dim=0)
    return A_B, X, batch, y
