"""Graph pre-processing (questions 3, 5, 6 and 13).

The bodies of the Q3, Q5 and Q6 functions are copied unchanged from the
groupmates' notebook ``part1_q1_6.ipynb``; only the function wrappers were
added so that later questions can import them.
"""
import numpy as np
import scipy.sparse as sp
import torch


def adjacency_and_degree(edge_index, n):
    """Q3: sparse float32 adjacency matrix A and degree matrix D (both COO).

    edge_index: (2, num_edges) tensor or array; every undirected edge is
    already stored in both directions (question 2).
    """
    edge_index = np.asarray(edge_index)
    rows, cols = edge_index[0], edge_index[1]
    values = np.ones(edge_index.shape[1], dtype=np.float32)
    A = sp.coo_matrix((values, (rows, cols)), shape=(n, n), dtype=np.float32)

    degrees = np.asarray(A.sum(axis=1)).flatten()
    D = sp.diags(degrees, format='coo', dtype=np.float32)
    return A, D


def normalize_adjacency(A):
    """Q5: A_hat = D~^{-1/2} (A + I) D~^{-1/2}, sparse float32 COO."""
    n = A.shape[0]
    I = sp.identity(n, dtype=np.float32, format='coo')
    A_tilde = (A + I).tocoo()

    d_tilde = np.asarray(A_tilde.sum(axis=1)).flatten()
    D_inv_sqrt = sp.diags(d_tilde ** -0.5, format='coo', dtype=np.float32)

    A_hat = (D_inv_sqrt @ A_tilde @ D_inv_sqrt).tocoo().astype(np.float32)
    return A_hat


def to_torch_sparse(A_hat):
    """Q6: scipy COO matrix -> coalesced torch sparse COO tensor (float32)."""
    A_hat = A_hat.tocoo()
    indices = torch.tensor(np.vstack((A_hat.row, A_hat.col)), dtype=torch.long)
    values = torch.tensor(A_hat.data, dtype=torch.float)
    A_hat_t = torch.sparse_coo_tensor(indices, values, size=A_hat.shape,
                                      dtype=torch.float).coalesce()
    return A_hat_t


def cora_a_hat(data):
    """Convenience: the sparse torch A_hat of a PyG Data object (Q3+Q5+Q6)."""
    A, _ = adjacency_and_degree(data.edge_index.numpy(), data.num_nodes)
    return to_torch_sparse(normalize_adjacency(A))


def get_a_norm(graph):
    """Q13: normalized adjacency A_hat of one graph (e.g. train_dataset[0]).

    Reuses Q3 (adjacency) and Q5 (normalization). Returns a scipy.sparse COO
    float32 matrix of shape (num_nodes, num_nodes). num_nodes is passed
    explicitly so that isolated nodes (no edges) still get a row: their
    A_hat row is just the self-loop with value 1.
    """
    A, _ = adjacency_and_degree(graph.edge_index.cpu().numpy(), graph.num_nodes)
    return normalize_adjacency(A)
