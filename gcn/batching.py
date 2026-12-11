"""Datasets of graphs: Q12 split_dataset (and later Q14 prepare_graphs_batch)."""
import torch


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
