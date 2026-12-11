"""Q11: basic properties of the PROTEINS dataset and of one protein."""
import sys; sys.path.append(".")
import torch
from torch_geometric.datasets import TUDataset

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True)
print(dataset)
print("Number of graphs:", len(dataset))
print("Number of classes:", dataset.num_classes)
print("Node features:", dataset.num_node_features)

protein = dataset[0]
print(protein)
print("Nodes:", protein.num_nodes)
print("Edges (edge_index columns):", protein.num_edges)
print("Undirected edges:", protein.num_edges // 2,
      "| is_undirected:", protein.is_undirected())
print("Label:", int(protein.y))
print("Features per node:", protein.num_node_features)
print("First 3 feature rows:\n", protein.x[:3])

ys = torch.cat([g.y for g in dataset])
nodes = torch.tensor([g.num_nodes for g in dataset], dtype=torch.float)
print("Label counts:", torch.bincount(ys).tolist())
print("Nodes per graph: mean %.1f, min %d, max %d"
      % (nodes.mean(), nodes.min(), nodes.max()))

with open("results/q11_proteins.csv", "w") as f:
    f.write("item,value\n")
    for k, v in [("num_graphs", len(dataset)), ("num_classes", dataset.num_classes),
                 ("node_features", dataset.num_node_features),
                 ("protein0_nodes", protein.num_nodes),
                 ("protein0_edge_index_columns", protein.num_edges),
                 ("protein0_undirected_edges", protein.num_edges // 2),
                 ("protein0_label", int(protein.y)),
                 ("label0_count", int((ys == 0).sum())),
                 ("label1_count", int((ys == 1).sum())),
                 ("nodes_mean", round(nodes.mean().item(), 1)),
                 ("nodes_min", int(nodes.min())), ("nodes_max", int(nodes.max()))]:
        f.write("%s,%s\n" % (k, v))
