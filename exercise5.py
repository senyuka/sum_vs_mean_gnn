"""sum vs mean aggregation in GNNs"""

import csv
from copy import deepcopy
from itertools import product
from pathlib import Path
import random
from statistics import mean, stdev

from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool


# 96 models in total
DATASETS = ["MUTAG", "IMDB-BINARY"]
AGGREGATIONS = ["sum", "mean"]
HIDDEN_DIMS = [32, 64]
NUM_LAYERS = [2, 3]
POOLINGS = ["sum", "mean"]
SEEDS = [0, 1, 2]
SPLIT_SEED = 42
EPOCHS = 100
PATIENCE = 20
BATCH_SIZE = 32
LEARNING_RATE = 10e-4
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_FILE = Path(__file__).resolve().parent / "results.csv"


def load_data(name):
    dataset = TUDataset(root=str(DATA_DIR), name=name)
    graphs = [dataset[i] for i in range(len(dataset))]
    for graph in graphs:
        if graph.x is None:
            graph.x = torch.ones((graph.num_nodes, 1))
        graph.x = graph.x.float()

    labels = [graph.y.item() for graph in graphs]
    train_ids, other_ids = train_test_split(
        list(range(len(graphs))), test_size=0.30,
        stratify=labels, random_state=SPLIT_SEED,
    )
    val_ids, test_ids = train_test_split(
        other_ids, test_size=0.50,
        stratify=[labels[i] for i in other_ids], random_state=SPLIT_SEED,
    )
    train_graphs = [graphs[i] for i in train_ids]
    val_graphs = [graphs[i] for i in val_ids]
    test_graphs = [graphs[i] for i in test_ids]
    return train_graphs, val_graphs, test_graphs, graphs[0].x.shape[1], dataset.num_classes


class GraphLayer(nn.Module):
    def __init__(self, dim, aggregation):
        super().__init__()
        self.aggregation = aggregation
        self.self_linear = nn.Linear(dim, dim, bias=False)
        self.neighbor_linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x, edge_index):
        src, dst = edge_index
        neighbors = torch.zeros_like(x)
        neighbors.index_add_(0, dst, x[src])
        if self.aggregation == "mean":
            degree = torch.bincount(dst, minlength=x.size(0)).clamp(min=1)
            neighbors = neighbors / degree.unsqueeze(1)
        own_part = self.self_linear(x)
        neighbor_part = self.neighbor_linear(neighbors)
        return torch.relu(own_part + neighbor_part)


class GraphClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim, num_layers,
                 aggregation, pooling):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            GraphLayer(hidden_dim, aggregation) for _ in range(num_layers)
        ])
        self.pool = global_add_pool if pooling == "sum" else global_mean_pool
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch):
        x = self.encoder(batch.x)
        for layer in self.layers:
            x = layer(x, batch.edge_index)
        graph_vectors = self.pool(x, batch.batch)
        return self.classifier(graph_vectors)


def train_one_epoch(model, loader, optimizer):
    model.train()
    for batch in loader:
        optimizer.zero_grad()
        logits = model(batch)
        loss = nn.functional.cross_entropy(logits, batch.y.view(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite")
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    for batch in loader:
        logits = model(batch)
        targets = batch.y.view(-1)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.numel()
        total_loss += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
    return correct / total, total_loss / total


def run_one_seed(train_graphs, val_graphs, input_dim, num_classes, config, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE)
    model = GraphClassifier(input_dim, num_classes, **config)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_score = (-1.0, float("-inf"))
    best_weights = None
    stale_epochs = 0

    for _ in range(EPOCHS):
        train_one_epoch(model, train_loader, optimizer)
        val_acc, val_loss = evaluate(model, val_loader)
        score = (val_acc, -val_loss)
        if score > best_score:
            best_score = score
            best_weights = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= PATIENCE:
            break

    model.load_state_dict(best_weights)
    return model, best_score[0], -best_score[1]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    configurations = list(product(HIDDEN_DIMS, NUM_LAYERS, POOLINGS))

    for dataset_name in DATASETS:
        train_graphs, val_graphs, test_graphs, input_dim, num_classes = load_data(dataset_name)
        print(f"\n{dataset_name}: {len(train_graphs)} train, "
              f"{len(val_graphs)} validation, {len(test_graphs)} test", flush=True)

        for aggregation in AGGREGATIONS:
            best_rank = (-1.0, float("-inf"))
            best_config, best_models = None, None
            for number, (dim, depth, pooling) in enumerate(configurations, start=1):
                config = dict(hidden_dim=dim, num_layers=depth,
                              aggregation=aggregation, pooling=pooling)
                runs = [run_one_seed(train_graphs, val_graphs, input_dim,
                                     num_classes, config, seed) for seed in SEEDS]
                val_mean = mean(run[1] for run in runs)
                rank = (val_mean, -mean(run[2] for run in runs))
                print(f"  {aggregation} {number}/{len(configurations)}: "
                      f"dim={dim}, layers={depth}, pool={pooling}, "
                      f"validation={val_mean:.1%}", flush=True)
                if rank > best_rank:
                    best_rank = rank
                    best_config = config
                    best_models = [run[0] for run in runs]

            test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE)
            test_scores = [evaluate(model, test_loader)[0] for model in best_models]
            results.append(dict(
                dataset=dataset_name, **best_config,
                validation_accuracy=best_rank[0],
                test_mean=mean(test_scores), test_std=stdev(test_scores),
            ))

    print("\nFinal test accuracy (mean +/- sample SD across seeds):")
    for row in results:
        print(f"{row['dataset']:12} {row['aggregation']:4} "
              f"{100 * row['test_mean']:.2f} +/- {100 * row['test_std']:.2f}%")

    with RESULTS_FILE.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
