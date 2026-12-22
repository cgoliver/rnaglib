#!/usr/bin/env python3
"""Minimal end-to-end example: learn protein-binding preferences from nucleotide
identity and 2.5D RNA graph structure with a PyTorch Geometric RGCN.

To do so, we choose input features and targets, wrap an ``RNADataset`` in a
``DataLoader``, build a node-level RGCN model, and run a short training loop.
"""

import argparse

from rnaglib.dataset import RNADataset
from rnaglib.dataset_transforms import Collater, RandomSplitter
from rnaglib.learning.task_models import PygModel
from rnaglib.transforms import FeaturesComputer, GraphRepresentation
from torch.utils.data import DataLoader


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Minimal rnaglib example: train a PyG RGCN on protein-binding nucleotides."
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
    parser.add_argument("--batch-size", type=int, default=4, help="Mini-batch size (default: 4).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    args = parser.parse_args(argv)

    # 1. Choose node features, targets, and graph representation, then build the dataset
    features_computer = FeaturesComputer(
        nt_features="nt_code",
        nt_targets="protein_binding",
    )
    graph_rep = GraphRepresentation(framework="pyg")
    dataset = RNADataset(
        debug=True,
        features_computer=features_computer,
        representations=[graph_rep],
    )

    # 2. Split into train/validation subsets and build PyTorch DataLoaders with Collater
    train_idx, val_idx, _ = RandomSplitter()(dataset)
    train_ds = dataset.subset(train_idx)
    val_ds = dataset.subset(val_idx)

    collater = Collater(dataset)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collater)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collater)

    # 3. Define a node-level binary RGCN model and configure its optimizer and loss
    model = PygModel(
        num_node_features=features_computer.input_dim,
        num_classes=2,
        graph_level=False,
    )
    model.configure_training(learning_rate=args.lr)

    # 4. Run the supervised training and validation loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            graph = batch["graph"].to(model.device)
            model.optimizer.zero_grad()
            out = model(graph)
            loss = model.compute_loss(out, graph.y)
            loss.backward()
            model.optimizer.step()
            total_loss += loss.item()
        val_loss, _, _, _ = model.inference(val_loader)
        print(f"Epoch {epoch}: train_loss={total_loss / max(1, len(train_loader)):.4f}, val_loss={val_loss:.4f}")


if __name__ == "__main__":
    main()
