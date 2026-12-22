rnaglib.examples
================

Protein Binding (Minimal PyG Example)
-------------------------------------

This script (also installed as the ``rnaglib_first`` CLI command) trains a PyTorch Geometric RGCN to predict protein-binding nucleotides from nucleotide identity and 2.5D graph structure on the debug dataset.

.. code-block:: python

    from torch.utils.data import DataLoader
    from rnaglib.dataset import RNADataset
    from rnaglib.dataset_transforms import Collater, RandomSplitter
    from rnaglib.learning.task_models import PygModel
    from rnaglib.transforms import FeaturesComputer, GraphRepresentation

    # 1. Choose node features, targets, and representation, then build the dataset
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

    # 2. Split into train/validation subsets and batch graphs with Collater
    train_idx, val_idx, _ = RandomSplitter()(dataset)
    train_ds = dataset.subset(train_idx)
    val_ds = dataset.subset(val_idx)

    collater = Collater(dataset)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=collater)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=collater)

    # 3. Define a node-level binary RGCN model and configure optimizer/loss
    model = PygModel(
        num_node_features=features_computer.input_dim,
        num_classes=2,
        graph_level=False,
    )
    model.configure_training(learning_rate=1e-3)

    # 4. Run the supervised training and validation loop
    for epoch in range(2):
        model.train()
        for batch in train_loader:
            graph = batch["graph"].to(model.device)
            model.optimizer.zero_grad()
            loss = model.compute_loss(model(graph), graph.y)
            loss.backward()
            model.optimizer.step()
        val_loss, _, _, _ = model.inference(val_loader)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f}")


Benchmark Task Example
----------------------

For full benchmark evaluation, use one of the built-in tasks in :mod:`rnaglib.tasks`:

.. code-block:: python

    from rnaglib.tasks import ChemicalModification
    from rnaglib.transforms import GraphRepresentation
    from rnaglib.learning.task_models import PygModel

    # 1. Build (or load) the benchmark task, attach a representation, and create split loaders
    task = ChemicalModification(root="my_root", debug=True, precomputed=False)
    task.add_representation(GraphRepresentation(framework="pyg"))
    task.get_split_loaders(batch_size=8)

    # 2. Instantiate a model matching the task's metadata, train, and evaluate on the test split
    model = PygModel.from_task(task)
    model.train_model(task, epochs=5)
    test_metrics = model.evaluate(task, split="test")
    print(test_metrics)
