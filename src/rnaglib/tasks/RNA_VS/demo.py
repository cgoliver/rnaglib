"""End-to-end demonstration of VirtualScreening (``rna_vs``)."""

from rnaglib.tasks.RNA_VS import VirtualScreening, VSPygModel
from rnaglib.transforms import GraphRepresentation
from rnaglib.utils.misc import set_seed

if __name__ == "__main__":
    set_seed(42)

    # Choose ligand_encoding in {"morgan", "maccs", "graph"} (2D PyG molecular graph).
    # Set graph_path="path/to/rnaglib-all-3.1.0/graphs" for a full build, or debug=True locally.
    task = VirtualScreening(
        root="RNA_VS_demo",
        ligand_encoding="morgan",
        train_negative_mode="pdb",
        debug=True,
        recompute=True,
    )
    task.add_representation(GraphRepresentation(framework="pyg"))
    task.get_split_loaders(batch_size=8, shuffle=True, num_workers=0)

    print("Task metadata:", task.describe())
    print("Pocket-blind baselines:", task.pocket_blind_baselines(split="test"))

    model = VSPygModel.from_task(task, hidden_dim=64, num_layers=3)
    model.train_model(task, epochs=10, log_every=5)

    metrics = model.evaluate(task, split="test", include_rognan=True)
    print("\nTest evaluation:")
    for k, v in sorted(metrics.items()):
        print(f"  {k:40s}: {v:.4f}")
