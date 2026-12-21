Machine Learning Tutorial
=========================

RNAGlib Data Structures
-----------------------

We have introduced the 2.5D graph format in :doc:`tuto_2.5d`.
RNAGlib provides access to collections of RNAs for machine learning with PyTorch.
It revolves around the usual ``Dataset`` and ``DataLoader`` objects, along with ``FeaturesComputer`` and ``Representation`` transforms:

* ``RNADataset`` holds a collection of RNA structures and applies transforms, featurizers, and representations on demand.
* ``FeaturesComputer`` selects relevant node or graph attributes and encodes them as PyTorch tensors.
* ``Representation`` converts each RNA into a geometric representation (2.5D graph, GVP graph, point cloud, voxel grid, sequence, or subgraph ring) for PyTorch Geometric, NetworkX, or DGL.
* ``Splitter`` and ``Collater`` split datasets and batch heterogeneous representations into PyTorch ``DataLoader`` objects.

Datasets
~~~~~~~~

The ``rnaglib.dataset.RNADataset`` object builds and provides access to collections of RNAs.
By default, our hosted database on Zenodo is downloaded automatically (pass ``debug=True`` for a quick 50-RNA subset).
Alternatively, provide your own directory of annotated JSON graphs via ``dataset_path``.

.. code-block:: python

    from rnaglib.dataset import RNADataset

    dataset = RNADataset(debug=True)

Datasets can be indexed by integer or queried by PDB ID via ``get_by_name()``:

.. code-block:: python

    rna_1 = dataset[0]
    pdbid = list(dataset.all_rnas.keys())[0]
    rna_2 = dataset.get_by_name(pdbid)

Each item is a dictionary containing ``'rna'`` (an ``nx.DiGraph``), ``'graph_path'``, and ``'cif_path'``, plus one entry per registered representation.

FeaturesComputer
~~~~~~~~~~~~~~~~

``FeaturesComputer`` selects raw RNA annotations and encodes them as PyTorch tensors:

.. code-block:: python

    from rnaglib.transforms import FeaturesComputer

    features_computer = FeaturesComputer(
        nt_features=["nt_code"],
        nt_targets=["protein_binding"],
    )
    features_computer.add_feature("is_modified")
    print(features_computer.input_dim)  # 5

Representations
~~~~~~~~~~~~~~~

``Representation`` converts raw RNA graphs and encoded features into tensors suitable for neural networks.
Multiple representations (``GraphRepresentation``, ``GVPGraphRepresentation``, ``PointCloudRepresentation``, ``VoxelRepresentation``, ``SequenceRepresentation``) can be attached to the same dataset:

.. code-block:: python

    from rnaglib.dataset import RNADataset
    from rnaglib.transforms import (
        FeaturesComputer,
        GraphRepresentation,
        PointCloudRepresentation,
        VoxelRepresentation,
    )

    features_computer = FeaturesComputer(
        nt_features=["nt_code"],
        nt_targets=["protein_binding"],
    )
    dataset = RNADataset(
        debug=True,
        features_computer=features_computer,
        representations=[
            GraphRepresentation(framework="pyg"),
            PointCloudRepresentation(),
            VoxelRepresentation(spacing=4.0),
        ],
    )
    sample = dataset[0]
    print(sample.keys())
    # dict_keys(['rna', 'graph_path', 'cif_path', 'graph', 'point_cloud', 'voxel'])

DataLoader
~~~~~~~~~~

Combine a ``Splitter`` with ``Collater`` and PyTorch's ``DataLoader`` to iterate over mini-batches:

.. code-block:: python

    from torch.utils.data import DataLoader
    from rnaglib.dataset_transforms import Collater, RandomSplitter

    train_idx, val_idx, test_idx = RandomSplitter()(dataset)
    train_set = dataset.subset(train_idx)

    collater = Collater(dataset=dataset)
    train_loader = DataLoader(
        dataset=train_set,
        shuffle=True,
        batch_size=4,
        num_workers=0,
        collate_fn=collater,
    )

    for batch in train_loader:
        pyg_batch = batch["graph"]
        break

Additional Inputs and Outputs
-----------------------------

You can request any combination of node- or graph-level attributes listed in :doc:`../data_reference/rna_ref` (or custom transforms via ``custom_encoders``):

.. code-block:: python

    features_computer = FeaturesComputer(
        nt_features=["nt_code", "is_modified"],
        nt_targets=["protein_binding", "binding_ion_6.0A"],
    )

For ready-made benchmark datasets, similarity-aware splits, and standardized evaluation metrics, see :doc:`tuto_tasks`.
