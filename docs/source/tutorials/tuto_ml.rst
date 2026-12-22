Machine Learning Tutorial
=========================

RNAGlib Data Structures
-----------------------

We have introduced the 2.5D graph format in :doc:`tuto_2.5d`.
RNAGlib provides access to collections of RNAs for machine learning with PyTorch.
It revolves around the usual ``Dataset`` and ``DataLoader`` objects, along with ``FeaturesComputer`` and ``Representation`` transforms:

* ``RNADataset`` is an iterable collection of RNA structures that applies transforms, featurizers, and representations on demand.
* ``FeaturesComputer`` acts as a transform selecting relevant node or graph attributes and encoding them into PyTorch tensors ready for deep learning.
* ``Representation`` converts each RNA into a geometric representation (e.g. 2.5D graphs, GVP graphs, point clouds, voxel grids, sequences, or subgraph rings) for PyTorch Geometric, NetworkX, or DGL.
* ``Splitter`` and ``Collater`` handle dataset splitting and batching of heterogeneous representations into PyTorch ``DataLoader`` objects.

Datasets
~~~~~~~~

The ``rnaglib.dataset.RNADataset`` object builds and provides access to collections of RNAs.
By default, our hosted database on Zenodo is downloaded automatically (pass ``debug=True`` for a quick 50-RNA subset).
Alternatively, provide your own directory of annotated JSON graphs via ``dataset_path``.

.. code-block:: python

    from rnaglib.dataset import RNADataset

    # Download and load the 50-RNA debug build (omit debug=True for the full dataset)
    dataset = RNADataset(debug=True)

Different database subsets can be specified with ``RNADataset`` parameters:

* ``version="3.1.0"``: which Zenodo data build to load.
* ``redundancy="nr"``: by default only non-redundant structures are loaded; pass ``redundancy="all"`` to include all RNAs.
* ``rna_id_subset=[...]``: restrict the dataset to a specific list of PDB IDs.

Datasets can be indexed like a list or queried directly by PDB ID via ``get_by_name()``:

.. code-block:: python

    # Index by position in the dataset
    rna_1 = dataset[0]

    # Or fetch a specific RNA by its PDB ID
    pdbid = list(dataset.all_rnas.keys())[0]
    rna_2 = dataset.get_by_name(pdbid)

Each returned item is a dictionary with three base entries (plus one entry per registered representation):

* ``'rna'``: the raw 2.5D graph as an ``nx.DiGraph``, which you can inspect as shown in :doc:`tuto_2.5d`.
* ``'graph_path'``: path to the annotated JSON graph file on disk.
* ``'cif_path'``: path to the source mmCIF structure file (when available).

FeaturesComputer
~~~~~~~~~~~~~~~~

The next key object is ``FeaturesComputer``. It acts on raw RNA graphs to select relevant node- or graph-level annotations and encode them into PyTorch tensors.
As an example, we use nucleotide identity (``'nt_code'``) as input and protein binding (``'protein_binding'``) as the target.
You can also add more features after creation or register custom encoders:

.. code-block:: python

    from rnaglib.transforms import FeaturesComputer

    # Select input nucleotide features and prediction targets
    features_computer = FeaturesComputer(
        nt_features=["nt_code"],
        nt_targets=["protein_binding"],
    )
    # Append an extra node feature after initialization
    features_computer.add_feature("is_modified")
    print(features_computer.input_dim)  # 5

Representations
~~~~~~~~~~~~~~~

Previously, indexing ``dataset`` only returned raw NetworkX graphs.
Attaching one or more ``Representation`` objects post-processes each RNA and its encoded features into framework-ready tensors.
The most common one is ``GraphRepresentation``, supporting PyTorch Geometric (``framework="pyg"``), NetworkX (``"nx"``), or DGL (``"dgl"``):

.. code-block:: python

    from rnaglib.dataset import RNADataset
    from rnaglib.transforms import FeaturesComputer, GraphRepresentation

    # Build a dataset that yields PyTorch Geometric graphs with encoded node features and targets
    features_computer = FeaturesComputer(
        nt_features=["nt_code"],
        nt_targets=["protein_binding"],
    )
    graph_rep = GraphRepresentation(framework="pyg")
    dataset = RNADataset(
        debug=True,
        features_computer=features_computer,
        representations=[graph_rep],
    )
    print(dataset[0]["graph"])

RNAGlib also supports other geometric representations—including ``GVPGraphRepresentation``, ``PointCloudRepresentation``, ``VoxelRepresentation``, and ``SequenceRepresentation``—and you can subclass ``rnaglib.transforms.Representation`` to define your own.
Multiple representations can be attached to the same dataset simultaneously:

.. code-block:: python

    from rnaglib.transforms import PointCloudRepresentation, VoxelRepresentation

    # Add point-cloud and 3D voxel representations on top of the graph representation
    pc_rep = PointCloudRepresentation()
    voxel_rep = VoxelRepresentation(spacing=4.0)

    dataset.add_representation(pc_rep)
    dataset.add_representation(voxel_rep)

    sample = dataset[0]
    print(sample.keys())
    # dict_keys(['rna', 'graph_path', 'cif_path', 'graph', 'point_cloud', 'voxel'])

Each added representation populates a corresponding key in ``sample``:

* ``sample["voxel"]`` is a dictionary containing 4D feature and target grids in PyTorch ``(C, X, Y, Z)`` order:

  * ``voxel_feats``: tensor of shape ``(num_features, nx, ny, nz)``
  * ``voxel_target``: tensor of shape ``(num_targets, nx, ny, nz)`` (when targets are configured)

* ``sample["point_cloud"]`` is a dictionary containing nucleotide coordinates, features, targets, and node IDs:

  * ``point_cloud_coords``: tensor of shape ``(num_nodes, 3)``
  * ``point_cloud_feats``: tensor of shape ``(num_nodes, num_features)``
  * ``point_cloud_targets``: tensor of shape ``(num_nodes, num_targets)``
  * ``point_cloud_nodes``: list of residue ID strings (e.g. ``['1fmn.A.1', '1fmn.A.2', ...]``)

DataLoader
~~~~~~~~~~

The last step before training is to split the dataset in a principled way and batch heterogeneous representations automatically.
``rnaglib.dataset_transforms`` provides ``Splitter`` classes (random or sequence/structure-similarity-aware) and a ``Collater`` that delegates batching to each attached representation:

.. code-block:: python

    from torch.utils.data import DataLoader
    from rnaglib.dataset_transforms import Collater, RandomSplitter

    # 1. Split dataset indices into train / validation / test partitions
    train_idx, val_idx, test_idx = RandomSplitter()(dataset)
    train_set = dataset.subset(train_idx)

    # 2. Wrap the subset in a PyTorch DataLoader using Collater to batch all representations
    collater = Collater(dataset=dataset)
    train_loader = DataLoader(
        dataset=train_set,
        shuffle=True,
        batch_size=4,
        num_workers=0,
        collate_fn=collater,
    )

    # 3. Each batch is a dictionary with the same keys as a single sample, now batched
    for batch in train_loader:
        pyg_batch = batch["graph"]
        break

More Advanced Functionalities
-----------------------------

Additional Inputs and Outputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Adding more input features to your graphs is straightforward: list any combination of node- or graph-level attributes documented in :doc:`../data_reference/rna_ref` (or attach custom transforms via ``custom_encoders``).
You can similarly switch to a multi-target setup by passing multiple target names, leaving the rest of the pipeline unchanged:

.. code-block:: python

    # Combine multiple input features and multi-target node annotations
    features_computer = FeaturesComputer(
        nt_features=["nt_code", "is_modified"],
        nt_targets=["protein_binding", "binding_ion_6.0A"],
    )

Unsupervised Pre-training
~~~~~~~~~~~~~~~~~~~~~~~~~

Because structural RNA datasets are relatively small, pre-training node embeddings to approximate a subgraph similarity kernel :math:`K(sg_1, sg_2) \approx \langle f(sg_1), f(sg_2) \rangle` can improve downstream performance (as introduced in `VeRNAl <https://github.com/cgoliver/vernal>`_).

``rnaglib`` supports subgraph similarity functions through ``SimFunctionNode`` and packages kernel computation into ``RingRepresentation`` (which optionally subsamples ``max_size_kernel`` nodes per batch to keep pairwise kernel matrices tractable).
Attaching ``RingRepresentation`` adds a ``'ring'`` entry to each collated batch containing the pairwise subgraph similarity matrix:

.. code-block:: python

    from rnaglib.algorithms import SimFunctionNode
    from rnaglib.transforms import RingRepresentation

    # Define a 2-hop subgraph similarity kernel and wrap it in a RingRepresentation
    node_simfunc = SimFunctionNode(method="R_1", depth=2)
    ring_rep = RingRepresentation(node_simfunc=node_simfunc, max_size_kernel=100)
    dataset.add_representation(ring_rep)

For ready-made benchmark datasets, similarity-aware splits, and standardized evaluation metrics, see :doc:`tuto_tasks`.
