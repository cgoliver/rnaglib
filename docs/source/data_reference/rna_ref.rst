Data Reference
==============

Graph Format
------------

Each graph contains structure information for one model of a PDB entry containing at least one RNA chain.

Graphs are stored in JSON node-link format which can be loaded with ``rnaglib.utils.load_graph`` or
`networkx <https://networkx.org/documentation/stable/reference/readwrite/json_graph.html>`_.
Since database release ``2.0.0`` (including current release ``3.1.0``), base-pairing and structural annotations are
generated with `fr3d-python <https://github.com/cgoliver/fr3d-python>`_ together with ``rnaglib``'s interface and
metadata transforms (``CifMetadata``, ``SmallMoleculeBindingTransform``, ``RBPTransform``).
Earlier legacy releases (up to ``1.0.0``) used ``x3dna-dssr``.

.. code-block:: python

    from rnaglib.utils import load_graph

    G = load_graph("path/to/graph.json")

Nodes
-----

Node IDs
~~~~~~~~

Node IDs are strings of the form ``<pdbid>.<chain_id>.<auth_resnum>[<icode>]`` (e.g. ``1fmn.A.2`` or ``1h4q.T.17A``).

Node Data
~~~~~~~~~

To access a residue's node attribute dictionary:

.. code-block:: python

    G.nodes[<node_id>]

Standard node attributes in database ``v3.1.0`` include:

* ``'nt'``: (``str``) canonical nucleotide code (e.g. ``'G'``, ``'U'``)
* ``'nt_code'``: (``str``) single-letter nucleotide code used by encoders (e.g. ``'G'``, ``'a'``)
* ``'nt_full'``: (``str``) 3-letter PDB residue/CCD name (e.g. ``'G'``, ``'PSU'``, ``'M2G'``)
* ``'chain_id'``: (``str``) author chain identifier (e.g. ``'A'``)
* ``'label_seq_id'``: (``int``) mmCIF sequential residue index along the polymer chain
* ``'is_modified'``: (``bool``) whether the residue is chemically modified
* ``'secondary_element'``: (``str`` or ``None``) secondary structure element assignment
* ``'xyz_P'``: (``list[float]`` or ``None``) 3D coordinates of the phosphorus (``P``) atom
* ``'xyz_centroid'``: (``list[float]``) 3D centroid coordinates of the residue heavy atoms
* ``'heavy_atoms'``: (``dict[str, list[float]]``, optional) all heavy-atom coordinates when built with ``--atom_coords_to_store all_atom``
* ``'binding_small-molecule-4.0A'``, ``'binding_small-molecule-6.0A'``, ``'binding_small-molecule-8.0A'``: (``dict`` or ``None``) small-molecule ligand info (``{'name': <CCD code>, 'id': <biopython_id>}``) within 4/6/8 Å (excluding crystallization additives)
* ``'binding_ion_4.0A'``, ``'binding_ion_6.0A'``, ``'binding_ion_8.0A'``: (``str`` or ``None``) bound ion ID within 4/6/8 Å
* ``'protein_binding'``: (``bool``) whether the residue contacts a protein chain
* ``'protein_binding_chains'``: (``list[str]``) contacting protein chain IDs
* ``'protein_content'``, ``'protein_content_4.0'``, ``'protein_content_6.0'``, ``'protein_content_8.0'``: (``int`` or ``float``) number/count of contacting protein atoms/residues at 4/6/8 Å

Edge Data
---------

Each directed edge stores its attribute dictionary:

.. code-block:: python

    G.edges[(<node_1>, <node_2>)]

* ``'LW'``: (``str``) Leontis–Westhof base-pair geometry (e.g. ``'cWW'``, ``'tHS'``), backbone connectivity (``'B53'``, ``'B35'``), or stacking interaction (when built with ``--include_stacking``)

Graph-level Data
----------------

Each graph also stores molecule-level metadata in ``G.graph``:

.. code-block:: python

    G.graph

* ``'name'``: (``str``) RNA identifier (typically PDB ID)
* ``'pdbid'``: (``str``) 4-character PDB entry identifier
* ``'ligand_to_smiles'``: (``dict[str, str]``) mapping from bound ligand CCD codes to canonical SMILES strings
* ``'resolution_high'``, ``'resolution_low'``: (``float``, optional) experimental structure resolution bounds (when reported in mmCIF)
* ``'ss'``, ``'seq'``: (``dict[str, str]``, optional) per-chain dot-bracket secondary structures and sequences (added by ``SecondaryStructureTransform``)

Graph Creation Pipeline
-----------------------

* ``src/rnaglib/prepare_data/fr3d_2_graphs.py``: runs ``fr3d-python`` on an mmCIF file to build the base 2.5D ``nx.DiGraph``
* ``src/rnaglib/prepare_data/main.py``: applies ``CifMetadata``, ``SmallMoleculeBindingTransform``, and ``RBPTransform`` via ``build_graph_from_cif`` and exposes the ``rnaglib_prepare_data`` CLI
