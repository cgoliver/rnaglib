Building 3D RNA Databases
-------------------------

The ``rnaglib.prepare_data`` module contains all the necessary code to build databases of annotated RNA 3D structures, and exposes the ``rnaglib_prepare_data`` command line script.
Database creation follows these steps:

* Fetch raw RNA structures (``.cif``) from either:

  * RCSB PDB Databank (accepts the ``--nr`` flag to restrict to structures in the `BGSU Representative Set <https://www.bgsu.edu/research/rna/databases/non-redundant-list.html>`_)
  * A local user-defined folder (``--rna-source local``)

* For each structure, run ``fr3d-python`` to extract Leontis–Westhof base pairs and backbone edges.
* Store the ``fr3d-python`` output in a NetworkX ``DiGraph`` object.
* Include additional annotations via ``CifMetadata``, ``SmallMoleculeBindingTransform``, and ``RBPTransform`` (ligand/ion binding, protein contacts, chemical modifications, etc.).


Quickstart
~~~~~~~~~~

Print the help message::

    $ rnaglib_prepare_data -h

Run a quick debug build with default values::

    $ rnaglib_prepare_data -s structures/ --tag first_build -o builds/ -d

Data versioning
~~~~~~~~~~~~~~~

The optional argument ``--tag`` is used to name the folder containing the final output.
For our distributions we use ``rnaglib-<'all' or 'nr' or 'debug'>-<version>`` depending on the build options.
We distribute data builds with all available RNAs (``all``), non-redundant structures according to the `BGSU Representative Set <https://www.bgsu.edu/research/rna/databases/non-redundant-list.html>`_ (``nr``), and a 50-RNA ``debug`` subset.

Output
~~~~~~

After running the ``--debug`` test run above, ``./builds/first_build/graphs/`` contains up to ``--n-debug`` (default 10) ``.json`` files with the annotated RNA graphs.

Data building options
~~~~~~~~~~~~~~~~~~~~~

* ``--nr``: only outputs RNAs from the non-redundant set from BGSU
* ``--atom_coords_to_store``: atom names to store (default ``P``), or ``all_atom`` for all heavy-atom coordinates
* ``--include_stacking``: include stacking edges in the graph
* ``--chop``: create chopped subgraphs
* ``--annotate``: compute graphlet annotations for node similarity kernels
