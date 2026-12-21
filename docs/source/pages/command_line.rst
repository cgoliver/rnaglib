Command Line Utilities
----------------------

We provide several command line utilities installed with ``rnaglib``.

Downloading a database
~~~~~~~~~~~~~~~~~~~~~~

Download a pre-built database of annotated RNA 3D structures from Zenodo to ``~/.rnaglib``::

    $ rnaglib_download -r nr

Use ``rnaglib_download --help`` to see options for selecting database versions, redundancy (``all``, ``nr``, or ``debug``), or output directories.

Database building
~~~~~~~~~~~~~~~~~

To build or update a local database of RNA structures along with their annotations from RCSB or local mmCIF files, use ``rnaglib_prepare_data``::

    $ rnaglib_prepare_data -s structures/ --tag first_build -o builds/ -d

Use ``rnaglib_prepare_data --help`` for all options (including ``--nr``, ``--atom_coords_to_store``, and ``--include_stacking``).

Minimal training example
~~~~~~~~~~~~~~~~~~~~~~~~

Run a quick PyTorch Geometric RGCN training smoke test on the debug dataset::

    $ rnaglib_first --epochs 2
