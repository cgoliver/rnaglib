Installation
------------

``rnaglib`` requires Python ``>=3.10``. PyTorch and PyTorch Geometric (``torch_geometric``) are installed automatically as core dependencies.

PyPI Install
~~~~~~~~~~~~

::

    $ pip install rnaglib

Latest version
~~~~~~~~~~~~~~

::

    $ git clone https://github.com/cgoliver/rnaglib.git
    $ cd rnaglib
    $ pip install .

Optional dependencies
~~~~~~~~~~~~~~~~~~~~~

* **Annotating local mmCIF/PDB files** with ``fr3d-python``::

    $ pip install git+https://github.com/cgoliver/fr3d-python.git

* **DGL backend** (optional; PyTorch Geometric is the default)::

    $ pip install dgl

* **Sequence and structure similarity splitting** (``CDHitComputer``, ``StructureDistanceComputer``) requires ``cd-hit`` and ``USalign`` / ``RNAalign`` executables on your ``PATH`` (see ``install_dependencies.sh``).
