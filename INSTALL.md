## Installation

`rnaglib` requires Python `>=3.10`. The package can be cloned and installed from source, or installed from PyPI inside a conda/mamba or virtual environment.

If you want GPU support, install [PyTorch](https://pytorch.org/get-started/locally/) matching your CUDA version before installing `rnaglib`. PyTorch Geometric (`torch_geometric`) is installed automatically as a dependency.

Then run:

```bash
pip install rnaglib
```

Or from source:

```bash
git clone https://github.com/cgoliver/rnaglib.git
cd rnaglib
pip install -e .
```

### Optional Dependencies

We use `fr3d-python` to [build 2.5D annotations from PDBs and mmCIFs](https://rnaglib.readthedocs.io/en/latest/code_index/rnaglib.prepare_data.html). Install it with:

```bash
pip install git+https://github.com/cgoliver/fr3d-python.git
```

To load graphs and train with DGL (optional; PyTorch Geometric is the default backend):

```bash
pip install dgl
```

Structure- and sequence-similarity-based dataset splitting (`CDHitComputer`, `StructureDistanceComputer`) depends on external binaries [cd-hit](https://sites.google.com/view/cd-hit), [USalign](https://zhanggroup.org/US-align/), and/or [RNAalign](https://zhanggroup.org/RNA-align/download.html) (and optionally `locarna` for sequence-structure alignments). You can install these via conda/bioconda or use the convenience script provided in this repository (tested on Linux):

```bash
chmod u+x install_dependencies.sh
./install_dependencies.sh /my/path/to/executables
```
