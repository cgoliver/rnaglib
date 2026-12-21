# Building RNA Databases with RNAglib

This module (`prepare_data`) contains all the necessary code to build databases of annotated RNA 3D structures, and the user interfaces with it through the `rnaglib_prepare_data` command line script.
Dataset creation follows these steps:

* Fetch raw RNA structures (`.cif`) from either:
  * RCSB PDB Databank (accepts the `--nr` flag to only use structures in the [BGSU Representative Set](https://www.bgsu.edu/research/rna/databases/non-redundant-list.html))
  * A local user-defined folder (`--rna-source local`)
* For each structure, run `fr3d-python` (`fr3d_to_graph`) to extract 2.5D base-pairing and backbone graphs
* Apply metadata and binding-interface transforms (`CifMetadata`, `SmallMoleculeBindingTransform`, `RBPTransform`) and store each graph in JSON node-link format
* If the `--annotate` flag is passed for pre-training:
  * Chop whole RNAs into smaller chunks (`--chop`)
  * Pre-compute local neighbourhoods and graphlets

## Quickstart

Print the help message:

```bash
rnaglib_prepare_data -h
```

Run a quick debug build with default values:

```bash
rnaglib_prepare_data -s structures/ --tag first_build -o builds/ -d
```

## Data versioning

The optional argument `--tag` is used to name the folder containing the final output.
For our distributions we use `rnaglib-<'all' or 'nr' or 'debug'>-<version><'-annotated' or ''>` depending on the build options.
We distribute data builds with all available RNAs (`all`), non-redundant structures according to the [BGSU Representative Set](https://www.bgsu.edu/research/rna/databases/non-redundant-list.html) (`nr`), and a 50-RNA `debug` subset.

## Output

After running the `--debug` test run above, `./builds/first_build/graphs/` contains up to `--n-debug` (default 10) `.json` files representing the annotated RNA graphs.

## Data building options

* `--nr`: only outputs RNAs from the non-redundant set from BGSU
* `--atom_coords_to_store`: list of atom names (default: `P`), or `all_atom` to save all heavy-atom coordinates
* `--include_stacking`: include stacking edges in the graph
* `--chop`: creates a `chops/` sub-folder containing chunked RNAs
* `--annotate`: builds graphlet annotations in `annot/` for node similarity kernels
* `--rnas`: restrict processing to a specific list of PDB IDs
