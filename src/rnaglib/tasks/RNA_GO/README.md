# RNA-GO

In this directory you can find the implementation of the `RNA-GO` task, a close equivalent of the GO-term
prediction task for proteins introduced by DeepFRI and evaluated as in GearNet.

It provides a single task (`rna_go`) that defaults to the **Biological Process** ontology aspect
(`ontology="biological_process"`, stored under `rna_go_bp`: 652 RNAs, 6 classes on DB v3.1.0). The other two
GO aspects are also supported as optional variants via the `ontology` argument:
`ontology="molecular_function"` (`rna_go_mf`: 1,135 RNAs, 3 classes) and `ontology="cellular_component"`
(`rna_go_cc`: 129 RNAs, 2 classes). Annotations come from
Rfam's own family-to-GO curation (`rfam2go`), joined onto PDB chains via `Rfam.pdb`, then propagated up the GO
DAG under the true-path rule so that labels reflect shared function across families rather than acting as a
proxy for Rfam family identity. GO terms are then frequency-filtered (`min_count`/`max_frequency`, following
DeepFRI's `>50 non-redundant chains` cutoff, scaled down to the PDB's smaller RNA coverage) and de-duplicated
(`corr_threshold`) -- see the `RNAGo` class docstring in `rna_go.py` for the full rationale.

Please note that some RNA have more than one annotation. Evaluation follows DeepFRI/GearNet: `Fmax`
(protein/RNA-centric maximum F-score) is the default metric, alongside a pair-centric micro-averaged AUPR
(`auprc_pair`).

## Project Structure

This repository contains two files:

1. `demo.py`
2. `rna_go.py`

### demo.py

This file contains a demonstration of how to use the `RNA-GO` task to train a simple model. It trains an RGCN and
outputs some performance metrics. It can be easily expanded for further model development. It uses an RGCN implemented
in the `learning` directory of this repo.

### rna_go.py

This is the task definition using `rnaglib`'s task API. It includes:

- Loading and preprocessing of the entire `rnaglib` dataset.
- Definition of the splitting strategy and - through inheritance - the model evaluation methods.

## Usage

To train and evaluate the model, simply run: `python demo.py`
