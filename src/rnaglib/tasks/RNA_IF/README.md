# RNA-IF

In this directory you can find the implementation of the `RNA-IF` task.
Given an RNA structure it predicts nucleotide identity on the node level.
Thereby, it allows model development for the inverse folding problem (structure to sequence).
Here, we implement this task on the entire `rnaglib` database as well as using a dataset and splits provided
in the following paper:

> Joshi, Chaitanya K., Arian R. Jamasb, Ramon Viñas, Charles Harris, Simon V. Mathis, Alex Morehead, Rishabh Anand, and
> Pietro Liò. "gRNAde: Geometric Deep Learning for 3D RNA inverse design."
> bioRxiv (2024) <https://doi.org/10.1101/2024.03.31.587283>

The accuracy score of this task is equivalent to the sequence recovery metric that is used in the above paper and
the inverse folding community.

## Project Structure

This repository contains three files:

1. `demo.py`
2. `inverse_folding.py`
3. `benchmark_demo.py`

### demo.py

This file contains a demonstration of how to use the `RNA-IF` task, in the implementation of `inverse_folding.py` to
train a simple model. It trains a multiclass RGCN and outputs some performance metrics.
It can be easily expanded for further model development.
It uses an RGCN implemented in the `learning` directory of this repo.

### inverse_folding.py

This is the task definition using `rnaglib`'s task API (`InverseFolding` and `gRNAde`). It includes:

- Loading and preprocessing of the entire `rnaglib` database (`15 < len < 300`).
- Sequence redundancy removal via CD-HIT and two-tier US-align structural similarity clustering (`TM_long >= 0.5` or `TM_short >= 0.7` for chains `>= 20 nt`).
- Creation of a dummy node attribute for node classification and sequence-recovery evaluation.
- `gRNAde` (`rna_if_bench`): loads and preprocesses the subset and splits from Joshi et al. (2024/2025).

### benchmark_demo.py

This file contains a demonstration of how to use the `gRNAde` (`rna_if_bench`) task, defined in `inverse_folding.py`,
using splits from Joshi et al. (2024/2025) to train a simple model.
It trains an RGCN and outputs some performance metrics.
It can be easily expanded for further model development.
It also uses an RGCN implemented in the `learning` directory of this repo.
This script takes a substantial amount of time to run.

## Usage

To train and evaluate the model, simply run: `python demo.py` or `python benchmark_demo.py`.
