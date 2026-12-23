# RNA-VS (`rna_vs`)

Structure-based RNA virtual screening benchmark built natively from `rnaglib` DB v3.1.0 graphs, inspired by [RNAmigos2](https://www.nature.com/articles/s41467-025-57852-0). Given an RNA binding pocket and a library of candidate small molecules, models score compounds so true binders rank ahead of decoys.

## Dataset Construction & Splitting

On full DB v3.1.0, the default pipeline builds **352 pockets** across **125 molecule clusters** and **242 unique actives** (`239 train / 54 val / 59 test`):

1. **Pocket extraction**: Extracts non-covalent ligand copies from DB v3.1.0 (`binding_small-molecule-4.0A`). Residues within 4.0 Å form the pocket core (`in_pocket=True`), expanded with the 8.0 Å spatial shell plus 2-hop 2.5D BFS context (`size_thresholds=(6, 250)`). All `binding_small-molecule*` attributes and `ligand_to_smiles` are stripped from pocket graphs to prevent label leakage.
2. **Filtering**: Requires ≥ 5 RNA contacts at 4.0 Å and resolves CCD codes to canonical SMILES (bundled 414-code table with optional RCSB API fallback). Drops crystallization additives, polyamines, buffers, and tRNA-attached amino acids (`rnaglib.transforms.annotate.small_molecule`), protein-structured pockets (`max_pocket_protein_frac=0.25`), and RNA molecules `> 500` nt (`max_molecule_length=500`, excluding full ribosomes). Riboswitch cofactors (`SAM`, `TPP`, `FMN`, `PRF`, `AMZ`, …) are retained for ROBIN compatibility.
3. **Deduplication & merging**: Deduplicates repeat PDB depositions of the same `(molecule, ligand, site)` by keeping the highest-resolution representative, then merges overlapping multi-ligand sites on the same RNA via single-linkage Jaccard (≥ 0.25, capped at 5 sites/molecule).
4. **Homology-free splitting**: Clusters whole RNA molecules using two-tier US-align (`TM_long >= 0.50` or `min_len >= 20 & TM_short >= 0.70`) plus sequence identity (≥ 0.90) via `rnaglib.utils.pocket_utils`, splits clusters 70/15/15, and strictly holds out the 4 canonical ROBIN riboswitches (`2gdi`/`TPP`, `5btp`/`ZTP`, `2qwy`/`SAM_ll`, `3fu2`/`PreQ1`) in `test`.
5. **Split-scoped decoys**: Builds per-pocket `pdb_decoys` (other curated PDB RNA ligands outside the pocket's cluster and Tanimoto `< 0.85`, scoped to `train` actives for `train` and `train ∪ val` actives for `val` to prevent test-ligand leakage) and `matched_decoys` (property-matched, Tanimoto `< 0.40` decoys selected by `MatchedDecoyBuilder` from the bundled 6,099-compound ChEMBL pool `data/chembl_matched_decoys.json.gz`, reproducible via `data/build_chembl_decoy_pool.py` and disjoint from ROBIN).

## Evaluation Regimes & Metrics

`task.evaluate(model)` evaluates a model on **four complementary screening regimes**:

1. `pdb_selectivity`: rank each pocket's actives against other curated PDB RNA ligands (excluding cluster actives and Tanimoto ≥ 0.85 analogues).
2. `cross_pocket`: N×N selectivity across unique test actives (any pocket-blind model scores `0.500`).
3. `matched_decoys`: rank actives against physicochemical property-matched ChEMBL decoys (Tanimoto `< 0.40`, disjoint from ROBIN) selected by `MatchedDecoyBuilder`.
4. `robin`: zero-shot screening of 24,493 experimentally assayed compounds on the held-out ROBIN riboswitch targets.

Results are returned as a flat `{regime}/{metric}` dictionary:
- **Ranking metrics** (tie-averaged, computed for every regime): `auroc`, `auprc`, `ef_1`, `ef_5`, `ef_10`, and `bedroc_20`.
- **Seen vs. unseen ligand split** (`pdb_selectivity`, `matched_decoys`): `auroc_seen_ligand` and `auroc_unseen_ligand`.
- **Rognan pocket-swap controls** (`pdb_selectivity`, `matched_decoys`, `robin`): `rognan_auroc` (score when pairing each library with non-homologous pockets) and `delta_auroc = auroc - rognan_auroc`. Use `task.pocket_blind_baselines()` to measure ligand-only shortcuts directly.

## Files & Quick Start

- `ligands.py`: `LigandEncoder` (`"morgan"`, `"maccs"`, or 2D PyG `"graph"`), `MatchedDecoyBuilder`, train/eval ligand representations, ChEMBL decoy & ROBIN loaders.
- `data/build_chembl_decoy_pool.py`: documented script to regenerate `data/chembl_matched_decoys.json.gz` from the public ChEMBL REST API.
- `build_data.py`: Functional 5-stage curation pipeline (`step1_extract_pockets` → `step2_cluster_rna_molecules` → `step3_dedup_and_merge_sites` → `step4_split_by_rna_cluster` → `step5_build_screening_decoys`, orchestrated by `build_vs_dataset`).
- `task.py`: `VirtualScreening`, node-order-aligned `InPocketRepresentation`, metrics, and `pocket_blind_baselines()`.
- `model.py` / `demo.py`: Simple BCE PyG dual-encoder baseline (`VSPygModel`) and runnable demo.

```python
from rnaglib.tasks.RNA_VS import VirtualScreening, VSPygModel
from rnaglib.transforms import GraphRepresentation

task = VirtualScreening(root="RNA_VS_demo", ligand_encoding="morgan", debug=True)
task.add_representation(GraphRepresentation(framework="pyg"))
task.get_split_loaders(batch_size=16, shuffle=True)

model = VSPygModel.from_task(task)
model.train_model(task, epochs=20)
metrics = model.evaluate(task, split="test", include_rognan=True)
```

### Expected Output (`VSPygModel`, `morgan`, 20 epochs, full DB v3.1.0)

Running the baseline above on the full 352-pocket DB v3.1.0 build (`debug=False`, `set_seed(42)`) yields reference test metrics across all four regimes (`debug=True` builds 9 pockets in ~15s for smoke-testing and omits `robin`):

| Regime | `auroc` | `auroc_seen` / `unseen` | `rognan_auroc` (`delta_auroc`) | `ef_5` | `bedroc_20` | `n` |
|---|---:|---:|---:|---:|---:|---:|
| `pdb_selectivity` | 0.742 | 0.823 / 0.682 | 0.673 (+0.069) | 2.52 | 0.115 | 59 pockets |
| `cross_pocket` | 0.580 | — | — | 1.50 | 0.090 | 26 unique |
| `matched_decoys` | 0.733 | 0.809 / 0.676 | 0.665 (+0.068) | 6.32 | 0.378 | 59 pockets |
| `robin` | 0.431 | — | 0.428 (+0.003) | 0.62 | 0.033 | 4 targets |

The small positive `delta_auroc` (+0.069) and `cross_pocket` AUROC (0.580) show the simple BCE baseline captures modest pocket specificity on PDB pockets, while near-random zero-shot `robin` performance leaves clear headroom for stronger 3D encoders, pretraining, or ranking objectives.
