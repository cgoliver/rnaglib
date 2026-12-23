"""VirtualScreening (``rna_vs``): leak-controlled, multi-regime RNA virtual screening benchmark.

Built natively from DB v3.1.0 RNA structure graphs:
- Curated non-covalent RNA-ligand pockets (cofactors kept for ROBIN compatibility;
  polyamines, crystallization additives, tRNA-attached amino acids, protein-structured
  pockets, and chains > 500 nt excluded by default).
- Deduplicated sites and single-linkage multi-ligand site merging with per-molecule caps.
- Whole-molecule two-tier US-align + sequence clustering with strict ROBIN holdout in ``test``.
- Node-order-aligned ``in_pocket`` mask (via ``residue_order_key``) plus optional
  ``in_pocket`` residue feature for compatibility with all 2.5D and 3D encoders.
- Selectable ligand encodings (``"morgan"``, ``"maccs"``, or 2D PyG ``"graph"``).
- Anti-shortcut evaluation across ``pdb_selectivity``, ``cross_pocket``, pure-RDKit
  ``matched_decoys``, and zero-shot experimental HTS ``robin``, reporting AUROC, AUPRC,
  EF@1%/5%/10%, BEDROC(20), seen- vs unseen-ligand AUROC, and Rognan pocket-swap controls.
"""

from __future__ import annotations

import collections
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn import metrics
from torch.utils.data import DataLoader

from rnaglib.config.data_release import TASKS_DATA_VERSION
from rnaglib.dataset import RNADataset
from rnaglib.dataset_transforms import Collater, NameSplitter
from rnaglib.encoders import BoolEncoder
from rnaglib.tasks import Task
from rnaglib.tasks.RNA_VS.build_data import DEFAULT_SEED, POCKET_SIZE_THRESHOLDS, build_vs_dataset
from rnaglib.tasks.RNA_VS.ligands import (
    EvalLigandRepresentation,
    LigandEncoder,
    TrainLigandRepresentation,
    load_robin_hts,
)
from rnaglib.transforms import FeaturesComputer, Representation
from rnaglib.transforms.represent.graph import residue_order_key


def _tied_score_groups(scores: np.ndarray, is_active: np.ndarray):
    """Yield ``(start_0idx, end_0idx, n_actives_in_group)`` sorted by descending score.

    Design rule: screening libraries place actives first, so naive stable argsort
    would award constant/collapsed models perfect EF and BEDROC=1.0. Grouping ties
    lets us compute exact uniform-random tie-averaged expectations instead.
    """
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = is_active[order]
    n = len(s_sorted)
    boundaries = np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))
    for start, end in zip(starts, ends):
        yield int(start), int(end), int(y_sorted[start:end].sum())


def enrichment_factor(scores: np.ndarray, is_active: np.ndarray, frac: float = 0.01) -> float:
    """Tie-averaged Enrichment Factor at top ``frac`` of ranked compounds (random = 1.0)."""
    scores = np.asarray(scores, dtype=np.float64)
    is_active = np.asarray(is_active, dtype=np.int64)
    n = len(scores)
    n_actives = int(is_active.sum())
    if n == 0 or n_actives == 0:
        return float("nan")
    n_top = max(1, int(np.ceil(frac * n)))
    expected_hits = 0.0
    for start, end, a_group in _tied_score_groups(scores, is_active):
        if start >= n_top:
            break
        overlap = min(end, n_top) - start
        expected_hits += overlap * (a_group / float(end - start))
    return float((expected_hits / n_top) / (n_actives / n))


def bedroc_score(scores: np.ndarray, is_active: np.ndarray, alpha: float = 20.0) -> float:
    """Tie-averaged Boltzmann-Enhanced Discrimination of ROC (Truchon & Bayly, 2007), in ``[0, 1]``."""
    scores = np.asarray(scores, dtype=np.float64)
    is_active = np.asarray(is_active, dtype=np.int64)
    n = len(scores)
    n_act = int(is_active.sum())
    if n == 0 or n_act == 0 or n_act == n:
        return float("nan")

    ra = n_act / float(n)
    weights = np.exp(-alpha * np.arange(1, n + 1, dtype=np.float64) / float(n))
    rie_sum = 0.0
    for start, end, a_group in _tied_score_groups(scores, is_active):
        if a_group:
            rie_sum += (a_group / float(end - start)) * float(weights[start:end].sum())

    denom_exp = 1.0 - np.exp(-alpha)
    rie = rie_sum / (ra * denom_exp / np.expm1(alpha / float(n)))

    # Overflow-safe algebraic equivalent of (1 - exp(alpha * ra)) / (ra * (1 - exp(alpha)))
    rie_min = (np.exp(-alpha * (1.0 - ra)) - np.exp(-alpha)) / (ra * denom_exp)
    rie_max = (1.0 - np.exp(-alpha * ra)) / (ra * denom_exp)
    if np.isclose(rie_max, rie_min):
        return float("nan")
    return float(np.clip((rie - rie_min) / (rie_max - rie_min), 0.0, 1.0))


def compute_vs_metrics(scores: np.ndarray, is_active: np.ndarray) -> dict[str, float]:
    """Compute standard virtual-screening ranking metrics for a single pocket."""
    scores = np.asarray(scores, dtype=np.float64)
    is_active = np.asarray(is_active, dtype=np.int64)
    if len(scores) < 2 or is_active.sum() == 0 or is_active.sum() == len(scores):
        return {}
    return {
        "auroc": float(metrics.roc_auc_score(is_active, scores)),
        "auprc": float(metrics.average_precision_score(is_active, scores)),
        "ef_1": enrichment_factor(scores, is_active, frac=0.01),
        "ef_5": enrichment_factor(scores, is_active, frac=0.05),
        "ef_10": enrichment_factor(scores, is_active, frac=0.10),
        "bedroc_20": bedroc_score(scores, is_active, alpha=20.0),
    }


def _mean_metric_dicts(per_pocket: list[dict[str, float]]) -> dict[str, float]:
    if not per_pocket:
        return {}
    keys = sorted({k for d in per_pocket for k in d})
    out = {}
    for k in keys:
        vals = [d[k] for d in per_pocket if k in d and np.isfinite(d[k])]
        if vals:
            out[k] = float(np.mean(vals))
    return out


class InPocketRepresentation(Representation):
    """Boolean ``in_pocket`` mask aligned with ``GraphRepresentation`` node ordering.

    Uses ``residue_order_key(rna_graph)`` so the mask aligns 1-to-1 with ``Data.x``.
    """

    name = "in_pocket"

    def __call__(self, rna_graph, features_dict):
        in_pocket = nx.get_node_attributes(rna_graph, "in_pocket")
        ordered_nodes = sorted(rna_graph.nodes(), key=residue_order_key(rna_graph))
        return [bool(in_pocket.get(n, False)) for n in ordered_nodes]

    def batch(self, samples):
        return torch.tensor([flag for sample in samples for flag in sample], dtype=torch.bool)


class VirtualScreening(Task):
    """Clean, leak-controlled RNA virtual screening benchmark built natively from DB v3.1.0.

    Dataset curation rules (filtering, deduplication, whole-molecule clustering, ROBIN
    holdout, and split-scoped decoy generation) are fixed once in
    :mod:`rnaglib.tasks.RNA_VS.build_data` and decoupled from this ``Task`` runtime API.

    :param root: directory to store the built task dataset, splits, screening libraries, and ligand cache.
    :param graph_path: optional folder of DB v3.1.0 JSON graphs. If ``None``, uses
        ``RNADataset(version=version, redundancy="all", debug=debug, get_pdbs=False)``.
    :param ligand_encoding: ``"morgan"`` (1024-bit ECFP4), ``"maccs"`` (166-bit MACCS keys),
        or ``"graph"`` (2D PyG molecular graph with 33-dim atom features and 4 bond types).
    :param train_negative_mode: negative ligand pool sampled during training (``"pdb"``, ``"matched"``,
        or ``"mixed"``). Default ``"pdb"`` trains pocket selectivity on train-split PDB ligands only;
        ``"matched"`` and ``"mixed"`` draw from the ChEMBL property-matched decoy pool (disjoint from
        ROBIN, keeping ``robin`` evaluation strictly zero-shot).
    :param include_in_pocket_feature: if ``True``, include ``in_pocket`` in ``nt_features`` (in addition
        to ``InPocketRepresentation``) so any 2.5D/3D encoder can read it directly as a node channel.
    :param precomputed: if ``True``, try downloading the precomputed task archive from Zenodo.
    """

    input_var = "nt_code"
    target_var = "actives"
    name = "rna_vs"
    version = TASKS_DATA_VERSION
    default_metric = "pdb_selectivity/auroc"

    def __init__(
        self,
        root: os.PathLike | str,
        graph_path: Optional[os.PathLike | str] = None,
        ligand_encoding: str = "morgan",
        train_negative_mode: str = "pdb",
        include_in_pocket_feature: bool = True,
        precomputed: bool = False,
        **kwargs,
    ):
        self.graph_path = Path(graph_path) if graph_path is not None else None
        self.ligand_encoding = ligand_encoding.lower()
        self.train_negative_mode = train_negative_mode
        self.include_in_pocket_feature = bool(include_in_pocket_feature)

        self.pocket_records: dict[str, dict] = {}
        self.ligand_encoder: Optional[LigandEncoder] = None

        meta = {
            "multi_label": False,
            "graph_level": True,
            "ligand_encoding": self.ligand_encoding,
        }
        size_thresholds = kwargs.pop("size_thresholds", POCKET_SIZE_THRESHOLDS)
        super().__init__(
            root=root,
            precomputed=precomputed,
            additional_metadata=meta,
            size_thresholds=size_thresholds,
            **kwargs,
        )

    def _resolve_graph_dir(self) -> Path:
        if self.graph_path is not None:
            return self.graph_path
        # get_pdbs=False: DB v3.1.0 graphs already carry xyz_P/xyz_centroid coordinates,
        # avoiding unnecessary multi-GB raw CIF/PDB downloads.
        src_ds = RNADataset(
            debug=self.debug,
            in_memory=False,
            redundancy="all",
            version=self.version,
            get_pdbs=False,
        )
        return Path(src_ds.dataset_path)

    def _init_ligand_encoder(self, precompute: bool = False) -> LigandEncoder:
        cache_path = Path(self.root) / f"ligands_{self.ligand_encoding}.pt"
        enc = LigandEncoder(encoding=self.ligand_encoding, cache_path=cache_path)
        if precompute and self.pocket_records:
            all_sm = set()
            for rec in self.pocket_records.values():
                all_sm.update(rec.get("actives", []))
                all_sm.update(rec.get("pdb_decoys", []))
                all_sm.update(rec.get("matched_decoys", []))
            enc.precompute(sorted(all_sm), save=True)
        self.ligand_encoder = enc
        return enc

    def _rna_name(self, idx: int) -> str:
        """Map dataset integer index to pocket name (``dataset.all_rnas`` is a ``bidict``)."""
        if hasattr(self.dataset.all_rnas, "inverse"):
            return self.dataset.all_rnas.inverse[idx]
        return list(self.dataset.all_rnas)[idx]

    def process(self) -> RNADataset:
        graph_dir = self._resolve_graph_dir()
        merged_graphs, pocket_records, _, drop_log = build_vs_dataset(
            graph_dir=graph_dir,
            output_dataset_dir=self.dataset_path,
            molecule_dir=Path(self.root) / "molecules",
            size_thresholds=self.size_thresholds,
        )
        self.pocket_records = pocket_records
        self.drop_log = drop_log

        self._init_ligand_encoder(precompute=True)

        if self.in_memory:
            dataset = RNADataset(rnas=merged_graphs, get_pdbs=False)
        else:
            dataset = RNADataset(
                dataset_path=self.dataset_path,
                rna_id_subset=[g.name for g in merged_graphs],
                in_memory=False,
                get_pdbs=False,
            )
        dataset.add_representation(InPocketRepresentation())
        return dataset

    def post_process(self):
        records_path = Path(self.root) / "screening_sets.json"
        records_path.parent.mkdir(parents=True, exist_ok=True)
        records_path.write_text(json.dumps(self.pocket_records, indent=1))

    def get_task_vars(self) -> FeaturesComputer:
        if self.include_in_pocket_feature:
            return FeaturesComputer(
                nt_features=[self.input_var, "in_pocket"],
                custom_encoders={"in_pocket": BoolEncoder()},
            )
        return FeaturesComputer(nt_features=self.input_var)

    @property
    def default_splitter(self):
        ordered_names = sorted(self.pocket_records.keys())
        train_names = [k for k in ordered_names if self.pocket_records[k].get("split") == "train"]
        val_names = [k for k in ordered_names if self.pocket_records[k].get("split") == "val"]
        test_names = [k for k in ordered_names if self.pocket_records[k].get("split") == "test"]
        return NameSplitter(train_names=train_names, val_names=val_names, test_names=test_names)

    def load(self):
        dataset, metadata, splits = super().load()
        self.dataset.add_representation(InPocketRepresentation())
        records_path = Path(self.root) / "screening_sets.json"
        if records_path.is_file():
            self.pocket_records = json.loads(records_path.read_text())
        enc = self._init_ligand_encoder(precompute=False)
        # Keep metadata consistent when reloading an existing root with different runtime options
        self.metadata["ligand_encoding"] = self.ligand_encoding
        self.metadata["ligand_feature_dim"] = enc.feature_dim
        self.metadata["ligand_num_edge_types"] = enc.num_edge_types
        if len(self.dataset) > 0:
            first_feats = self.dataset.features_computer(self.dataset[0])["nt_features"]
            self.metadata["num_node_features"] = int(next(iter(first_feats.values())).shape[0])
        return self.dataset, self.metadata, splits

    def write(self):
        records_path = Path(self.root) / "screening_sets.json"
        if self.pocket_records and not records_path.is_file():
            records_path.write_text(json.dumps(self.pocket_records, indent=1))
        super().write()

    def to_csv(self, path: os.PathLike | str):
        """Export one summary row per curated binding pocket."""
        rows = []
        train_set, val_set, test_set = set(self.train_ind), set(self.val_ind), set(self.test_ind)
        for i in range(len(self.dataset)):
            pname = self._rna_name(i)
            split = "train" if i in train_set else ("val" if i in val_set else "test")
            rec = self.pocket_records.get(pname, {})
            rows.append(
                {
                    "pocket_name": pname,
                    "pdbid": rec.get("pdbid"),
                    "molecule": rec.get("molecule"),
                    "molecule_cluster": rec.get("molecule_cluster"),
                    "split": split,
                    "n_actives": len(rec.get("actives", [])),
                    "n_pdb_decoys": len(rec.get("pdb_decoys", [])),
                    "n_matched_decoys": len(rec.get("matched_decoys", [])),
                    "primary_ligand_code": rec.get("primary_ligand_code"),
                    "pocket_protein_frac": rec.get("pocket_protein_frac"),
                    "robin_target": rec.get("robin_target"),
                    "all_unseen_actives": rec.get("all_unseen_actives"),
                }
            )
        pd.DataFrame(rows).to_csv(path, index=False)

    def describe(self) -> dict:
        """Compute and return clean virtual-screening dataset metadata."""
        if "num_node_features" in self.metadata and "dataset_size" in self.metadata:
            return {
                k: self.metadata[k]
                for k in (
                    "num_node_features",
                    "num_classes",
                    "ligand_encoding",
                    "ligand_feature_dim",
                    "ligand_num_edge_types",
                    "dataset_size",
                    "num_clusters",
                    "num_unique_actives",
                    "robin_targets_present",
                )
                if k in self.metadata
            }

        first_item = self.dataset[0]
        first_feats = self.dataset.features_computer(first_item)["nt_features"]
        num_node_features = int(next(iter(first_feats.values())).shape[0])
        if self.ligand_encoder is None:
            self._init_ligand_encoder(precompute=False)

        clusters = {rec["molecule_cluster"] for rec in self.pocket_records.values()}
        actives = {sm for rec in self.pocket_records.values() for sm in rec["actives"]}
        robin_present = sorted(
            {rec["robin_target"] for rec in self.pocket_records.values() if rec.get("robin_target") is not None}
        )
        return {
            "num_node_features": num_node_features,
            "num_classes": 2,
            "ligand_encoding": self.ligand_encoding,
            "ligand_feature_dim": self.ligand_encoder.feature_dim,
            "ligand_num_edge_types": self.ligand_encoder.num_edge_types,
            "dataset_size": len(self.dataset),
            "num_clusters": len(clusters),
            "num_unique_actives": len(actives),
            "robin_targets_present": robin_present,
        }

    def set_datasets(self, recompute: bool = True, eval_decoy_mode: str = "pdb_selectivity"):
        super().set_datasets(recompute=recompute)
        if self.ligand_encoder is None:
            self._init_ligand_encoder(precompute=False)

        train_rep = TrainLigandRepresentation(
            pocket_records=self.pocket_records,
            ligand_encoder=self.ligand_encoder,
            negative_mode=self.train_negative_mode,
            deterministic=False,
        )
        val_rep = TrainLigandRepresentation(
            pocket_records=self.pocket_records,
            ligand_encoder=self.ligand_encoder,
            negative_mode=self.train_negative_mode,
            deterministic=True,
            seed=DEFAULT_SEED,
        )
        test_rep = EvalLigandRepresentation(
            pocket_records=self.pocket_records,
            ligand_encoder=self.ligand_encoder,
            decoy_mode=eval_decoy_mode,
        )
        self.train_dataset.add_representation(train_rep)
        self.val_dataset.add_representation(val_rep)
        self.test_dataset.add_representation(test_rep)
        return self.train_dataset, self.val_dataset, self.test_dataset

    def set_loaders(self, recompute: bool = True, **dataloader_kwargs):
        self.set_datasets(recompute=recompute)
        self._validate_cached_loaders(dataloader_kwargs)
        train_kwargs = dict(dataloader_kwargs)
        if "collate_fn" not in train_kwargs:
            train_kwargs["collate_fn"] = Collater(self.train_dataset)
        self.train_dataloader = DataLoader(dataset=self.train_dataset, **train_kwargs)

        val_kwargs = dict(train_kwargs)
        val_kwargs["shuffle"] = False
        val_kwargs["drop_last"] = False
        val_kwargs["collate_fn"] = Collater(self.val_dataset)
        self.val_dataloader = DataLoader(dataset=self.val_dataset, **val_kwargs)

        test_kwargs = dict(train_kwargs)
        test_kwargs["shuffle"] = False
        test_kwargs["drop_last"] = False
        test_kwargs["batch_size"] = 1
        test_kwargs["collate_fn"] = Collater(self.test_dataset)
        self.test_dataloader = DataLoader(dataset=self.test_dataset, **test_kwargs)

    def _make_pocket_loader(self, indices: Sequence[int]) -> DataLoader:
        ds = self.dataset.subset(list(indices))
        return DataLoader(dataset=ds, batch_size=1, shuffle=False, collate_fn=Collater(ds))

    @staticmethod
    def _score_pocket_against_smiles(
        model,
        pocket_batch: dict,
        smiles_list: Sequence[str],
        ligand_encoder: LigandEncoder,
        batch_size: int = 512,
    ) -> np.ndarray:
        """Score a single pocket against an arbitrarily large list of SMILES in chunks."""
        chunks = []
        use_cached_emb = hasattr(model, "encode_pocket") and hasattr(model, "score_with_pocket_emb")
        with torch.no_grad():
            pocket_emb = model.encode_pocket(pocket_batch) if use_cached_emb else None
            for start in range(0, len(smiles_list), batch_size):
                lig_batch = ligand_encoder.encode_list(smiles_list[start : start + batch_size])
                if use_cached_emb:
                    out = model.score_with_pocket_emb(pocket_emb, lig_batch)
                else:
                    out = model.predict_ligands(pocket_batch, lig_batch)
                if isinstance(out, torch.Tensor):
                    out = out.detach().cpu().reshape(-1).numpy()
                else:
                    out = np.asarray(out, dtype=np.float64).reshape(-1)
                chunks.append(out)
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float64)

    def _evaluate_regime(
        self,
        model,
        pocket_batches: list[tuple[str, dict]],
        decoy_mode: str,
        include_rognan: bool = True,
        max_rognan_shifts: int = 3,
        ligand_batch_size: int = 512,
    ) -> dict[str, float]:
        eligible = []
        for pname, pbatch in pocket_batches:
            rec = self.pocket_records[pname]
            actives = rec["actives"]
            decoys = rec["pdb_decoys"] if decoy_mode == "pdb_selectivity" else rec["matched_decoys"]
            if len(actives) == 0 or len(decoys) == 0:
                continue
            eligible.append((pname, pbatch, actives, decoys, rec))

        if not eligible:
            return {}

        per_pocket, seen_aurocs, unseen_aurocs = [], [], []
        for pname, pbatch, actives, decoys, rec in eligible:
            smiles = list(actives) + list(decoys)
            labels = np.array([1] * len(actives) + [0] * len(decoys), dtype=np.int64)
            scores = self._score_pocket_against_smiles(
                model, pbatch, smiles, self.ligand_encoder, batch_size=ligand_batch_size
            )
            m = compute_vs_metrics(scores, labels)
            if m:
                per_pocket.append(m)
                if rec.get("all_unseen_actives"):
                    unseen_aurocs.append(m["auroc"])
                else:
                    seen_aurocs.append(m["auroc"])

        summary = _mean_metric_dicts(per_pocket)
        summary["n_pockets"] = float(len(per_pocket))
        if seen_aurocs:
            summary["auroc_seen_ligand"] = float(np.mean(seen_aurocs))
        if unseen_aurocs:
            summary["auroc_unseen_ligand"] = float(np.mean(unseen_aurocs))

        if include_rognan and len(eligible) >= 2 and "auroc" in summary:
            # Rognan control: swap each pocket with non-homologous pockets binding disjoint actives.
            # A structure-aware model drops sharply (delta_auroc > 0); a ligand-only shortcut stays flat.
            rognan_aurocs = []
            for i, (_, _, actives, decoys, rec_i) in enumerate(eligible):
                act_i = set(actives)
                cl_i = rec_i["molecule_cluster"]
                # Prefer swap partners from a different molecule cluster with disjoint actives
                cands = [
                    j
                    for j, (_, _, act_j, _, rec_j) in enumerate(eligible)
                    if j != i and rec_j["molecule_cluster"] != cl_i and act_i.isdisjoint(act_j)
                ]
                if not cands:
                    cands = [j for j, (_, _, _, _, rec_j) in enumerate(eligible) if j != i and rec_j["molecule_cluster"] != cl_i]
                if not cands:
                    cands = [j for j in range(len(eligible)) if j != i]
                n_swaps = min(max_rognan_shifts, len(cands))
                start = i % len(cands)
                partners = [cands[(start + k) % len(cands)] for k in range(n_swaps)]

                smiles = list(actives) + list(decoys)
                labels = np.array([1] * len(actives) + [0] * len(decoys), dtype=np.int64)
                for j in partners:
                    _, swapped_pbatch, _, _, _ = eligible[j]
                    scores = self._score_pocket_against_smiles(
                        model, swapped_pbatch, smiles, self.ligand_encoder, batch_size=ligand_batch_size
                    )
                    m_swap = compute_vs_metrics(scores, labels)
                    if "auroc" in m_swap:
                        rognan_aurocs.append(m_swap["auroc"])
            if rognan_aurocs:
                summary["rognan_auroc"] = float(np.mean(rognan_aurocs))
                summary["delta_auroc"] = summary["auroc"] - summary["rognan_auroc"]
        return summary

    def _evaluate_cross_pocket(
        self,
        model,
        pocket_batches: list[tuple[str, dict]],
        ligand_batch_size: int = 512,
    ) -> dict[str, float]:
        """N x N selectivity over unique primary actives (any pocket-blind model scores 0.5000)."""
        seen_primary = {}
        unique_items = []
        for pname, pbatch in pocket_batches:
            primary = self.pocket_records[pname]["primary_active"]
            if primary not in seen_primary:
                seen_primary[primary] = pname
                unique_items.append((pname, pbatch, primary))
        if len(unique_items) < 2:
            return {}

        pool_smiles = [x[2] for x in unique_items]
        per_pocket = []
        for idx, (pname, pbatch, _) in enumerate(unique_items):
            scores = self._score_pocket_against_smiles(
                model, pbatch, pool_smiles, self.ligand_encoder, batch_size=ligand_batch_size
            )
            labels = np.zeros(len(pool_smiles), dtype=np.int64)
            labels[idx] = 1
            m = compute_vs_metrics(scores, labels)
            if m:
                per_pocket.append(m)
        summary = _mean_metric_dicts(per_pocket)
        summary["n_pockets"] = float(len(per_pocket))
        return summary

    def _evaluate_robin(
        self,
        model,
        pocket_batches: list[tuple[str, dict]],
        include_rognan: bool = True,
        robin_batch_size: int = 512,
        max_compounds: Optional[int] = None,
    ) -> dict[str, float]:
        """Zero-shot experimental HTS screening on held-out ROBIN riboswitch targets."""
        by_target: dict[str, list[tuple[str, dict]]] = collections.defaultdict(list)
        for pname, pbatch in pocket_batches:
            rt = self.pocket_records[pname].get("robin_target")
            if rt is not None:
                by_target[rt].append((pname, pbatch))
        if not by_target:
            return {}

        def _robin_rank(item):
            pname, _ = item
            rec = self.pocket_records[pname]
            try:
                res = float(rec.get("resolution_high"))
            except (TypeError, ValueError):
                res = float("inf")
            return (-len(rec.get("actives", [])), res, pname)

        # Deduplicate homodimer targets (e.g. 3fu2/5btp with two symmetric chains) to 1 canonical
        # pocket per ROBIN target so each experimental assay contributes equal weight.
        robin_pockets = [(rt, *min(items, key=_robin_rank)) for rt, items in sorted(by_target.items())]

        robin_data = load_robin_hts()
        all_smiles = robin_data["smiles"]
        n_total = len(all_smiles)

        per_target = []
        rng = np.random.default_rng(DEFAULT_SEED)
        target_libraries = []
        for rt, pname, pbatch in robin_pockets:
            spec = robin_data["targets"].get(rt)
            if spec is None:
                continue
            hit_set = set(spec["hit_indices"])
            if max_compounds is not None and max_compounds < n_total:
                inactives = [i for i in range(n_total) if i not in hit_set]
                n_inact = max(1, max_compounds - len(hit_set))
                chosen_inact = sorted(rng.choice(inactives, size=min(n_inact, len(inactives)), replace=False).tolist())
                indices = sorted(hit_set) + chosen_inact
            else:
                indices = list(range(n_total))
            smiles = [all_smiles[i] for i in indices]
            labels = np.array([1 if i in hit_set else 0 for i in indices], dtype=np.int64)
            target_libraries.append((rt, pname, pbatch, smiles, labels))

        target_scores = []
        for rt, pname, pbatch, smiles, labels in target_libraries:
            scores = self._score_pocket_against_smiles(
                model, pbatch, smiles, self.ligand_encoder, batch_size=robin_batch_size
            )
            target_scores.append(scores)
            m = compute_vs_metrics(scores, labels)
            if m:
                per_target.append(m)

        summary = _mean_metric_dicts(per_target)
        summary["n_targets"] = float(len(per_target))

        if include_rognan and len(target_libraries) >= 2 and "auroc" in summary:
            shared_library = max_compounds is None or max_compounds >= n_total
            rognan_aurocs, rognan_ef5s = [], []
            for s in range(1, len(target_libraries)):
                for i, (_, _, _, smiles, labels) in enumerate(target_libraries):
                    swap_idx = (i + s) % len(target_libraries)
                    if shared_library:
                        # All targets screened the exact same full all_smiles list in identical order
                        scores = target_scores[swap_idx]
                    else:
                        _, _, swapped_pbatch, _, _ = target_libraries[swap_idx]
                        scores = self._score_pocket_against_smiles(
                            model, swapped_pbatch, smiles, self.ligand_encoder, batch_size=robin_batch_size
                        )
                    m_swap = compute_vs_metrics(scores, labels)
                    if "auroc" in m_swap:
                        rognan_aurocs.append(m_swap["auroc"])
                    if "ef_5" in m_swap:
                        rognan_ef5s.append(m_swap["ef_5"])
            if rognan_aurocs:
                summary["rognan_auroc"] = float(np.mean(rognan_aurocs))
                summary["delta_auroc"] = summary["auroc"] - summary["rognan_auroc"]
            if rognan_ef5s and "ef_5" in summary:
                summary["rognan_ef_5"] = float(np.mean(rognan_ef5s))
                summary["delta_ef_5"] = summary["ef_5"] - summary["rognan_ef_5"]
        return summary

    def evaluate(
        self,
        model,
        split: str = "test",
        regimes: Sequence[str] = ("pdb_selectivity", "cross_pocket", "matched_decoys", "robin"),
        include_rognan: bool = True,
        ligand_batch_size: int = 512,
        robin_max_compounds: Optional[int] = None,
    ) -> dict[str, float]:
        """Run multi-regime virtual screening evaluation with Rognan pocket-swap controls.

        Returns a flat ``{regime/metric: float}`` dict (e.g. ``"pdb_selectivity/auroc"``,
        ``"pdb_selectivity/delta_auroc"``, ``"cross_pocket/auroc"``, ``"matched_decoys/ef_5"``,
        ``"robin/ef_5"``).
        """
        if self.ligand_encoder is None:
            self._init_ligand_encoder(precompute=False)

        indices = {"train": self.train_ind, "val": self.val_ind, "test": self.test_ind}[split]
        loader = self._make_pocket_loader(indices)
        pocket_names = [self._rna_name(i) for i in indices]
        pocket_batches = [(pname, batch) for pname, batch in zip(pocket_names, loader)]

        was_training = getattr(model, "training", False)
        if hasattr(model, "eval"):
            model.eval()

        results: dict[str, float] = {}
        try:
            for regime in regimes:
                if regime in {"pdb_selectivity", "matched_decoys"}:
                    sub = self._evaluate_regime(
                        model,
                        pocket_batches,
                        decoy_mode=regime,
                        include_rognan=include_rognan,
                        ligand_batch_size=ligand_batch_size,
                    )
                elif regime == "cross_pocket":
                    sub = self._evaluate_cross_pocket(model, pocket_batches, ligand_batch_size=ligand_batch_size)
                elif regime == "robin":
                    sub = self._evaluate_robin(
                        model,
                        pocket_batches,
                        include_rognan=include_rognan,
                        robin_batch_size=ligand_batch_size,
                        max_compounds=robin_max_compounds,
                    )
                else:
                    raise ValueError(f"Unknown VS evaluation regime '{regime}'")
                for k, v in sub.items():
                    results[f"{regime}/{k}"] = v
        finally:
            if was_training and hasattr(model, "train"):
                model.train()

        return results

    def pocket_blind_baselines(self, split: str = "test") -> dict[str, dict[str, float]]:
        """Compute trivial pocket-blind shortcuts (train frequency, 1-NN Tanimoto, MolWt)."""
        train_names = [self._rna_name(i) for i in self.train_ind]
        eval_names = [self._rna_name(i) for i in {"train": self.train_ind, "val": self.val_ind, "test": self.test_ind}[split]]

        act_freq = collections.Counter(sm for n in train_names for sm in self.pocket_records[n]["actives"])
        mgen = GetMorganGenerator(radius=2, fpSize=1024)
        fp_cache: dict[str, object] = {}
        mw_cache: dict[str, float] = {}

        def _get_fp_mw(sm: str):
            if sm not in fp_cache:
                mol = Chem.MolFromSmiles(sm)
                fp_cache[sm] = mgen.GetFingerprint(mol) if mol is not None else None
                mw_cache[sm] = float(Descriptors.MolWt(mol)) if mol is not None else 0.0
            return fp_cache[sm], mw_cache[sm]

        train_fps = [_get_fp_mw(sm)[0] for sm in sorted(act_freq.keys())]
        train_fps = [fp for fp in train_fps if fp is not None]

        def _score_fn(kind: str, smiles_list: Sequence[str]) -> np.ndarray:
            if kind == "ligand_freq":
                return np.array([float(act_freq.get(sm, 0)) for sm in smiles_list], dtype=np.float64)
            if kind == "mol_wt":
                return np.array([_get_fp_mw(sm)[1] for sm in smiles_list], dtype=np.float64)
            out = []
            for sm in smiles_list:
                fp, _ = _get_fp_mw(sm)
                if fp is None or not train_fps:
                    out.append(0.0)
                else:
                    out.append(float(max(DataStructs.BulkTanimotoSimilarity(fp, train_fps))))
            return np.array(out, dtype=np.float64)

        summary: dict[str, dict[str, float]] = {}
        for kind in ("ligand_freq", "train_1nn", "mol_wt"):
            summary[kind] = {}
            for regime, dec_key in (("pdb_selectivity", "pdb_decoys"), ("matched_decoys", "matched_decoys")):
                aurocs = []
                for pname in eval_names:
                    rec = self.pocket_records[pname]
                    acts, decs = rec["actives"], rec[dec_key]
                    if not acts or not decs:
                        continue
                    sm = list(acts) + list(decs)
                    y = np.array([1] * len(acts) + [0] * len(decs), dtype=np.int64)
                    aurocs.append(float(metrics.roc_auc_score(y, _score_fn(kind, sm))))
                if aurocs:
                    summary[kind][f"{regime}/auroc"] = float(np.mean(aurocs))

            uniq = list(dict.fromkeys(self.pocket_records[p]["primary_active"] for p in eval_names))
            if len(uniq) >= 2:
                s = _score_fn(kind, uniq)
                aurocs = [
                    float(metrics.roc_auc_score(np.eye(len(uniq), dtype=np.int64)[i], s))
                    for i in range(len(uniq))
                ]
                summary[kind]["cross_pocket/auroc"] = float(np.mean(aurocs))

        return summary
