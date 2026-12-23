"""Ligand encoding, property-matched decoy generation, and RNA_VS ligand representations.

Supports both fixed-length molecular fingerprints (``"morgan"``, ``"maccs"``) and
PyTorch Geometric 2D molecular graphs (``"graph"``), with no DGL or OpenBabel
dependencies and no pickled RDKit enum tables.
"""

from __future__ import annotations

import gzip
import json
import os
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from rnaglib.transforms import Representation

DATA_DIR = Path(__file__).parent / "data"

# Explicit, pickle-free atom and bond vocabularies for 2D PyG molecular graphs.
ATOM_NUMS = (6, 7, 8, 9, 15, 16, 17, 35, 53)  # C, N, O, F, P, S, Cl, Br, I (+ "other")
FORMAL_CHARGES = (-2, -1, 0, 1, 2)  # (+ "other")
TOTAL_HS = (0, 1, 2, 3, 4)  # clipped at 4
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)  # (+ "other")
CHIRAL_TAGS = (
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
)  # (+ "other")
BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)

ATOM_FEATURE_DIM = (
    (len(ATOM_NUMS) + 1)
    + (len(FORMAL_CHARGES) + 1)
    + len(TOTAL_HS)
    + (len(HYBRIDIZATIONS) + 1)
    + 1  # is_aromatic
    + 1  # is_in_ring
    + (len(CHIRAL_TAGS) + 1)
)  # 10 + 6 + 5 + 6 + 1 + 1 + 4 = 33
NUM_BOND_TYPES = len(BOND_TYPES)  # 4
_ATOM_NUM_TO_IDX = {v: i for i, v in enumerate(ATOM_NUMS)}
_CHARGE_TO_IDX = {v: i for i, v in enumerate(FORMAL_CHARGES)}
_HYB_TO_IDX = {v: i for i, v in enumerate(HYBRIDIZATIONS)}
_CHIRAL_TO_IDX = {v: i for i, v in enumerate(CHIRAL_TAGS)}
_BOND_TO_IDX = {b: i for i, b in enumerate(BOND_TYPES)}


def canonicalize_smiles(smiles: Optional[str]) -> Optional[str]:
    """Return RDKit canonical SMILES, or ``None`` if invalid/unparseable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def mol_to_pyg(mol: Chem.Mol):
    """Convert an RDKit ``Mol`` to a PyTorch Geometric ``Data`` object.

    Node features (``x``, shape ``[N, 33]``): one-hot atomic number (with dedicated
    "other" bucket), formal charge, total H count, hybridization, aromaticity,
    ring membership, and chiral tag.
    Edges (``edge_index``, ``edge_attr``): bidirectional bonds typed in ``0..3``.
    """
    from torch_geometric.data import Data

    atoms = list(mol.GetAtoms())
    if atoms:
        atom_idx = torch.tensor([_ATOM_NUM_TO_IDX.get(a.GetAtomicNum(), len(ATOM_NUMS)) for a in atoms], dtype=torch.long)
        chg_idx = torch.tensor([_CHARGE_TO_IDX.get(a.GetFormalCharge(), len(FORMAL_CHARGES)) for a in atoms], dtype=torch.long)
        hs_idx = torch.tensor([max(0, min(a.GetTotalNumHs(), len(TOTAL_HS) - 1)) for a in atoms], dtype=torch.long)
        hyb_idx = torch.tensor([_HYB_TO_IDX.get(a.GetHybridization(), len(HYBRIDIZATIONS)) for a in atoms], dtype=torch.long)
        chi_idx = torch.tensor([_CHIRAL_TO_IDX.get(a.GetChiralTag(), len(CHIRAL_TAGS)) for a in atoms], dtype=torch.long)
        flags = torch.tensor(
            [[1.0 if a.GetIsAromatic() else 0.0, 1.0 if a.IsInRing() else 0.0] for a in atoms],
            dtype=torch.float32,
        )
        x = torch.cat(
            [
                F.one_hot(atom_idx, num_classes=len(ATOM_NUMS) + 1).float(),
                F.one_hot(chg_idx, num_classes=len(FORMAL_CHARGES) + 1).float(),
                F.one_hot(hs_idx, num_classes=len(TOTAL_HS)).float(),
                F.one_hot(hyb_idx, num_classes=len(HYBRIDIZATIONS) + 1).float(),
                flags,
                F.one_hot(chi_idx, num_classes=len(CHIRAL_TAGS) + 1).float(),
            ],
            dim=1,
        )
    else:
        x = torch.empty((0, ATOM_FEATURE_DIM), dtype=torch.float32)

    src, dst, etypes = [], [], []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        btype = _BOND_TO_IDX.get(bond.GetBondType(), 0)
        src.extend((u, v))
        dst.extend((v, u))
        etypes.extend((btype, btype))

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(etypes, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0,), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


class MolFingerprintEncoder:
    """Fixed-length RDKit molecular fingerprint encoder (``"morgan"`` or ``"maccs"``)."""

    def __init__(self, fp_type: str = "morgan", radius: int = 2, n_bits: int = 1024):
        fp_type = fp_type.lower()
        if fp_type not in {"morgan", "maccs"}:
            raise ValueError(f"Unsupported fp_type '{fp_type}'; choose 'morgan' or 'maccs'")
        self.fp_type = fp_type
        self.radius = radius
        self.n_bits = n_bits if fp_type == "morgan" else 166
        self._morgan_gen_cache = None

    @property
    def _morgan_gen(self):
        # Lazy instantiation + __getstate__ stripping keeps the encoder picklable
        # (RDKit's Boost.Python FingerprintGenerator64 cannot be pickled under spawn DataLoaders).
        if self.fp_type != "morgan":
            return None
        if self._morgan_gen_cache is None:
            self._morgan_gen_cache = GetMorganGenerator(radius=self.radius, fpSize=self.n_bits)
        return self._morgan_gen_cache

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_morgan_gen_cache"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._morgan_gen_cache = None

    @property
    def feature_dim(self) -> int:
        return self.n_bits

    def encode_mol(self, mol: Optional[Chem.Mol]) -> torch.Tensor:
        if mol is None:
            return torch.zeros(self.n_bits, dtype=torch.float32)
        if self.fp_type == "morgan":
            arr = self._morgan_gen.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)
            return torch.from_numpy(arr.copy())
        fp = MACCSkeys.GenMACCSKeys(mol)
        # Bit 0 of RDKit MACCS keys is always unused (167 -> 166 active bits).
        arr = np.zeros(167, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return torch.from_numpy(arr[1:].astype(np.float32))

    def encode_smiles(self, smiles: str) -> torch.Tensor:
        return self.encode_mol(Chem.MolFromSmiles(smiles))

    def collate(self, items: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.stack(list(items), dim=0)


class MolGraphEncoder:
    """2D PyTorch Geometric molecular graph encoder (pure RDKit -> PyG)."""

    @property
    def feature_dim(self) -> int:
        return ATOM_FEATURE_DIM

    @property
    def num_edge_types(self) -> int:
        return NUM_BOND_TYPES

    def encode_mol(self, mol: Optional[Chem.Mol]):
        from torch_geometric.data import Data

        if mol is None:
            return Data(
                x=torch.empty((0, ATOM_FEATURE_DIM), dtype=torch.float32),
                edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_attr=torch.empty((0,), dtype=torch.long),
            )
        return mol_to_pyg(mol)

    def encode_smiles(self, smiles: str):
        return self.encode_mol(Chem.MolFromSmiles(smiles))

    def collate(self, items: Sequence):
        from torch_geometric.data import Batch

        return Batch.from_data_list(list(items))


class LigandEncoder:
    """Unified, optionally disk-cached ligand encoder supporting fingerprints and 2D PyG graphs.

    :param encoding: ``"morgan"`` (1024-bit ECFP4), ``"maccs"`` (166-bit MACCS keys),
        or ``"graph"`` (PyG 2D molecular graph with 33-dim atom features and 4 bond types).
    :param cache_path: optional ``.pt`` file holding a ``{smiles: encoded}`` cache.
    """

    VALID_ENCODINGS = ("morgan", "maccs", "graph")

    def __init__(
        self,
        encoding: str = "morgan",
        cache_path: Optional[os.PathLike | str] = None,
        radius: int = 2,
        n_bits: int = 1024,
    ):
        encoding = encoding.lower()
        if encoding not in self.VALID_ENCODINGS:
            raise ValueError(f"Unsupported ligand encoding '{encoding}'; expected one of {self.VALID_ENCODINGS}")
        self.encoding = encoding
        self.cache_path = Path(cache_path) if cache_path is not None else None
        if encoding == "graph":
            self._backend = MolGraphEncoder()
        else:
            self._backend = MolFingerprintEncoder(fp_type=encoding, radius=radius, n_bits=n_bits)
        self.cache: dict = {}
        if self.cache_path is not None and self.cache_path.is_file():
            self.cache = torch.load(self.cache_path, weights_only=False)

    @property
    def feature_dim(self) -> int:
        return self._backend.feature_dim

    @property
    def num_edge_types(self) -> int:
        return getattr(self._backend, "num_edge_types", 0)

    def encode_one(self, smiles: str):
        if smiles in self.cache:
            return self.cache[smiles]
        encoded = self._backend.encode_smiles(smiles)
        self.cache[smiles] = encoded
        return encoded

    def encode_list(self, smiles_list: Sequence[str]):
        return self.collate([self.encode_one(sm) for sm in smiles_list])

    def collate(self, items: Sequence):
        return self._backend.collate(items)

    def precompute(self, smiles_iterable: Iterable[str], save: bool = True) -> dict:
        for sm in smiles_iterable:
            if sm not in self.cache:
                self.cache[sm] = self._backend.encode_smiles(sm)
        if save and self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.cache, self.cache_path)
        return self.cache


def _physchem_vector(mol: Chem.Mol) -> np.ndarray:
    """Standard 6D DUD-E-style physicochemical descriptor vector."""
    return np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            float(Chem.GetFormalCharge(mol)),
        ],
        dtype=np.float64,
    )


def load_robin_hts(path: Optional[os.PathLike | str] = None) -> dict:
    """Load the bundled compact ROBIN experimental HTS dataset (``robin_hts.json.gz``)."""
    path = Path(path) if path is not None else DATA_DIR / "robin_hts.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


def load_matched_decoy_pool(path: Optional[os.PathLike | str] = None) -> dict:
    """Load the bundled compact ChEMBL property-matched decoy pool (``chembl_matched_decoys.json.gz``).

    Generated reproducibly via ``data/build_chembl_decoy_pool.py`` against the public
    ChEMBL REST API, filtered to Morgan Tanimoto < 0.40 from PDB actives and disjoint
    from ROBIN HTS compounds.
    """
    path = Path(path) if path is not None else DATA_DIR / "chembl_matched_decoys.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


class MatchedDecoyBuilder:
    """Pure-RDKit property-matched decoy selector (DUD-E / DecoyFinder style).

    Draws decoys from a clean background library (by default the bundled ChEMBL
    property-matched decoy pool built with ``data/build_chembl_decoy_pool.py``,
    spanning polar and drug-like chemical space and disjoint from ROBIN). Selected
    decoys match the active(s) in standardized
    ``[MW, LogP, HBA, HBD, RotB, FormalCharge]`` space while staying topologically
    dissimilar (Morgan Tanimoto < ``max_tanimoto``).
    """

    def __init__(
        self,
        background_smiles: Optional[Sequence[str]] = None,
        max_tanimoto: float = 0.40,
        radius: int = 2,
        n_bits: int = 1024,
    ):
        if background_smiles is None:
            background_smiles = load_matched_decoy_pool()["smiles"]
        self.max_tanimoto = max_tanimoto
        self.radius = radius
        self.n_bits = n_bits
        mgen = GetMorganGenerator(radius=radius, fpSize=n_bits)

        valid_smiles, props, fps = [], [], []
        seen: set[str] = set()
        for sm in background_smiles:
            mol = Chem.MolFromSmiles(sm)
            if mol is None:
                continue
            can = Chem.MolToSmiles(mol, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            valid_smiles.append(can)
            props.append(_physchem_vector(mol))
            fps.append(mgen.GetFingerprint(mol))

        self.pool_smiles: list[str] = valid_smiles
        self.pool_fps = fps
        self.pool_raw_props = np.stack(props, axis=0) if props else np.zeros((0, 6))
        self.mean = self.pool_raw_props.mean(axis=0) if len(props) else np.zeros(6)
        self.std = self.pool_raw_props.std(axis=0) + 1e-8 if len(props) else np.ones(6)
        self.pool_norm_props = (self.pool_raw_props - self.mean) / self.std

    def select(
        self,
        active_smiles: Sequence[str],
        n_per_active: int = 50,
        min_decoys: int = 50,
        max_decoys: int = 200,
        excluded_smiles: Optional[set[str]] = None,
    ) -> list[str]:
        """Select property-matched, topologically dissimilar decoys for ``active_smiles``."""
        if not self.pool_smiles:
            return []
        mgen = GetMorganGenerator(radius=self.radius, fpSize=self.n_bits)
        act_props, act_fps = [], []
        excluded: set[str] = set()
        for sm in active_smiles:
            mol = Chem.MolFromSmiles(sm)
            if mol is None:
                continue
            excluded.add(Chem.MolToSmiles(mol, canonical=True))
            act_props.append((_physchem_vector(mol) - self.mean) / self.std)
            act_fps.append(mgen.GetFingerprint(mol))
        if not act_fps:
            return []

        if excluded_smiles:
            for sm in excluded_smiles:
                mol = Chem.MolFromSmiles(sm)
                excluded.add(Chem.MolToSmiles(mol, canonical=True) if mol is not None else sm)

        valid = np.array([sm not in excluded for sm in self.pool_smiles], dtype=bool)
        for fp in act_fps:
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, self.pool_fps), dtype=np.float64)
            valid &= sims < self.max_tanimoto

        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            return []

        act_mat = np.stack(act_props, axis=0)
        dists = np.linalg.norm(self.pool_norm_props[valid_idx, None, :] - act_mat[None, :, :], axis=-1).min(axis=1)
        n_target = min(len(valid_idx), max(min_decoys, min(max_decoys, n_per_active * len(act_fps))))
        chosen = valid_idx[np.argsort(dists)[:n_target]]
        return [self.pool_smiles[int(i)] for i in chosen]


class TrainLigandRepresentation(Representation):
    """Samples one balanced ``(ligand, active)`` pair per RNA pocket for standard BCE training.

    In ``deterministic=True`` mode (used for validation), picks a reproducible
    active/inactive choice per pocket rather than sampling randomly every call.
    """

    name = "ligand"

    def __init__(
        self,
        pocket_records: dict[str, dict],
        ligand_encoder: LigandEncoder,
        negative_mode: str = "pdb",
        deterministic: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        if negative_mode not in {"pdb", "matched", "mixed"}:
            raise ValueError(f"Unsupported negative_mode '{negative_mode}'")
        self.pocket_records = pocket_records
        self.ligand_encoder = ligand_encoder
        self.negative_mode = negative_mode
        self.deterministic = deterministic
        self.is_stochastic = not deterministic
        self.seed = seed

    def _negatives_for(self, rec: dict, rng=None) -> list[str]:
        pdb_decs = rec.get("pdb_decoys") or []
        matched_decs = rec.get("matched_decoys") or []
        if self.negative_mode == "pdb":
            return pdb_decs or matched_decs
        if self.negative_mode == "matched":
            return matched_decs or pdb_decs
        if matched_decs and pdb_decs:
            draw = rng.random() if rng is not None else random.random()
            return matched_decs if draw < 0.5 else pdb_decs
        return pdb_decs or matched_decs

    def __call__(self, rna_graph, features_dict):
        rec = self.pocket_records[rna_graph.name]
        # Deterministic per-pocket RNG on val keeps validation loss reproducible across epochs;
        # stochastic sampling on train exposes each pocket to diverse negatives over training.
        rng = random.Random(f"{self.seed}:{rna_graph.name}") if self.deterministic else random
        is_active = rng.random() > 0.5
        pool = rec["actives"] if is_active else self._negatives_for(rec, rng=rng)
        if not pool:
            raise ValueError(f"Empty {'active' if is_active else 'decoy'} ligand pool for pocket '{rna_graph.name}'")
        smiles = pool[rng.randrange(len(pool))]
        return {
            "ligand": self.ligand_encoder.encode_one(smiles),
            "active": float(is_active),
            "smiles": smiles,
        }

    def batch(self, samples):
        ligands = self.ligand_encoder.collate([s["ligand"] for s in samples])
        actives = torch.tensor([s["active"] for s in samples], dtype=torch.float32)
        smiles = [s["smiles"] for s in samples]
        return {"ligands": ligands, "actives": actives, "smiles": smiles}


class EvalLigandRepresentation(Representation):
    """Returns the full screening library (actives + decoys) for a pocket in a given regime."""

    name = "ligands"

    def __init__(
        self,
        pocket_records: dict[str, dict],
        ligand_encoder: LigandEncoder,
        decoy_mode: str = "pdb_selectivity",
    ):
        super().__init__()
        self.pocket_records = pocket_records
        self.ligand_encoder = ligand_encoder
        self.decoy_mode = decoy_mode

    def _get_actives_decoys(self, rec: dict) -> tuple[list[str], list[str]]:
        if self.decoy_mode == "pdb_selectivity":
            return rec["actives"], rec["pdb_decoys"]
        if self.decoy_mode == "matched_decoys":
            return rec["actives"], rec["matched_decoys"]
        raise ValueError(f"Unsupported decoy_mode '{self.decoy_mode}'")

    def __call__(self, rna_graph, features_dict):
        rec = self.pocket_records[rna_graph.name]
        actives, decoys = self._get_actives_decoys(rec)
        all_smiles = list(actives) + list(decoys)
        labels = [1] * len(actives) + [0] * len(decoys)
        encoded = self.ligand_encoder.encode_list(all_smiles) if all_smiles else None
        return {
            "ligands": encoded,
            "actives": labels,
            "smiles": all_smiles,
            "pocket_name": rna_graph.name,
        }

    def batch(self, samples):
        return {
            "ligands": [s["ligands"] for s in samples],
            "actives": [s["actives"] for s in samples],
            "smiles": [s["smiles"] for s in samples],
            "pocket_name": [s["pocket_name"] for s in samples],
        }
