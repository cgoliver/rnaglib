#!/usr/bin/env python3
"""Build a compact, property-matched ChEMBL decoy pool for ``RNA_VS``.

Why this script exists
----------------------
PDB RNA-binding ligands span a much broader, more polar chemical space
(aminoglycosides, riboswitch cofactors, macrocycles; high HBD, negative LogP)
than typical commercial Lipinski screening decks such as ROBIN. Drawing
``matched_decoys`` from a narrow Lipinski library leaves a ~0.70 AUROC
physicochemical shortcut on HBD/LogP alone.

This script queries the public **ChEMBL REST API**
(``https://www.ebi.ac.uk/chembl/api/data/molecule.json``, no credentials
required) around the physicochemical neighborhoods of curated PDB RNA actives,
enforces topological dissimilarity (Morgan ECFP4 Tanimoto < 0.40 to every PDB
active and zero overlap with ROBIN HTS compounds), and saves **only** the
resulting deduplicated pool of matched SMILES to
``chembl_matched_decoys.json.gz`` (~100 KB gzipped) so the git repository stays
lightweight while ``MatchedDecoyBuilder`` runs 100% offline.

Usage
-----
    python src/rnaglib/tasks/RNA_VS/data/build_chembl_decoy_pool.py
    python src/rnaglib/tasks/RNA_VS/data/build_chembl_decoy_pool.py --per-active 40 --workers 6
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

CHEMBL_MOLECULE_URL = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
DATA_DIR = Path(__file__).resolve().parent


def _physchem_6d(mol: Chem.Mol) -> np.ndarray:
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


def _uncharged_query_props(mol: Chem.Mol) -> tuple[float, float, int, int]:
    """Neutralized (MW, LogP, HBA, HBD) matching ChEMBL's freebase property filters."""
    uncharger = rdMolStandardize.Uncharger()
    try:
        parent = uncharger.uncharge(mol)
        Chem.SanitizeMol(parent)
    except Exception:
        parent = mol
    return (
        float(Descriptors.MolWt(parent)),
        float(Descriptors.MolLogP(parent)),
        int(rdMolDescriptors.CalcNumHBA(parent)),
        int(rdMolDescriptors.CalcNumHBD(parent)),
    )


def _query_chembl_window(
    session: requests.Session,
    mw: float,
    logp: float,
    hba: int,
    hbd: int,
    limit: int = 100,
    timeout: int = 30,
) -> list[str]:
    """Query ChEMBL REST API with progressive window relaxation until enough candidates arrive."""
    windows = [
        # Tight DUD-E-style property window
        {
            "molecule_properties__mw_freebase__gte": f"{max(60.0, mw - max(25.0, 0.08 * mw)):.1f}",
            "molecule_properties__mw_freebase__lte": f"{mw + max(25.0, 0.08 * mw):.1f}",
            "molecule_properties__alogp__gte": f"{logp - 1.0:.2f}",
            "molecule_properties__alogp__lte": f"{logp + 1.0:.2f}",
            "molecule_properties__hbd__gte": max(0, hbd - 1),
            "molecule_properties__hbd__lte": hbd + 1,
            "molecule_properties__hba__gte": max(0, hba - 2),
            "molecule_properties__hba__lte": hba + 2,
        },
        # Medium fallback for sparse polar/macrocyclic regions
        {
            "molecule_properties__mw_freebase__gte": f"{max(60.0, mw - max(50.0, 0.15 * mw)):.1f}",
            "molecule_properties__mw_freebase__lte": f"{mw + max(50.0, 0.15 * mw):.1f}",
            "molecule_properties__alogp__gte": f"{logp - 2.2:.2f}",
            "molecule_properties__alogp__lte": f"{logp + 2.2:.2f}",
            "molecule_properties__hbd__gte": max(0, hbd - 2),
            "molecule_properties__hbd__lte": hbd + 2,
        },
        # Broad fallback for extreme outliers (e.g. large aminoglycosides / cyclic dinucleotides)
        {
            "molecule_properties__mw_freebase__gte": f"{max(60.0, mw - max(100.0, 0.25 * mw)):.1f}",
            "molecule_properties__mw_freebase__lte": f"{mw + max(100.0, 0.25 * mw):.1f}",
            "molecule_properties__hbd__gte": max(0, hbd - 4),
            "molecule_properties__hbd__lte": hbd + 4,
        },
    ]

    found: list[str] = []
    seen: set[str] = set()
    for params in windows:
        q = dict(params)
        q["molecule_type"] = "Small molecule"
        q["limit"] = limit
        for attempt in range(3):
            try:
                resp = session.get(CHEMBL_MOLECULE_URL, params=q, timeout=timeout)
                if resp.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                for m in data.get("molecules") or []:
                    st = m.get("molecule_structures") or {}
                    sm = st.get("canonical_smiles")
                    if sm and "." not in sm and sm not in seen:
                        seen.add(sm)
                        found.append(sm)
                break
            except requests.RequestException:
                time.sleep(1.0 * (attempt + 1))
        if len(found) >= 50:
            break
    return found


def load_seed_actives(screening_sets_path: Optional[Path] = None) -> list[str]:
    """Load canonical SMILES of curated PDB RNA actives to match against."""
    if screening_sets_path is not None and screening_sets_path.is_file():
        recs = json.loads(screening_sets_path.read_text())
        raw = sorted({sm for r in recs.values() for sm in r.get("actives", [])})
    else:
        from rnaglib.tasks.RNA_VS.build_data import build_excluded_codes, load_vs_config

        ccd = json.loads((DATA_DIR / "ccd_to_smiles.json").read_text())
        excluded = build_excluded_codes(load_vs_config())
        raw = [sm for code, sm in sorted(ccd.items()) if code.upper() not in excluded]

    canon: list[str] = []
    seen: set[str] = set()
    for sm in raw:
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        c = Chem.MolToSmiles(mol, canonical=True)
        if c not in seen:
            seen.add(c)
            canon.append(c)
    return canon


def build_pool(
    output_path: Path,
    screening_sets_path: Optional[Path] = None,
    per_active: int = 40,
    max_tanimoto: float = 0.40,
    workers: int = 6,
    limit_per_window: int = 100,
) -> dict:
    RDLogger.DisableLog("rdApp.*")
    actives = load_seed_actives(screening_sets_path)
    print(f"Loaded {len(actives)} unique PDB active SMILES")

    # Exclude all PDB actives + all ROBIN compounds so matched_decoys and robin remain disjoint
    excluded_smiles = set(actives)
    robin_path = DATA_DIR / "robin_hts.json.gz"
    if robin_path.is_file():
        with gzip.open(robin_path, "rt", encoding="utf-8") as gz:
            robin_data = json.load(gz)
        for sm in robin_data.get("smiles", []):
            excluded_smiles.add(sm)
        print(f"Excluding {len(excluded_smiles)} combined PDB active + ROBIN SMILES")

    # Group actives into coarse query cells so overlapping windows are queried once
    mgen = GetMorganGenerator(radius=2, fpSize=1024)
    active_mols = [Chem.MolFromSmiles(sm) for sm in actives]
    active_fps = [mgen.GetFingerprint(m) for m in active_mols]
    active_props = np.stack([_physchem_6d(m) for m in active_mols], axis=0)

    cells: dict[tuple[int, int, int, int], tuple[float, float, int, int]] = {}
    for m in active_mols:
        mw, logp, hba, hbd = _uncharged_query_props(m)
        key = (round(mw / 35.0), round(logp / 1.2), round(hbd / 1.5), round(hba / 2.5))
        cells.setdefault(key, (mw, logp, hba, hbd))
    print(f"Querying ChEMBL REST API across {len(cells)} property windows (workers={workers})...")

    raw_candidates: set[str] = set()

    def _fetch(props):
        session = requests.Session()
        session.headers.update({"Accept": "application/json", "User-Agent": "rnaglib-RNA_VS-decoy-builder/1.0"})
        return _query_chembl_window(session, *props, limit=limit_per_window)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_fetch, props) for props in cells.values()]
        done = 0
        for fut in as_completed(futs):
            done += 1
            raw_candidates.update(fut.result())
            if done % 25 == 0 or done == len(futs):
                print(f"  completed {done}/{len(futs)} windows -> {len(raw_candidates)} unique raw SMILES")

    # Canonicalize, filter invalid / multi-component / excluded / high-Tanimoto candidates
    cand_smiles: list[str] = []
    cand_props: list[np.ndarray] = []
    cand_fps = []
    seen_cand: set[str] = set()

    for sm in sorted(raw_candidates):
        if "." in sm:
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None or mol.GetNumHeavyAtoms() < 4:
            continue
        can = Chem.MolToSmiles(mol, canonical=True)
        if can in seen_cand or can in excluded_smiles:
            continue
        fp = mgen.GetFingerprint(mol)
        if max(DataStructs.BulkTanimotoSimilarity(fp, active_fps)) >= max_tanimoto:
            continue
        seen_cand.add(can)
        cand_smiles.append(can)
        cand_props.append(_physchem_6d(mol))
        cand_fps.append(fp)

    print(f"Retained {len(cand_smiles)} valid, clean, Tanimoto<{max_tanimoto} ChEMBL candidates")
    if not cand_smiles:
        raise RuntimeError("No valid ChEMBL decoy candidates were retrieved.")

    # Select top `per_active` closest decoys per active in standardized 6D physchem space
    cand_mat = np.stack(cand_props, axis=0)
    mean = active_props.mean(axis=0)
    std = active_props.std(axis=0) + 1e-8
    cand_norm = (cand_mat - mean) / std
    act_norm = (active_props - mean) / std

    selected_idx: set[int] = set()
    for i in range(len(actives)):
        dists = np.linalg.norm(cand_norm - act_norm[i : i + 1], axis=1)
        top_k = np.argsort(dists)[: min(per_active, len(cand_smiles))]
        selected_idx.update(int(j) for j in top_k)

    final_smiles = sorted(cand_smiles[j] for j in selected_idx)
    payload = {
        "source": f"ChEMBL REST API ({CHEMBL_MOLECULE_URL})",
        "script": "src/rnaglib/tasks/RNA_VS/data/build_chembl_decoy_pool.py",
        "max_tanimoto_to_pdb_actives": max_tanimoto,
        "per_active_target": per_active,
        "n_seed_actives": len(actives),
        "n_decoys": len(final_smiles),
        "smiles": final_smiles,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8", compresslevel=9) as gz:
        json.dump(payload, gz, separators=(",", ":"))

    size_kb = output_path.stat().st_size / 1024.0
    print(f"Wrote {len(final_smiles)} matched ChEMBL decoys to {output_path} ({size_kb:.1f} KB)")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "chembl_matched_decoys.json.gz",
        help="Destination gzipped JSON file for the compact matched decoy pool.",
    )
    parser.add_argument(
        "--screening-sets",
        type=Path,
        default=None,
        help="Optional screening_sets.json from a built RNA_VS task; defaults to ccd_to_smiles.json.",
    )
    parser.add_argument("--per-active", type=int, default=40, help="Matched decoys retained per seed active.")
    parser.add_argument("--max-tanimoto", type=float, default=0.40, help="Max Morgan Tanimoto to any PDB active.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent ChEMBL API threads.")
    parser.add_argument("--limit", type=int, default=100, help="ChEMBL molecules requested per property window.")
    args = parser.parse_args()

    build_pool(
        output_path=args.output,
        screening_sets_path=args.screening_sets,
        per_active=args.per_active,
        max_tanimoto=args.max_tanimoto,
        workers=args.workers,
        limit_per_window=args.limit,
    )


if __name__ == "__main__":
    main()
