"""Functional 5-stage data-curation pipeline for ``RNA_VS`` (built natively on DB v3.1.0).

Once the benchmark curation rules are settled, data construction stays decoupled
from the ``Task`` runtime API and runs as five explicit, linear stages:

1. :func:`step1_extract_pockets` — screen DB v3.1.0 3D RNA graphs for non-covalent
   small-molecule pockets; discard non-specific ligands, protein-structured RNP
   pockets, oversized RNAs/ribosomes, and out-of-range pocket graphs; strip all
   ligand-leakage attributes.
2. :func:`step2_cluster_rna_molecules` — RNA-side homology clustering via
   whole-molecule two-tier US-align + sequence identity so homologous RNAs and
   fragments never straddle train/val/test.
3. :func:`step3_dedup_and_merge_sites` — remove duplicate PDB depositions per
   ``(molecule, ligand, site)``, merge overlapping multi-ligand binding sites on
   the same RNA via single-linkage Jaccard, and cap sites per molecule.
4. :func:`step4_split_by_rna_cluster` — lock the 4 canonical ROBIN riboswitch
   clusters strictly in ``test`` and assign remaining molecule clusters 70/15/15.
5. :func:`step5_build_screening_decoys` — build split-scoped PDB selectivity
   decoys (zero test-ligand leakage into ``train``/``val``) and property-matched
   ChEMBL decoys (Tanimoto < 0.40, disjoint from ROBIN).

Orchestrated end-to-end by :func:`build_vs_dataset`. Shared pocket/rRNA/clustering
primitives live in ``rnaglib.utils.pocket_utils``.
"""

from __future__ import annotations

import collections
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from tqdm import tqdm

from rnaglib.tasks.RNA_VS.ligands import (
    DATA_DIR,
    MatchedDecoyBuilder,
    canonicalize_smiles,
)
from rnaglib.transforms.annotate.small_molecule import (
    CRYSTALLIZATION_ADDITIVES,
    NUCLEOTIDE_LIGANDS,
    POLYAMINES,
    TRNA_AMINO_ACIDS,
)
from rnaglib.utils.graph_io import dump_json, load_json
from rnaglib.utils.pocket_utils import (
    RrnaMapper,
    bfs_expand_nodes,
    cluster_molecules_usalign_seq,
    extract_chains,
    extract_ligand_copies,
    group_overlapping_sites,
    pocket_protein_fraction,
    resolution_high,
    resolve_ccd_smiles,
    strip_ligand_leakage,
    write_chain_pdb,
)

# ---------------------------------------------------------------------------
# Settled RNA_VS benchmark rules (DB v3.1.0)
# ---------------------------------------------------------------------------

# Pocket geometry: 4.0 A defines core `in_pocket=True` residues; 8.0 A spatial
# shell + 2-hop 2.5D BFS supplies surrounding base-pairing context.
CORE_CUTOFF = "4.0"
SHELL_CUTOFF = "8.0"
EXPAND_HOPS = 2
MIN_RNA_CONTACTS = 5  # Drop incidental 1-4 nt surface contacts
POCKET_SIZE_THRESHOLDS = (6, 250)  # Exclude tiny fragments and giant assemblies

# Biological curation filters:
# - Reject pockets where >25% of core residues contact protein (RNP cavities
#   shaped primarily by protein rather than RNA).
# - Cap RNA molecule length at 500 nt (consistent with RNA_Site / RNA_GO),
#   excluding full ribosomes (16S/23S) and the 502-nt outlier 8ca7 so one mega
#   assembly cannot dominate pocket counts or US-align clustering.
# - Keep riboswitch cofactors (SAM, TPP, FMN, PRF, AMZ, ...) for ROBIN parity.
MAX_POCKET_PROTEIN_FRAC = 0.25
MAX_MOLECULE_LENGTH = 500
RRNA_MIN_LENGTH = 700
EXCLUDE_NUCLEOTIDES = False

# RNA-side redundancy removal & whole-molecule homology clustering:
# - Single-linkage Jaccard >= 0.25 gives a clean zero-overlap guarantee between
#   distinct kept sites on the same molecule.
# - Whole-molecule two-tier US-align links both full homologs (TM_long >= 0.50)
#   and shorter stem-loop/model fragments (min_len >= 20 & TM_short >= 0.70);
#   sequence identity >= 0.90 catches short helices where TM-score stays low.
SITE_MERGE_JACCARD = 0.25
MAX_SITES_PER_MOLECULE_LIGAND = 1
MAX_SITES_PER_MOLECULE = 5
MOLECULE_TM = 0.50
FRAGMENT_TM = 0.70
FRAGMENT_MIN_LEN = 20
MOLECULE_SEQ_IDENTITY = 0.90
SEQ_LINK_MIN_LEN = 18
SEQ_LINK_MIN_RATIO = 0.50

# Splitting & ligand-side decoy construction:
# - Fixed canonical split (DEFAULT_SEED=42): 70/15/15 cluster split with all 4
#   ROBIN riboswitch clusters locked in test.
# - PDB selectivity decoys exclude cluster actives + Tanimoto >= 0.85 analogues
#   and are split-scoped (train <- train_actives, val <- train|val, test <- all)
#   so held-out test/ROBIN ligands never leak into training negatives.
# - Matched decoys use the bundled ChEMBL pool (Tanimoto < 0.40, ROBIN-disjoint).
DEFAULT_SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
PDB_DECOY_MAX_TANIMOTO = 0.85
MATCHED_DECOY_MAX_TANIMOTO = 0.40
MATCHED_DECOYS_PER_ACTIVE = 50
MATCHED_DECOYS_MIN = 50
MATCHED_DECOYS_MAX = 200


def load_ccd_to_smiles() -> dict[str, str]:
    """Load the bundled offline PDB CCD-code -> canonical SMILES table."""
    path = DATA_DIR / "ccd_to_smiles.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def load_vs_config() -> dict:
    """Load VS-specific excluded ligand codes and canonical ROBIN target definitions."""
    return json.loads((DATA_DIR / "ligand_exclusions.json").read_text())


def build_excluded_codes(
    cfg: dict,
    exclude_nucleotides: bool = EXCLUDE_NUCLEOTIDES,
    extra_excluded_codes: Optional[set[str]] = None,
) -> frozenset[str]:
    """Assemble the full set of non-specific / buffer / additive CCD codes to drop."""
    excluded = set(POLYAMINES) | set(CRYSTALLIZATION_ADDITIVES) | set(TRNA_AMINO_ACIDS)
    excluded.update(c.upper() for c in cfg.get("extra_excluded_codes", []))
    if exclude_nucleotides:
        excluded.update(NUCLEOTIDE_LIGANDS)
    if extra_excluded_codes:
        excluded.update(c.upper() for c in extra_excluded_codes)
    return frozenset(excluded)


def _robin_specs(cfg: dict) -> tuple[dict[tuple[str, str], str], set[str]]:
    """Return ``((pdbid, ligand_code) -> robin_target_name, robin_pdbids)``."""
    targets = cfg["robin_targets"]
    lookup = {(spec["pdbid"].lower(), spec["ligand_code"].upper()): name for name, spec in targets.items()}
    pdbids = {spec["pdbid"].lower() for spec in targets.values()}
    return lookup, pdbids


# ---------------------------------------------------------------------------
# Stage 1: Screen DB v3.1.0 3D graphs for valid RNA-ligand binding pockets
# ---------------------------------------------------------------------------


def screen_entry_for_pockets(
    fname: str,
    *,
    graph_dir: Path,
    excluded_codes: frozenset[str],
    robin_lookup: dict[tuple[str, str], str],
    ccd_to_smiles: dict[str, str],
    rcsb_failed: set[str],
    rrna_mapper: RrnaMapper,
    core_cutoff: str = CORE_CUTOFF,
    shell_cutoff: str = SHELL_CUTOFF,
    expand_hops: int = EXPAND_HOPS,
    min_rna_contacts: int = MIN_RNA_CONTACTS,
    max_pocket_protein_frac: Optional[float] = MAX_POCKET_PROTEIN_FRAC,
    max_molecule_length: Optional[int] = MAX_MOLECULE_LENGTH,
    size_thresholds: Optional[tuple[int, int]] = POCKET_SIZE_THRESHOLDS,
    fetch_missing_smiles: bool = True,
) -> tuple[list, collections.Counter, dict[str, tuple[str, str]], str]:
    """Extract and filter all valid small-molecule pockets from one DB v3.1.0 graph JSON."""
    drops = collections.Counter()
    molecules: dict[str, tuple[str, str]] = {}
    pockets = []
    path = graph_dir / fname

    # Fast raw-text pre-filter avoids JSON parsing on the ~90% of PDB RNAs without 4.0 A ligands
    raw_text = path.read_text()
    if (
        '"binding_small-molecule-4.0A": {' not in raw_text
        and '"binding_small-molecule-4.0A": [' not in raw_text
        and '"binding_small-molecule-4.0A":{' not in raw_text
        and '"binding_small-molecule-4.0A":[' not in raw_text
    ):
        return pockets, drops, molecules, fname

    rna = load_json(path)
    pdbid = str(rna.graph.get("pdbid", rna.graph.get("name", Path(fname).stem))).lower()
    graph_l2s = rna.graph.get("ligand_to_smiles") or {}

    cutoffs = tuple(dict.fromkeys(("4.0", core_cutoff, shell_cutoff)))
    copies = extract_ligand_copies(rna, cutoffs=cutoffs)

    chains = None
    large_chains = {}
    is_excluded_ribosome = False
    seen_sites = set()
    k = 0

    for (code, _), members in sorted(copies.items(), key=lambda kv: (kv[0][0] or "", str(kv[0][1]))):
        if not code:
            drops["missing ligand code"] += 1
            continue
        code_u = str(code).upper()
        if code_u in excluded_codes:
            drops["excluded non-specific ligand"] += 1
            continue
        c4 = members["4.0"]
        if len(c4) < min_rna_contacts:
            drops["too few RNA contacts"] += 1
            continue

        # Reject protein-structured RNP cavities where RNA does not form the pocket
        core_nodes = set(members[core_cutoff] or c4)
        prot_frac = pocket_protein_fraction(rna, core_nodes)
        if max_pocket_protein_frac is not None and prot_frac > max_pocket_protein_frac:
            drops["protein-structured pocket"] += 1
            continue

        # Lazily extract chains & map/skip large ribosomes once per PDB entry
        if chains is None:
            chains = extract_chains(rna)
            has_large_rrna = any(len(s) >= rrna_mapper.rrna_min_length for _, s in chains.values())
            if (
                has_large_rrna
                and max_molecule_length is not None
                and max_molecule_length < rrna_mapper.rrna_min_length
            ):
                # Skip expensive global E. coli rRNA alignment when full ribosomes are excluded
                is_excluded_ribosome = True
            elif has_large_rrna:
                for c, (_, s) in chains.items():
                    if len(s) >= rrna_mapper.rrna_min_length:
                        mapped = rrna_mapper.map_rrna(s)
                        if mapped is not None:
                            large_chains[c] = mapped

        if is_excluded_ribosome:
            drops["molecule exceeds max_molecule_length"] += 1
            continue

        shell_list = members[shell_cutoff] or c4
        molecule, main_chain, site, mol_seq, mol_chain = rrna_mapper.site_identity(
            rna, chains, large_chains, c4, shell_list
        )
        if max_molecule_length is not None and len(mol_seq) > max_molecule_length:
            drops["molecule exceeds max_molecule_length"] += 1
            continue

        smiles = resolve_ccd_smiles(
            code_u,
            ccd_cache=ccd_to_smiles,
            canonicalizer=canonicalize_smiles,
            graph_l2s=graph_l2s,
            fetch_rcsb=fetch_missing_smiles,
            failed_cache=rcsb_failed,
        )
        if smiles is None:
            drops["unresolvable or invalid SMILES"] += 1
            continue

        site_key = (smiles, molecule, tuple(site))
        if site_key in seen_sites:
            drops["duplicate site within entry"] += 1
            continue
        seen_sites.add(site_key)

        shell_nodes = set(shell_list) | core_nodes
        expanded_nodes = shell_nodes | bfs_expand_nodes(rna, core_nodes, depth=expand_hops)
        pocket = rna.subgraph(expanded_nodes).copy()

        if size_thresholds is not None:
            lo, hi = size_thresholds
            if not (lo <= pocket.number_of_nodes() <= hi):
                drops["pocket size outside thresholds"] += 1
                continue

        # Only register molecules that actually contribute a surviving pocket
        molecules.setdefault(molecule, (mol_seq, mol_chain))

        # Remove all ligand annotations from the pocket graph so no label leaks to RNA encoders
        strip_ligand_leakage(pocket)
        for n, ndata in pocket.nodes(data=True):
            ndata["in_pocket"] = n in core_nodes

        robin_target = robin_lookup.get((pdbid, code_u))
        pocket_name = f"{pdbid}_{code_u}_{k}"
        k += 1
        pocket.name = pocket_name
        pocket.graph.update(
            {
                "name": pocket_name,
                "pdbid": pdbid,
                "ligand_code": code_u,
                "ligand_smiles": smiles,
                "molecule": molecule,
                "main_chain": main_chain,
                "site_positions": site,
                "pocket_protein_frac": prot_frac,
                "resolution_high": rna.graph.get("resolution_high"),
                "robin_target": robin_target,
            }
        )
        pockets.append(pocket)

    return pockets, drops, molecules, fname


def step1_extract_pockets(
    graph_dir: Path,
    *,
    excluded_codes: frozenset[str],
    robin_lookup: dict[tuple[str, str], str],
    max_pocket_protein_frac: Optional[float] = MAX_POCKET_PROTEIN_FRAC,
    max_molecule_length: Optional[int] = MAX_MOLECULE_LENGTH,
    size_thresholds: Optional[tuple[int, int]] = POCKET_SIZE_THRESHOLDS,
    fetch_missing_smiles: bool = True,
) -> tuple[list, dict[str, str], dict[str, tuple[str, str]], collections.Counter]:
    """Stage 1: Screen all graph JSONs in ``graph_dir`` and return surviving pockets + molecule index."""
    files = sorted(f for f in os.listdir(graph_dir) if f.endswith(".json"))
    ctx = {
        "graph_dir": graph_dir,
        "excluded_codes": excluded_codes,
        "robin_lookup": robin_lookup,
        "ccd_to_smiles": load_ccd_to_smiles(),
        "rcsb_failed": set(),
        "rrna_mapper": RrnaMapper(rrna_min_length=RRNA_MIN_LENGTH),
        "max_pocket_protein_frac": max_pocket_protein_frac,
        "max_molecule_length": max_molecule_length,
        "size_thresholds": size_thresholds,
        "fetch_missing_smiles": fetch_missing_smiles,
    }

    raw_pockets = []
    drop_log: collections.Counter = collections.Counter()
    molecule_seqs: dict[str, str] = {}
    molecule_source: dict[str, tuple[str, str]] = {}

    for fname in tqdm(files, desc="extracting VS pockets"):
        pockets, drops, molecules, _ = screen_entry_for_pockets(fname, **ctx)
        raw_pockets.extend(pockets)
        drop_log.update(drops)
        for mol, (seq, chain) in molecules.items():
            if mol not in molecule_seqs:
                molecule_seqs[mol] = seq
                molecule_source[mol] = (fname, chain)

    if not raw_pockets:
        raise RuntimeError(f"No valid RNA-ligand pockets extracted from {graph_dir} (drop_log={dict(drop_log)})")
    return raw_pockets, molecule_seqs, molecule_source, drop_log


# ---------------------------------------------------------------------------
# Stage 2: RNA-side whole-molecule structural + sequence homology clustering
# ---------------------------------------------------------------------------


def step2_cluster_rna_molecules(
    raw_pockets: list,
    molecule_seqs: dict[str, str],
    molecule_source: dict[str, tuple[str, str]],
    graph_dir: Path,
    molecule_dir: Path,
    n_jobs: Optional[int] = None,
) -> dict[str, str]:
    """Stage 2: Write representative chain PDBs and cluster whole RNA molecules."""
    if n_jobs is None:
        n_jobs = min(8, os.cpu_count() or 1)
    molecule_dir.mkdir(parents=True, exist_ok=True)
    by_file = collections.defaultdict(list)
    for mol, (fname, chain) in molecule_source.items():
        by_file[fname].append((mol, chain))

    for fname, items in tqdm(sorted(by_file.items()), desc="writing molecule PDBs", disable=len(by_file) < 20):
        rna = load_json(graph_dir / fname)
        chains = extract_chains(rna)
        for mol, chain in items:
            # DB v3.1.0 omits heavy_atoms by default -> C3' backbone proxy keeps US-align RNA mode valid
            write_chain_pdb(rna, chains[chain][0], molecule_dir / f"{mol}.pdb", allow_backbone_proxy=True)

    clusters = cluster_molecules_usalign_seq(
        molecules=molecule_seqs.keys(),
        molecule_seqs=molecule_seqs,
        molecule_dir=molecule_dir,
        molecule_tm=MOLECULE_TM,
        fragment_tm=FRAGMENT_TM,
        fragment_min_len=FRAGMENT_MIN_LEN,
        molecule_seq_identity=MOLECULE_SEQ_IDENTITY,
        seq_link_min_len=SEQ_LINK_MIN_LEN,
        seq_link_min_ratio=SEQ_LINK_MIN_RATIO,
        n_jobs=n_jobs,
    )
    for g in raw_pockets:
        g.graph["molecule_cluster"] = clusters[g.graph["molecule"]]
    return clusters


# ---------------------------------------------------------------------------
# Stage 3: Deduplicate repeat depositions & merge multi-ligand binding sites
# ---------------------------------------------------------------------------


def _pick_representative(graphs: list, indices: list[int]) -> int:
    """Prefer canonical ROBIN structures first, then best X-ray/cryo-EM resolution, then name."""
    return min(
        indices,
        key=lambda i: (
            0 if graphs[i].graph.get("robin_target") is not None else 1,
            resolution_high(graphs[i]),
            graphs[i].name,
        ),
    )


def step3_dedup_and_merge_sites(graphs: list) -> tuple[list, dict[str, dict]]:
    """Stage 3: Deduplicate identical sites across depositions, merge multi-ligand sites, cap per RNA."""
    # 3a) Deduplicate identical (molecule, ligand_smiles, overlapping site) across PDB depositions
    by_mol_lig = collections.defaultdict(list)
    for i, g in enumerate(graphs):
        by_mol_lig[(g.graph["molecule"], g.graph["ligand_smiles"])].append(i)

    dedup_indices = []
    for members in by_mol_lig.values():
        site_groups = group_overlapping_sites(graphs, members, min_jaccard=0.0, strict_gt=True)
        site_reps = [_pick_representative(graphs, idxs) for idxs in site_groups]
        if MAX_SITES_PER_MOLECULE_LIGAND is not None and len(site_reps) > MAX_SITES_PER_MOLECULE_LIGAND:
            site_reps.sort(
                key=lambda i: (
                    0 if graphs[i].graph.get("robin_target") is not None else 1,
                    resolution_high(graphs[i]),
                    graphs[i].name,
                )
            )
            site_reps = site_reps[:MAX_SITES_PER_MOLECULE_LIGAND]
        dedup_indices.extend(site_reps)
    dedup_indices.sort()

    # 3b) Merge overlapping sites on the same molecule binding different ligands (single-linkage Jaccard)
    by_mol = collections.defaultdict(list)
    for i in dedup_indices:
        by_mol[graphs[i].graph["molecule"]].append(i)

    merged_graphs = []
    pocket_records: dict[str, dict] = {}
    for mol, members in sorted(by_mol.items()):
        site_groups = group_overlapping_sites(graphs, members, min_jaccard=SITE_MERGE_JACCARD, strict_gt=False)
        mol_reps = []
        for idxs in site_groups:
            rep_idx = _pick_representative(graphs, idxs)
            rep_g = graphs[rep_idx]
            actives = sorted({graphs[j].graph["ligand_smiles"] for j in idxs})
            active_codes = sorted({graphs[j].graph["ligand_code"] for j in idxs})
            robin_targets = sorted(
                {graphs[j].graph["robin_target"] for j in idxs if graphs[j].graph.get("robin_target")}
            )
            robin_t = robin_targets[0] if robin_targets else None
            rep_g.graph["actives"] = actives
            rep_g.graph["active_codes"] = active_codes
            rep_g.graph["robin_target"] = robin_t
            mol_reps.append(rep_g)
            pocket_records[rep_g.name] = {
                "pdbid": rep_g.graph["pdbid"],
                "molecule": mol,
                "molecule_cluster": rep_g.graph["molecule_cluster"],
                "primary_ligand_code": rep_g.graph["ligand_code"],
                "primary_active": rep_g.graph["ligand_smiles"],
                "actives": actives,
                "active_codes": active_codes,
                "pocket_protein_frac": rep_g.graph.get("pocket_protein_frac", 0.0),
                "robin_target": robin_t,
                "resolution_high": rep_g.graph.get("resolution_high"),
                "member_pockets": [graphs[j].name for j in idxs],
            }

        # 3c) Cap kept sites per molecule so no single RNA dominates a split
        if MAX_SITES_PER_MOLECULE is not None and len(mol_reps) > MAX_SITES_PER_MOLECULE:
            mol_reps.sort(
                key=lambda g: (
                    0 if g.graph.get("robin_target") is not None else 1,
                    -len(g.graph["actives"]),
                    resolution_high(g),
                    g.name,
                )
            )
            for g in mol_reps[MAX_SITES_PER_MOLECULE:]:
                pocket_records.pop(g.name, None)
            mol_reps = mol_reps[:MAX_SITES_PER_MOLECULE]

        merged_graphs.extend(mol_reps)

    merged_graphs.sort(key=lambda g: g.name)
    return merged_graphs, pocket_records


# ---------------------------------------------------------------------------
# Stage 4: Homology-free molecule-cluster splitting with ROBIN holdout
# ---------------------------------------------------------------------------


def step4_split_by_rna_cluster(
    pocket_names: list[str],
    pocket_records: dict[str, dict],
    robin_pdbids: set[str],
    seed: int = DEFAULT_SEED,
) -> tuple[list[int], list[int], list[int]]:
    """Stage 4: Lock ROBIN riboswitch clusters in ``test`` and split remaining clusters 70/15/15."""
    n = len(pocket_names)
    if n == 0:
        return [], [], []

    by_cluster = collections.defaultdict(list)
    robin_clusters = set()
    for idx, pname in enumerate(pocket_names):
        rec = pocket_records[pname]
        cl = rec["molecule_cluster"]
        by_cluster[cl].append(idx)
        if rec.get("robin_target") is not None or rec["pdbid"] in robin_pdbids:
            robin_clusters.add(cl)

    clusters = sorted(by_cluster.keys())
    if len(clusters) < 3:
        # Degenerate tiny-dataset fallback (e.g. minimal debug fixtures with <3 clusters)
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(n))
        n_tr = max(1, int(round(SPLIT_FRACTIONS[0] * n)))
        n_va = max(1, int(round(SPLIT_FRACTIONS[1] * n))) if n >= 3 else 0
        if n_tr + n_va >= n and n >= 3:
            n_tr = max(1, n - 2)
            n_va = 1
        return sorted(order[:n_tr]), sorted(order[n_tr : n_tr + n_va]), sorted(order[n_tr + n_va :])

    test_clusters = set(robin_clusters)
    free_clusters = [c for c in clusters if c not in test_clusters]
    rng = np.random.default_rng(seed)
    rng.shuffle(free_clusters)

    f_tr, f_va, f_te = SPLIT_FRACTIONS
    targets = np.array([f_tr * n, f_va * n, f_te * n], dtype=float)
    counts = np.array([0.0, 0.0, float(sum(len(by_cluster[c]) for c in test_clusters))])
    assign: dict[str, int] = {c: 2 for c in test_clusters}

    # Greedy deficit allocation keeps pocket counts close to 70/15/15 while respecting cluster walls
    for c in free_clusters:
        sz = len(by_cluster[c])
        deficits = (targets - counts) / np.maximum(targets, 1.0)
        split_id = int(np.argmax(deficits))
        assign[c] = split_id
        counts[split_id] += sz

    # Repair any empty split by borrowing a movable free cluster from a split with >=2 clusters
    for s in (0, 1, 2):
        if counts[s] == 0:
            assigned_counts = collections.Counter(assign.values())
            eligible_donors = [
                k for k in (0, 1, 2) if assigned_counts[k] >= 2 and any(assign[c] == k for c in free_clusters)
            ]
            if eligible_donors:
                donor = max(eligible_donors, key=lambda k: counts[k])
                cands = [c for c in free_clusters if assign[c] == donor]
                moved = min(cands, key=lambda c: len(by_cluster[c]))
                assign[moved] = s
                counts[donor] -= len(by_cluster[moved])
                counts[s] += len(by_cluster[moved])

    splits = ([], [], [])
    for c, s in assign.items():
        splits[s].extend(by_cluster[c])
    return sorted(splits[0]), sorted(splits[1]), sorted(splits[2])


# ---------------------------------------------------------------------------
# Stage 5: Ligand-side screening library & decoy construction
# ---------------------------------------------------------------------------


def step5_build_screening_decoys(
    pocket_names: list[str],
    pocket_records: dict[str, dict],
    train_ind: list[int],
    val_ind: list[int],
    test_ind: list[int],
    background_smiles: Optional[list[str]] = None,
) -> dict[str, dict]:
    """Stage 5: Build split-scoped PDB selectivity decoys and ChEMBL property-matched decoys."""
    all_pdb_actives = sorted({sm for rec in pocket_records.values() for sm in rec["actives"]})
    cluster_actives = collections.defaultdict(set)
    for rec in pocket_records.values():
        cluster_actives[rec["molecule_cluster"]].update(rec["actives"])

    train_actives = {sm for i in train_ind for sm in pocket_records[pocket_names[i]]["actives"]}
    val_actives = {sm for i in val_ind for sm in pocket_records[pocket_names[i]]["actives"]}
    train_val_actives = train_actives | val_actives

    mgen = GetMorganGenerator(radius=2, fpSize=1024)
    pdb_fps = {}
    for sm in all_pdb_actives:
        mol = Chem.MolFromSmiles(sm)
        if mol is not None:
            pdb_fps[sm] = mgen.GetFingerprint(mol)
    pdb_sm_list = [sm for sm in all_pdb_actives if sm in pdb_fps]
    pdb_fp_list = [pdb_fps[sm] for sm in pdb_sm_list]

    matched_builder = MatchedDecoyBuilder(
        background_smiles=background_smiles,
        max_tanimoto=MATCHED_DECOY_MAX_TANIMOTO,
    )
    all_pdb_set = set(all_pdb_actives)

    split_of = {}
    for i in train_ind:
        split_of[pocket_names[i]] = "train"
    for i in val_ind:
        split_of[pocket_names[i]] = "val"
    for i in test_ind:
        split_of[pocket_names[i]] = "test"

    for pname in tqdm(pocket_names, desc="building decoy sets", disable=len(pocket_names) < 20):
        rec = pocket_records[pname]
        split = split_of.get(pname, "unknown")
        rec["split"] = split
        own_and_cluster = set(rec["actives"]) | cluster_actives[rec["molecule_cluster"]]

        # Split-scope PDB decoys so test-only / held-out ROBIN ligands never appear as train negatives
        if split == "train":
            allowed_pool = train_actives
        elif split == "val":
            allowed_pool = train_val_actives
        else:
            allowed_pool = all_pdb_set

        valid_pdb = np.array([sm in allowed_pool and sm not in own_and_cluster for sm in pdb_sm_list], dtype=bool)
        if PDB_DECOY_MAX_TANIMOTO < 1.0:
            for sm in rec["actives"]:
                fp = pdb_fps.get(sm)
                if fp is not None and pdb_fp_list:
                    sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, pdb_fp_list), dtype=np.float64)
                    valid_pdb &= sims < PDB_DECOY_MAX_TANIMOTO
        rec["pdb_decoys"] = [pdb_sm_list[i] for i in np.where(valid_pdb)[0]]

        rec["matched_decoys"] = matched_builder.select(
            rec["actives"],
            n_per_active=MATCHED_DECOYS_PER_ACTIVE,
            min_decoys=MATCHED_DECOYS_MIN,
            max_decoys=MATCHED_DECOYS_MAX,
            excluded_smiles=all_pdb_set,
        )

        # Tag seen vs. unseen active ligands (relative to train split) for test stratification
        rec["has_seen_active"] = any(sm in train_actives for sm in rec["actives"])
        rec["all_unseen_actives"] = all(sm not in train_actives for sm in rec["actives"])

    return pocket_records


# ---------------------------------------------------------------------------
# End-to-end pipeline orchestrator
# ---------------------------------------------------------------------------


def build_vs_dataset(
    graph_dir: os.PathLike | str,
    output_dataset_dir: os.PathLike | str,
    molecule_dir: os.PathLike | str,
    *,
    seed: int = DEFAULT_SEED,
    usalign_jobs: Optional[int] = None,
    fetch_missing_smiles: bool = True,
    max_pocket_protein_frac: Optional[float] = MAX_POCKET_PROTEIN_FRAC,
    max_molecule_length: Optional[int] = MAX_MOLECULE_LENGTH,
    size_thresholds: Optional[tuple[int, int]] = POCKET_SIZE_THRESHOLDS,
    exclude_nucleotides: bool = EXCLUDE_NUCLEOTIDES,
    background_smiles: Optional[list[str]] = None,
) -> tuple[list, dict[str, dict], tuple[list[int], list[int], list[int]], dict[str, int]]:
    """Run all 5 RNA_VS data-building stages and persist curated pocket JSON graphs."""
    graph_dir = Path(graph_dir)
    output_dataset_dir = Path(output_dataset_dir)
    molecule_dir = Path(molecule_dir)
    output_dataset_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_vs_config()
    excluded_codes = build_excluded_codes(cfg, exclude_nucleotides=exclude_nucleotides)
    robin_lookup, robin_pdbids = _robin_specs(cfg)

    # 1. Screen 3D RNA graphs for curated pockets
    raw_pockets, molecule_seqs, molecule_source, drop_log = step1_extract_pockets(
        graph_dir=graph_dir,
        excluded_codes=excluded_codes,
        robin_lookup=robin_lookup,
        max_pocket_protein_frac=max_pocket_protein_frac,
        max_molecule_length=max_molecule_length,
        size_thresholds=size_thresholds,
        fetch_missing_smiles=fetch_missing_smiles,
    )

    # 2. Cluster whole RNA molecules by structure (US-align) + sequence identity
    step2_cluster_rna_molecules(
        raw_pockets=raw_pockets,
        molecule_seqs=molecule_seqs,
        molecule_source=molecule_source,
        graph_dir=graph_dir,
        molecule_dir=molecule_dir,
        n_jobs=usalign_jobs,
    )

    # 3. Deduplicate repeat depositions & merge multi-ligand overlapping sites
    merged_graphs, pocket_records = step3_dedup_and_merge_sites(raw_pockets)

    # 4. Split clusters 70/15/15 with canonical ROBIN targets strictly held out in test
    pocket_names = [g.name for g in merged_graphs]
    train_ind, val_ind, test_ind = step4_split_by_rna_cluster(
        pocket_names=pocket_names,
        pocket_records=pocket_records,
        robin_pdbids=robin_pdbids,
        seed=seed,
    )

    # 5. Construct split-scoped PDB decoys and ChEMBL property-matched decoys
    pocket_records = step5_build_screening_decoys(
        pocket_names=pocket_names,
        pocket_records=pocket_records,
        train_ind=train_ind,
        val_ind=val_ind,
        test_ind=test_ind,
        background_smiles=background_smiles,
    )

    # Persist curated pocket graphs and prune any stale JSONs from an earlier build in this root
    written_files = set()
    for g in merged_graphs:
        fname = f"{g.name}.json"
        dump_json(str(output_dataset_dir / fname), g)
        written_files.add(fname)
    for existing in output_dataset_dir.glob("*.json"):
        if existing.name not in written_files:
            existing.unlink()

    return merged_graphs, pocket_records, (train_ind, val_ind, test_ind), dict(drop_log)
