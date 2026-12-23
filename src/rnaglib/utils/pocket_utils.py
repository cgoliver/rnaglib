"""Shared pocket extraction, rRNA mapping, protein-contact filtering, and molecule-clustering utilities.

Factored out for reuse across small-molecule RNA tasks (e.g. ``RNA_VS``, ``RNA_Ligand``)
without duplicating ligand-copy parsing, *E. coli* rRNA numbering, US-align / sequence
molecule clustering, or site deduplication logic.
"""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import networkx as nx
import numpy as np
from Bio import Align
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from rnaglib.transforms.annotate.small_molecule import get_smiles_from_rcsb

UTILS_DIR = Path(__file__).parent


def as_list(value) -> list:
    if not value:
        return []
    return value if isinstance(value, list) else [value]


def ligand_key(entry: dict) -> tuple:
    """Stable key identifying one physical ligand copy from a residue annotation dict."""
    return entry.get("name"), json.dumps(entry.get("id"))


def resolution_high(graph) -> float:
    """Structure resolution as float, or ``inf`` if missing/unparseable."""
    try:
        return float(graph.graph.get("resolution_high"))
    except (TypeError, ValueError):
        return float("inf")


def jaccard(a: Iterable, b: Iterable) -> float:
    """Set Jaccard similarity; returns ``0.0`` if both sets are empty (prevents merging unmapped sites)."""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 0.0


def aligned_positions(aln):
    """Yield ``(query_index, target_index)`` pairs from a ``Bio.Align`` alignment."""
    for (q0, q1), (t0, t1) in zip(*aln.aligned):
        for k in range(q1 - q0):
            yield int(q0 + k), int(t0 + k)


def parse_usalign(out: str):
    """Yield ``(stem1, stem2, tm1, tm2)`` tuples from ``USalign -outfmt 2`` output."""
    for line in out.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 4:
            continue
        yield (
            Path(fields[0].split(":")[0]).stem,
            Path(fields[1].split(":")[0]).stem,
            float(fields[2]),
            float(fields[3]),
        )


def make_rna_aligner() -> Align.PairwiseAligner:
    """Global RNA sequence aligner with free end gaps (for fragments & rRNA mapping)."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score, aligner.mismatch_score = 2, -1
    aligner.open_gap_score, aligner.extend_gap_score = -3, -1
    aligner.end_gap_score = 0
    return aligner


def extract_chains(graph: nx.Graph) -> dict[str, tuple[list[str], str]]:
    """Return ``{chain_id: (ordered_node_ids, sequence)}`` ordered by ``label_seq_id``."""
    by_chain = collections.defaultdict(list)
    for node, data in graph.nodes(data=True):
        seq_id = data.get("label_seq_id")
        by_chain[data.get("chain_id")].append(
            (seq_id if isinstance(seq_id, int) else 10**9, str(node), node, data.get("nt_code") or "N")
        )
    out = {}
    for chain, items in by_chain.items():
        items.sort()
        out[chain] = ([n for _, _, n, _ in items], "".join(c.upper() if c else "N" for _, _, _, c in items))
    return out


def extract_ligand_copies(
    graph: nx.Graph,
    cutoffs: Sequence[str] = ("4.0", "8.0"),
) -> dict[tuple, dict[str, list[str]]]:
    """Group RNA residues contacting each ligand copy across one or more distance cutoffs."""
    cutoffs = tuple(str(c) for c in cutoffs)
    copies = collections.defaultdict(lambda: {c: [] for c in cutoffs})
    for node, data in graph.nodes(data=True):
        for c in cutoffs:
            for entry in as_list(data.get(f"binding_small-molecule-{c}A")):
                if isinstance(entry, dict):
                    copies[ligand_key(entry)][c].append(node)
    return copies


def bfs_expand_nodes(graph: nx.Graph, seed_nodes: Iterable, depth: int) -> set:
    """Undirected BFS expansion from ``seed_nodes`` up to ``depth`` hops."""
    visited = set(seed_nodes)
    if depth <= 0 or not visited:
        return visited
    frontier = set(visited)
    is_directed = graph.is_directed()
    for _ in range(depth):
        next_frontier = set()
        for n in frontier:
            if n not in graph:
                continue
            neighs = set(graph.neighbors(n))
            if is_directed:
                neighs |= set(graph.predecessors(n))
            for nb in neighs:
                if nb not in visited:
                    visited.add(nb)
                    next_frontier.add(nb)
        if not next_frontier:
            break
        frontier = next_frontier
    return visited


def strip_ligand_leakage(pocket_graph: nx.Graph) -> None:
    """Remove residue-level ``binding_small-molecule*`` and graph-level ``ligand_to_smiles`` keys in place."""
    for _, ndata in pocket_graph.nodes(data=True):
        for key in [k for k in ndata if k.startswith("binding_small-molecule")]:
            del ndata[key]
    pocket_graph.graph.pop("ligand_to_smiles", None)


def pocket_protein_fraction(graph: nx.Graph, nodes: Iterable) -> float:
    """Fraction of ``nodes`` flagged as ``protein_binding=True`` (4 A RNA-protein contact).

    Returns ``0.0`` for empty node sets or graphs lacking ``protein_binding`` annotations.
    """
    node_list = list(nodes)
    if not node_list:
        return 0.0
    n_prot = sum(1 for n in node_list if bool(graph.nodes[n].get("protein_binding")))
    return float(n_prot) / float(len(node_list))


class RrnaMapper:
    """Maps large rRNA chains to *E. coli* 16S/23S coordinates and assigns molecule/site keys."""

    def __init__(
        self,
        rrna_min_length: int = 700,
        min_rrna_score: float = 0.25,
        reference_path: Optional[Path] = None,
    ):
        self.rrna_min_length = int(rrna_min_length)
        self.min_rrna_score = float(min_rrna_score)
        ref_path = reference_path or (UTILS_DIR / "ecoli_rrna_reference.json")
        ref = json.loads(Path(ref_path).read_text())
        self.rrna_ref = {"SSU": ref["16S"], "LSU": ref["23S"]}
        self._aligner = make_rna_aligner()
        self._cache: dict[str, Optional[tuple[str, dict[int, int]]]] = {}

    def map_rrna(self, seq: str) -> Optional[tuple[str, dict[int, int]]]:
        if seq in self._cache:
            return self._cache[seq]
        best = None
        for subunit, ref in self.rrna_ref.items():
            aln = self._aligner.align(seq, ref)[0]
            score = aln.score / max(1, min(len(seq), len(ref)))
            if best is None or score > best[0]:
                best = (score, subunit, aln)
        if best is None or best[0] < self.min_rrna_score:
            self._cache[seq] = None
            return None
        _, subunit, aln = best
        mapping = {q: r + 1 for q, r in aligned_positions(aln)}
        self._cache[seq] = (subunit, mapping)
        return subunit, mapping

    def site_identity(
        self,
        rna: nx.Graph,
        chains: dict[str, tuple[list[str], str]],
        large_chains: dict[str, tuple[str, dict[int, int]]],
        c4_nodes: Sequence[str],
        shell_nodes: Sequence[str],
    ) -> tuple[str, str, list, str, str]:
        """Return ``(molecule_key, main_chain, site_positions, mol_seq, mol_chain)`` for one pocket."""
        c4_counts = collections.Counter(rna.nodes[n]["chain_id"] for n in c4_nodes)
        main_chain = min(c4_counts.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]
        order, seq = chains[main_chain]
        index = {n: i for i, n in enumerate(order)}
        positions = sorted(index[n] for n in c4_nodes if n in index)
        mol_seq, mol_chain = seq, main_chain

        if main_chain in large_chains:
            subunit, mapping = large_chains[main_chain]
            molecule = f"rRNA_{subunit}"
            site = sorted({mapping[p] for p in positions if p in mapping})
            if not site:
                # Unaligned expansion segment: fall back to sequence-hashed local positions
                seq_hash = hashlib.md5(seq.encode()).hexdigest()[:12]
                site = [f"{seq_hash}:{p}" for p in positions]
        elif large_chains:
            shell_chains = collections.Counter(
                rna.nodes[n]["chain_id"]
                for n in (shell_nodes or c4_nodes)
                if rna.nodes[n]["chain_id"] in large_chains
            )
            if shell_chains:
                large = min(shell_chains.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]
            else:
                lsu = sorted(c for c, (sub, _) in large_chains.items() if sub == "LSU")
                large = lsu[0] if lsu else sorted(large_chains)[0]
            subunit, mapping = large_chains[large]
            molecule = f"rRNA_{subunit}"
            large_index = {n: i for i, n in enumerate(chains[large][0])}
            seq_hash = hashlib.md5(seq.encode()).hexdigest()[:12]
            site = (
                sorted({mapping[large_index[n]] for n in c4_nodes if n in large_index and large_index[n] in mapping})
                + [f"{seq_hash}:{p}" for p in positions]
            )
            mol_seq, mol_chain = chains[large][1], large
        else:
            molecule = hashlib.md5(seq.encode()).hexdigest()[:12]
            site = positions

        return molecule, main_chain, site, mol_seq, mol_chain


def write_chain_pdb(
    graph: nx.Graph,
    nodes: Sequence[str],
    path: Path,
    allow_backbone_proxy: bool = True,
) -> int:
    """Write ``nodes`` as a single-chain PDB file for US-align; returns atom count written.

    Uses ``heavy_atoms`` when available; when ``allow_backbone_proxy=True`` and ``heavy_atoms``
    is absent (standard DB v3.1.0 graphs), emits ``xyz_P`` (or ``xyz_centroid``) as a ``C3'``
    backbone atom so ``USalign -mol RNA`` can align it cleanly.
    """
    lines, atom_id = [], 1
    for res_id, node in enumerate(nodes, start=1):
        data = graph.nodes[node]
        resname = (data.get("nt_full") or data.get("nt_code") or "A")[:3].rjust(3)
        heavy = data.get("heavy_atoms") or {}
        if heavy:
            for atom, xyz in heavy.items():
                if xyz is None:
                    continue
                name = atom if len(atom) == 4 else f" {atom:<3}"
                serial = ((atom_id - 1) % 99999) + 1
                lines.append(
                    f"ATOM  {serial:5d} {name} {resname} A{res_id % 10000:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {atom[0]:>2}"
                )
                atom_id += 1
        elif allow_backbone_proxy:
            # USalign -mol RNA segfaults on P-only PDBs; emitting xyz_P/xyz_centroid as C3' avoids crashes.
            xyz = data.get("xyz_P")
            if xyz is None:
                xyz = data.get("xyz_centroid")
            if xyz is None:
                continue
            serial = ((atom_id - 1) % 99999) + 1
            lines.append(
                f"ATOM  {serial:5d}  C3' {resname} A{res_id % 10000:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00            C"
            )
            atom_id += 1
    Path(path).write_text("\n".join(lines) + "\nEND\n")
    return atom_id - 1


def cluster_molecules_usalign_seq(
    molecules: Iterable[str],
    molecule_seqs: dict[str, str],
    molecule_dir: Path,
    molecule_tm: float = 0.5,
    fragment_tm: float = 0.7,
    fragment_min_len: int = 20,
    molecule_seq_identity: Optional[float] = 0.9,
    seq_link_min_len: int = 18,
    seq_link_min_ratio: float = 0.5,
    aligner: Optional[Align.PairwiseAligner] = None,
    n_jobs: int = 1,
) -> dict[str, str]:
    """Cluster RNA molecules by two-tier US-align + sequence identity into connected components."""
    keys = sorted(set(molecules))
    n = len(keys)
    adjacency = np.eye(n, dtype=int)
    pos = {k: i for i, k in enumerate(keys)}

    if n > 1 and shutil.which("USalign") is None:
        import warnings

        warnings.warn(
            "USalign executable not found on PATH; skipping 3D structural clustering and falling back to sequence identity only.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif n > 1:
        # Filter to molecules with non-empty PDB files so a 0-atom PDB never aborts a chunk.
        pdb_keys = [
            k
            for k in keys
            if (Path(molecule_dir) / f"{k}.pdb").is_file()
            and "ATOM  " in (Path(molecule_dir) / f"{k}.pdb").read_text()
        ]
        # Order longest chains first; split large chains' target lists across workers so
        # ultra-long rRNAs (16S/23S) do not bottleneck on a single CPU core.
        ordered = sorted(pdb_keys, key=lambda k: (-len(molecule_seqs[k]), k))
        workers = max(1, int(n_jobs))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tasks = []
            task_id = 0
            for idx in range(len(ordered) - 1):
                query_key = ordered[idx]
                targets = ordered[idx + 1 :]
                if workers > 1 and len(molecule_seqs[query_key]) >= 500 and len(targets) > workers:
                    chunk_sz = max(1, (len(targets) + workers - 1) // workers)
                    chunks = [targets[s : s + chunk_sz] for s in range(0, len(targets), chunk_sz)]
                else:
                    chunks = [targets]
                for chunk in chunks:
                    list_file = tmp_path / f"list_{task_id}.txt"
                    list_file.write_text("\n".join(f"{t}.pdb" for t in chunk) + "\n")
                    tasks.append((query_key, list_file))
                    task_id += 1

            def _run_one(item):
                query_key, list_file = item
                res = subprocess.run(
                    [
                        "USalign",
                        "-dir1",
                        f"{molecule_dir}/",
                        str(list_file),
                        str(Path(molecule_dir) / f"{query_key}.pdb"),
                        "-mol",
                        "RNA",
                        "-outfmt",
                        "2",
                    ],
                    capture_output=True,
                    text=True,
                )
                return list(parse_usalign(res.stdout)) if res.returncode == 0 else []

            all_rows = []
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_run_one, t) for t in tasks]
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc="molecule US-align",
                        disable=n < 20,
                    ):
                        all_rows.append(fut.result())
            else:
                all_rows = [
                    _run_one(t) for t in tqdm(tasks, total=len(tasks), desc="molecule US-align", disable=n < 20)
                ]

            for rows in all_rows:
                for a, b, tm1, tm2 in rows:
                    if a not in pos or b not in pos:
                        continue
                    la, lb = len(molecule_seqs[a]), len(molecule_seqs[b])
                    short_tm = tm1 if la <= lb else tm2
                    long_tm = tm2 if la <= lb else tm1
                    if long_tm >= molecule_tm or (min(la, lb) >= fragment_min_len and short_tm >= fragment_tm):
                        adjacency[pos[a], pos[b]] = adjacency[pos[b], pos[a]] = 1

    if n > 1 and molecule_seq_identity is not None:
        aln_engine = aligner or make_rna_aligner()
        for ia, a in enumerate(keys):
            for b in keys[ia + 1 :]:
                if a.startswith("rRNA_") or b.startswith("rRNA_") or adjacency[pos[a], pos[b]]:
                    continue
                sa, sb = molecule_seqs[a], molecule_seqs[b]
                short, long_ = sorted((len(sa), len(sb)))
                if short < seq_link_min_len or short / long_ < seq_link_min_ratio:
                    continue
                aln = aln_engine.align(sa, sb)[0]
                identity = sum(sa[q] == sb[t] for q, t in aligned_positions(aln))
                if identity / short >= molecule_seq_identity:
                    adjacency[pos[a], pos[b]] = adjacency[pos[b], pos[a]] = 1

    _, labels = connected_components(adjacency, directed=False)
    names = {labels[i]: k for i, k in enumerate(keys) if k.startswith("rRNA_")}
    return {k: names.get(labels[i], f"mol_{labels[i]}") for i, k in enumerate(keys)}


def group_overlapping_sites(
    graphs: Sequence[nx.Graph],
    indices: Sequence[int],
    min_jaccard: float = 0.0,
    strict_gt: bool = True,
) -> list[list[int]]:
    """Partition ``indices`` into transitive connected components of overlapping ``site_positions``."""
    m = len(indices)
    if m <= 1:
        return [list(indices)] if m == 1 else []
    overlap = np.eye(m, dtype=int)
    for a in range(m):
        pos_a = graphs[indices[a]].graph["site_positions"]
        for b in range(a):
            j = jaccard(pos_a, graphs[indices[b]].graph["site_positions"])
            if (j > min_jaccard) if strict_gt else (j >= min_jaccard):
                overlap[a, b] = overlap[b, a] = 1
    _, comp = connected_components(overlap, directed=False)
    groups = collections.defaultdict(list)
    for a, c in enumerate(comp):
        groups[c].append(indices[a])
    return list(groups.values())


def resolve_ccd_smiles(
    code: str,
    ccd_cache: dict[str, str],
    canonicalizer: Callable[[Optional[str]], Optional[str]],
    graph_l2s: Optional[dict] = None,
    fetch_rcsb: bool = True,
    failed_cache: Optional[set[str]] = None,
) -> Optional[str]:
    """Resolve PDB CCD 3-letter code to canonical SMILES via cache -> graph -> RCSB API."""
    code_u = code.upper()
    if code_u in ccd_cache:
        return ccd_cache[code_u]
    raw = (graph_l2s or {}).get(code) or (graph_l2s or {}).get(code_u)
    can = canonicalizer(raw)
    if can is not None:
        ccd_cache[code_u] = can
        return can
    if fetch_rcsb and (failed_cache is None or code_u not in failed_cache):
        can = canonicalizer(get_smiles_from_rcsb(code_u))
        if can is not None:
            ccd_cache[code_u] = can
            return can
        if failed_cache is not None:
            failed_cache.add(code_u)
    return None
