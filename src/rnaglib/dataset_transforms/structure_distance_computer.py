import os
import itertools
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from .distance_computer import DistanceComputer
from rnaglib.utils import (
    US_align_wrapper,
    rna_align_wrapper,
    clean_mmcif,
)
from rnaglib.utils.misc import filter_cif_with_res
from rnaglib.utils.graph_io import get_default_download_dir


def _run_usalign_block(
    tmpdir: str,
    names_a: list[str],
    names_b: list[str],
    tag: str,
    is_diag: bool = False,
) -> list[tuple[str, str, float]]:
    """Run USalign in batch mode (``-mm 1 -ter 1 -outfmt 2``) on one or two name lists.

    Diagonal blocks (``is_diag=True``) invoke ``USalign -dir`` so only upper-triangular
    pairs ``(i < j)`` are evaluated—avoiding redundant self- and reverse-order alignments
    and preserving strict parity with pairwise ``itertools.combinations``. Recursively
    bisects on non-zero exit codes so a single malformed CIF never discards valid pairs,
    falling back to pairwise ``US_align_wrapper`` for 1x1 off-diagonal pairs.
    """
    if not names_a or not names_b:
        return []
    if is_diag:
        if len(names_a) < 2:
            return []
        list_a = os.path.join(tmpdir, f"list_{tag}.txt")
        with open(list_a, "w") as fa:
            fa.write("\n".join(f"{n}.cif" for n in names_a) + "\n")
        try:
            res = subprocess.run(
                ["USalign", "-dir", tmpdir + os.sep, list_a, "-mm", "1", "-ter", "1", "-outfmt", "2"],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            try:
                os.unlink(list_a)
            except OSError:
                pass
        if res.returncode != 0:
            if len(names_a) == 2:
                return _run_usalign_block(tmpdir, [names_a[0]], [names_a[1]], f"{tag}p", is_diag=False)
            mid = len(names_a) // 2
            left, right = names_a[:mid], names_a[mid:]
            return (
                _run_usalign_block(tmpdir, left, left, f"{tag}L", is_diag=True)
                + _run_usalign_block(tmpdir, right, right, f"{tag}R", is_diag=True)
                + _run_usalign_block(tmpdir, left, right, f"{tag}X", is_diag=False)
            )
    else:
        if len(names_a) == 1 and len(names_b) == 1:
            a, b = names_a[0], names_b[0]
            if a == b:
                return [(a, b, 1.0)]
            val = US_align_wrapper(os.path.join(tmpdir, f"{a}.cif"), os.path.join(tmpdir, f"{b}.cif"))
            return [(a, b, float(val))] if val is not None and np.isfinite(val) else []

        list_a = os.path.join(tmpdir, f"list_{tag}_a.txt")
        list_b = os.path.join(tmpdir, f"list_{tag}_b.txt")
        with open(list_a, "w") as fa:
            fa.write("\n".join(f"{n}.cif" for n in names_a) + "\n")
        with open(list_b, "w") as fb:
            fb.write("\n".join(f"{n}.cif" for n in names_b) + "\n")
        try:
            res = subprocess.run(
                [
                    "USalign",
                    "-dir1",
                    tmpdir + os.sep,
                    list_a,
                    "-dir2",
                    tmpdir + os.sep,
                    list_b,
                    "-mm",
                    "1",
                    "-ter",
                    "1",
                    "-outfmt",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            for lf in (list_a, list_b):
                try:
                    os.unlink(lf)
                except OSError:
                    pass
        if res.returncode != 0:
            if len(names_a) >= len(names_b) and len(names_a) > 1:
                mid = len(names_a) // 2
                return (
                    _run_usalign_block(tmpdir, names_a[:mid], names_b, f"{tag}L", is_diag=False)
                    + _run_usalign_block(tmpdir, names_a[mid:], names_b, f"{tag}R", is_diag=False)
                )
            mid = len(names_b) // 2
            return (
                _run_usalign_block(tmpdir, names_a, names_b[:mid], f"{tag}l", is_diag=False)
                + _run_usalign_block(tmpdir, names_a, names_b[mid:], f"{tag}r", is_diag=False)
            )

    pairs = []
    for line in res.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 4:
            continue
        try:
            a = Path(fields[0].split(":")[0]).stem
            b = Path(fields[1].split(":")[0]).stem
            tm1 = float(fields[2])
            tm2 = float(fields[3])
        except ValueError:
            continue
        if not (np.isfinite(tm1) and np.isfinite(tm2)):
            continue
        pairs.append((a, b, max(tm1, tm2)))
    return pairs


class StructureDistanceComputer(DistanceComputer):
    """Distance computer computing a structure-based pairwise distance between RNAs from a dataset

    :param str name: the name identifying the distance metric
    :param bool use_substructures: whether to filter cif files of RNAs to remove the residues which are not present in the dataset (default True)
    :param structures_path: path to the directory where the structures are stored (as cif files)
    :param int n_jobs: number of jobs (for parallelization) (if set to -1, use the maximum number of cores)(default -1)
    :param int block_size: number of structures per USalign batch block (default 64)
    """
    def __init__(
        self,
        name: str = "USalign",
        use_substructures: bool = True,
        structures_path: Path = None,
        n_jobs: int = -1,
        block_size: int = 64,
        **kwargs,
    ):
        self.name = name
        self.use_substructures = use_substructures
        self.structures_path = structures_path
        self.n_jobs = n_jobs
        self.block_size = block_size
        super().__init__(name=self.name, **kwargs)

    def forward(self, dataset):
        """Computes pairwise structural similarity between all pairs of RNAs with USalign or RNAalign.
        Note: RNAalign stalls with RNAs > 200 nts.

        :param dataset: RNA dataset to compute similarity over.
        :returns np.array: Array of pairwise similarities in order of given dataset.
        """
        if self.name not in ["RNAalign", "USalign"]:
            raise ValueError("name must be 'RNAalign' or 'USalign'")

        # set default structures dir if a specific directory wasn't specified by the user
        if self.structures_path is None:
            dirname = get_default_download_dir()
            self.structures_path = os.path.join(dirname, "structures")

        n_rnas = len(dataset)
        if n_rnas <= 1:
            return np.ones((n_rnas, n_rnas), dtype=np.float64), [dataset[i]["rna"].name for i in range(n_rnas)]

        cpu_count = os.cpu_count() or 1
        if self.n_jobs < 0:
            n_workers = max(1, cpu_count + 1 + self.n_jobs)
        else:
            n_workers = max(1, self.n_jobs)

        with tempfile.TemporaryDirectory() as tmpdir:
            print("dumping structures...")
            os.makedirs(tmpdir, exist_ok=True)
            all_pdb_path = []
            all_names = []
            for idx, rna in tqdm(enumerate(dataset), total=n_rnas):
                rna_graph = rna["rna"]
                all_names.append(rna_graph.name)
                cif_path = Path(self.structures_path) / f"{rna_graph.graph['pdbid'].lower()}.cif"
                if self.use_substructures:
                    reslist = []
                    for n in rna["rna"].nodes():
                        _, chain, pos = n.split(".")
                        icode = pos[-1] if not pos[-1].isdigit() else ""
                        reslist.append((chain, int(pos[:-1] if icode else pos), icode))
                    new_cif = os.path.join(tmpdir, f"{rna_graph.name}.cif")
                    filter_cif_with_res(cif_path, reslist, new_cif)
                    all_pdb_path.append(new_cif)
                else:
                    clean_path = Path(tmpdir) / f"{rna_graph.name}.cif"
                    clean_mmcif(cif_path, clean_path)
                    all_pdb_path.append(clean_path)

            if self.name == "USalign":
                sim_mat = np.full((n_rnas, n_rnas), np.nan, dtype=np.float64)
                np.fill_diagonal(sim_mat, 1.0)
                name_to_idx = {name: i for i, name in enumerate(all_names)}
                bs = max(1, self.block_size)
                blocks = [all_names[i : i + bs] for i in range(0, n_rnas, bs)]
                block_tasks = [
                    (blocks[bi], blocks[bj], f"{bi}_{bj}", bi == bj)
                    for bi in range(len(blocks))
                    for bj in range(bi, len(blocks))
                ]
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futures = [
                        pool.submit(_run_usalign_block, tmpdir, ba, bb, tag, is_diag)
                        for ba, bb, tag, is_diag in block_tasks
                    ]
                    for fut in tqdm(futures, total=len(futures), desc="USalign blocks"):
                        for a, b, tm in fut.result():
                            ia = name_to_idx.get(a)
                            ib = name_to_idx.get(b)
                            if ia is not None and ib is not None and ia != ib:
                                prev = sim_mat[ia, ib]
                                val = tm if np.isnan(prev) else max(prev, tm)
                                sim_mat[ia, ib] = val
                                sim_mat[ib, ia] = val
            elif self.name == "RNAalign":
                todo = list(itertools.combinations(all_pdb_path, 2))
                sims = Parallel(n_jobs=self.n_jobs)(
                    delayed(rna_align_wrapper)(pdbid1, pdbid2)
                    for pdbid1, pdbid2 in tqdm(todo, total=len(todo), desc="RNAalign")
                )
                sim_mat = np.zeros((n_rnas, n_rnas))
                sim_mat[np.triu_indices(n_rnas, 1)] = sims
                sim_mat += sim_mat.T
                np.fill_diagonal(sim_mat, 1)

        row_nan_count = np.isnan(sim_mat).sum(axis=1)
        # find rnas that failed against all others
        keep_idx = np.where(row_nan_count != sim_mat.shape[0] - 1)[0]
        sim_mat = sim_mat[keep_idx][:, keep_idx]

        keep_set = set(keep_idx.tolist())
        keep_dataset_names = [name for i, name in enumerate(all_names) if i in keep_set]
        return sim_mat, keep_dataset_names
