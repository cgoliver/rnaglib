"""Inverse Folding task definitions"""

import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score
from tqdm import tqdm

from rnaglib.dataset import RNADataset
from rnaglib.dataset_transforms import CDHitComputer, RedundancyRemover
from rnaglib.dataset_transforms import ClusterSplitter, NameSplitter
from rnaglib.encoders import BoolEncoder, NucleotideEncoder
from rnaglib.tasks import ResidueClassificationTask
from rnaglib.transforms import ChainFilter, ConnectedComponentPartition, DummyAnnotator, FeaturesComputer
from rnaglib.config.data_release import TASKS_DATA_VERSION
from rnaglib.utils.graph_io import get_default_download_dir
from rnaglib.utils.misc import filter_cif_with_res


def _dump_and_validate_cif(spec: tuple, structures_path: Path, tmpdir: str) -> str | None:
    """Filter an RNA's mmCIF to its graph residues and verify US-align can parse it."""
    gname, pdbid, reslist = spec
    cif_path = structures_path / f"{pdbid}.cif"
    out_cif = os.path.join(tmpdir, f"{gname}.cif")
    try:
        filter_cif_with_res(cif_path, reslist, out_cif)
    except Exception:
        return None
    if not os.path.exists(out_cif) or os.path.getsize(out_cif) < 100:
        return None
    chk = subprocess.run(
        ["USalign", out_cif, out_cif, "-mol", "RNA", "-ter", "1", "-mm", "1", "-outfmt", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    if chk.returncode != 0 or len(chk.stdout.splitlines()) < 2:
        return None
    return gname


def _two_tier_usalign_similarity(
    tm_long: np.ndarray,
    tm_short: np.ndarray,
    lengths: np.ndarray,
    molecule_tm: float = 0.5,
    fragment_tm: float = 0.7,
    fragment_min_len: int = 20,
) -> np.ndarray:
    """Combine longer- and shorter-chain normalized TM-scores via a two-tier rule.

    Two RNAs satisfy ``sim_eff >= molecule_tm`` if and only if either:
      * ``tm_long >= molecule_tm`` (global fold similarity normalized by the longer chain), or
      * ``min(len_i, len_j) >= fragment_min_len`` and ``tm_short >= fragment_tm``
        (strict fragment/subdomain containment, preventing short A-form helices from chaining
        unrelated folds via single-linkage percolation).
    """
    tm_long = np.nan_to_num(np.asarray(tm_long, dtype=np.float64), nan=0.0)
    tm_short = np.nan_to_num(np.asarray(tm_short, dtype=np.float64), nan=0.0)
    sim_eff = tm_long.copy()
    min_len = np.minimum(lengths[:, None], lengths[None, :])
    frag_mask = (min_len >= fragment_min_len) & (tm_short >= fragment_tm)
    if np.any(frag_mask):
        denom = max(1e-8, 1.0 - fragment_tm)
        mapped = molecule_tm + (tm_short - fragment_tm) * (1.0 - molecule_tm) / denom
        sim_eff = np.where(frag_mask, np.maximum(sim_eff, np.clip(mapped, molecule_tm, 1.0)), sim_eff)
    np.fill_diagonal(sim_eff, 1.0)
    return np.clip(sim_eff, 0.0, 1.0)


class InverseFolding(ResidueClassificationTask):
    """RNA design task, taking as input the structures with the identity of the residues masked and trying to find it back

    Task type: multi-class classification
    Task level: residue-level

    :param tuple[int] size_thresholds: range of RNA sizes to keep in the task dataset (default (15, 300))
    :param graph_path: optional path to local RNA graphs directory
    :param float molecule_tm: TM-score threshold (normalized by the longer chain) for linking global folds (default 0.5)
    :param float fragment_tm: TM-score threshold (normalized by the shorter chain) for linking subdomains/fragments (default 0.7)
    :param int fragment_min_len: minimum chain length required to apply ``fragment_tm`` linking (default 20)
    :param int n_jobs: parallel workers for CIF filtering and US-align batching (default -1, all available CPUs)
    """
    target_var = "nt_code"  # in rna graph
    input_var = "dummy"  # should be dummy variable
    nucs = ["A", "C", "G", "U"]
    name = "rna_if"
    default_metric = "accuracy"
    version = TASKS_DATA_VERSION

    def __init__(
        self,
        size_thresholds=(15, 300),
        graph_path=None,
        molecule_tm: float = 0.5,
        fragment_tm: float = 0.7,
        fragment_min_len: int = 20,
        n_jobs: int = -1,
        **kwargs,
    ):
        meta = {"multi_label": False}
        self.graph_path = graph_path
        self.molecule_tm = molecule_tm
        self.fragment_tm = fragment_tm
        self.fragment_min_len = fragment_min_len
        self.n_jobs = n_jobs
        super().__init__(additional_metadata=meta, size_thresholds=size_thresholds, **kwargs)

    @property
    def default_splitter(self):
        """Returns the splitting strategy to be used for this specific task. Uses structural clustering
        with the two-tier US-align similarity matrix computed in :meth:`post_process`
        (``long_tm >= molecule_tm`` or ``min_len >= fragment_min_len and short_tm >= fragment_tm``).

        :return: the default splitter to be used for the task
        :rtype: Splitter
        """
        return ClusterSplitter(distance_name="USalign", similarity_threshold=self.molecule_tm)

    def process(self) -> RNADataset:
        """"
        Creates the task-specific dataset.

        :return: the task-specific dataset
        :rtype: RNADataset
        """
        print(">>> RNA_IF process")
        # Define your transforms
        annotate_rna = DummyAnnotator()
        connected_components_partition = ConnectedComponentPartition()

        # Run through database, applying our filters
        dataset = RNADataset(dataset_path=self.graph_path, in_memory=self.in_memory, redundancy="all", debug=self.debug, version=self.version)
        all_rnas = []
        os.makedirs(self.dataset_path, exist_ok=True)
        for i, rna in tqdm(enumerate(dataset), total=len(dataset)):
            for rna_connected_component in connected_components_partition(rna):
                if self.size_thresholds is not None and not self.size_filter.forward(rna_connected_component):
                    continue
                rna = annotate_rna(rna_connected_component)["rna"]
                self.add_rna_to_building_list(all_rnas=all_rnas, rna=rna)
        dataset = self.create_dataset_from_list(all_rnas)
        return dataset

    def _resolve_n_jobs(self) -> int:
        slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm_cpus and slurm_cpus.isdigit():
            avail = max(1, int(slurm_cpus))
        elif hasattr(os, "sched_getaffinity"):
            avail = max(1, len(os.sched_getaffinity(0)))
        else:
            avail = max(1, os.cpu_count() or 1)
        if self.n_jobs is None or self.n_jobs == -1:
            return avail
        if self.n_jobs < -1:
            return max(1, avail + 1 + self.n_jobs)
        return max(1, self.n_jobs)

    def _compute_two_tier_usalign(self, dataset: RNADataset) -> RNADataset:
        """Compute pairwise US-align distances in parallel block batch mode using the two-tier
        normalization rule (longer-chain TM >= ``molecule_tm``, or shorter-chain TM >= ``fragment_tm``
        for chains of length >= ``fragment_min_len``).
        """
        n = len(dataset)
        if n <= 1:
            dataset.add_distance("USalign", np.zeros((n, n), dtype=np.float64))
            return dataset

        if shutil.which("USalign") is None:
            raise FileNotFoundError(
                "USalign executable not found on PATH. Install USalign to compute structural distances for InverseFolding."
            )

        n_workers = self._resolve_n_jobs()
        structures_path = Path(get_default_download_dir()) / "structures"

        # Single pass over dataset[i] to avoid redundant disk JSON loads and featurization
        names = []
        lengths = np.empty(n, dtype=int)
        dump_specs = []
        for i in range(n):
            g = dataset[i]["rna"]
            names.append(g.name)
            lengths[i] = g.number_of_nodes()
            reslist = []
            for nd in g.nodes():
                _, chain, pos = nd.split(".")
                icode = pos[-1] if not pos[-1].isdigit() else ""
                reslist.append((chain, int(pos[:-1] if icode else pos), icode))
            dump_specs.append((g.name, g.graph["pdbid"].lower(), reslist))
        name_to_idx = {nm: i for i, nm in enumerate(names)}

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_prefix = os.path.join(tmpdir, "")
            dump_workers = min(n_workers, len(dump_specs))
            dumped = Parallel(n_jobs=dump_workers)(
                delayed(_dump_and_validate_cif)(sp, structures_path, tmpdir) for sp in dump_specs
            )
            valid_names = [nm for nm in dumped if nm is not None]
            if len(valid_names) == 0:
                raise RuntimeError(
                    f"No valid USalign-parseable mmCIF structures found in {structures_path} for InverseFolding "
                    f"(0/{n} RNAs passed validation)."
                )
            if len(valid_names) == 1:
                print(f"WARNING: Two-tier USalign dropped {n - 1} unalignable RNAs (1/{n} kept).")
                keep_idx = [name_to_idx[valid_names[0]]]
                dataset = dataset.subset(list_of_ids=keep_idx)
                dataset.add_distance("USalign", np.zeros((1, 1), dtype=np.float64))
                return dataset

            n_blocks = min(16, max(1, len(valid_names) // 50))
            blocks = [valid_names[i::n_blocks] for i in range(n_blocks)]
            block_pairs = [(blocks[a], blocks[b], a == b) for a in range(n_blocks) for b in range(a, n_blocks)]

            def _parse_usalign_out(stdout: str):
                entries = []
                for line in stdout.splitlines():
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) < 10:
                        continue
                    i = name_to_idx.get(Path(parts[0].split(":")[0]).stem)
                    j = name_to_idx.get(Path(parts[1].split(":")[0]).stem)
                    if i is None or j is None or i == j:
                        continue
                    t1v, t2v = float(parts[2]), float(parts[3])
                    if not (np.isfinite(t1v) and np.isfinite(t2v)):
                        continue
                    l1, l2 = int(parts[8]), int(parts[9])
                    if l1 < l2:
                        s_tm, l_tm = t1v, t2v
                    elif l1 > l2:
                        s_tm, l_tm = t2v, t1v
                    else:
                        l_tm, s_tm = min(t1v, t2v), max(t1v, t2v)
                    entries.append((i, j, l_tm, s_tm))
                return entries

            def _run_subblock(blk_a: list[str], blk_b: list[str], is_diag: bool, tag: str) -> list[tuple]:
                if not blk_a or not blk_b or (is_diag and len(blk_a) < 2):
                    return []
                if is_diag:
                    fa = os.path.join(tmpdir, f"blk_{tag}.txt")
                    Path(fa).write_text("\n".join(f"{nm}.cif" for nm in blk_a) + "\n")
                    cmd = [
                        "USalign", "-dir", tmpdir_prefix, fa,
                        "-mol", "RNA", "-ter", "1", "-mm", "1", "-outfmt", "2",
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    os.unlink(fa)
                else:
                    fa = os.path.join(tmpdir, f"blk_{tag}_a.txt")
                    fb = os.path.join(tmpdir, f"blk_{tag}_b.txt")
                    Path(fa).write_text("\n".join(f"{nm}.cif" for nm in blk_a) + "\n")
                    Path(fb).write_text("\n".join(f"{nm}.cif" for nm in blk_b) + "\n")
                    cmd = [
                        "USalign", "-dir1", tmpdir_prefix, fa,
                        "-dir2", tmpdir_prefix, fb,
                        "-mol", "RNA", "-ter", "1", "-mm", "1", "-outfmt", "2",
                    ]
                    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    os.unlink(fa)
                    os.unlink(fb)

                if res.returncode == 0:
                    return _parse_usalign_out(res.stdout)

                # If USalign aborted mid-block (e.g. pairwise "No assignable chain"), bisect so no other pairs are lost
                if is_diag:
                    if len(blk_a) <= 2:
                        return _parse_usalign_out(res.stdout)
                    mid = len(blk_a) // 2
                    left, right = blk_a[:mid], blk_a[mid:]
                    return (
                        _run_subblock(left, left, True, f"{tag}L")
                        + _run_subblock(right, right, True, f"{tag}R")
                        + _run_subblock(left, right, False, f"{tag}X")
                    )
                if len(blk_a) == 1 and len(blk_b) == 1:
                    return _parse_usalign_out(res.stdout)
                if len(blk_a) >= len(blk_b):
                    mid = len(blk_a) // 2
                    return (
                        _run_subblock(blk_a[:mid], blk_b, False, f"{tag}A0")
                        + _run_subblock(blk_a[mid:], blk_b, False, f"{tag}A1")
                    )
                mid = len(blk_b) // 2
                return (
                    _run_subblock(blk_a, blk_b[:mid], False, f"{tag}B0")
                    + _run_subblock(blk_a, blk_b[mid:], False, f"{tag}B1")
                )

            tm_long = np.zeros((n, n), dtype=np.float64)
            tm_short = np.zeros((n, n), dtype=np.float64)
            np.fill_diagonal(tm_long, 1.0)
            np.fill_diagonal(tm_short, 1.0)
            has_any = np.zeros(n, dtype=bool)

            indexed_pairs = [(idx, bp[0], bp[1], bp[2]) for idx, bp in enumerate(block_pairs)]
            exec_workers = min(n_workers, len(indexed_pairs))
            with ThreadPoolExecutor(max_workers=exec_workers) as pool:
                for entries in tqdm(
                    pool.map(lambda item: _run_subblock(item[1], item[2], item[3], str(item[0])), indexed_pairs),
                    total=len(indexed_pairs),
                    desc="USalign blocks",
                ):
                    for i, j, l_tm, s_tm in entries:
                        tm_long[i, j] = tm_long[j, i] = l_tm
                        tm_short[i, j] = tm_short[j, i] = s_tm
                        has_any[i] = True
                        has_any[j] = True

        keep_idx = np.where(has_any)[0].tolist()
        if not keep_idx:
            raise RuntimeError(
                f"Two-tier USalign produced no valid pairwise alignments across {len(valid_names)}/{n} RNAs."
            )
        if len(keep_idx) < n:
            print(
                f"WARNING: Two-tier USalign dropped {n - len(keep_idx)} unalignable RNAs "
                f"({len(keep_idx)}/{n} kept)."
            )
            dataset = dataset.subset(list_of_ids=keep_idx)

        sub_long = tm_long[np.ix_(keep_idx, keep_idx)]
        sub_short = tm_short[np.ix_(keep_idx, keep_idx)]
        sub_lengths = lengths[keep_idx]
        sim_eff = _two_tier_usalign_similarity(
            sub_long,
            sub_short,
            sub_lengths,
            molecule_tm=self.molecule_tm,
            fragment_tm=self.fragment_tm,
            fragment_min_len=self.fragment_min_len,
        )
        dataset.add_distance("USalign", 1.0 - sim_eff)
        return dataset

    def post_process(self):
        """The task-specific post processing steps to remove sequence redundancy and compute
        two-tier US-align structural distances used by the splitter.
        """
        print(">>> RNA_IF post")
        cd_hit_computer = CDHitComputer(similarity_threshold=0.99)
        cd_hit_rr = RedundancyRemover(distance_name="cd_hit", threshold=0.9)
        self.dataset = cd_hit_computer(self.dataset)
        if self.redundancy_removal:
            self.dataset = cd_hit_rr(self.dataset)

        self.dataset = self._compute_two_tier_usalign(self.dataset)
        if not self.in_memory and getattr(self.dataset, "dataset_path", None) is not None:
            ds_path = Path(self.dataset.dataset_path)
            for p in ds_path.iterdir():
                if p.is_file() and p.stem not in self.dataset.all_rnas:
                    p.unlink()
            self.dataset.save_distances()

    def get_task_vars(self) -> FeaturesComputer:
        """Specifies the `FeaturesComputer` object of the tasks which defines the features which have to be added to the RNAs
        (graphs) and nucleotides (graph nodes)
        
        :return: the features computer of the task
        :rtype: FeaturesComputer
        """
        return FeaturesComputer(
            nt_features=self.input_var,
            nt_targets=self.target_var,
            custom_encoders={
                self.input_var: BoolEncoder(),
                self.target_var: NucleotideEncoder(),
            },
        )

    def compute_one_metric(self, preds, unfiltered_preds, probs, labels, unfiltered_labels):
        # Calculate metrics only on standard nucleotides
        # Note that accuracy is equivalent to sequence recovery rate
        one_metric = {
            "accuracy": accuracy_score(labels, preds),
            "mcc": matthews_corrcoef(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "weighted_f1": f1_score(labels, preds, average="weighted"),
            # Calculate coverage (percentage of predictions that are standard nucleotides)
            "coverage": (unfiltered_preds != 0).mean(),
            # Add non-standard nucleotide statistics
            "non_standard_ratio": (unfiltered_labels == 0).mean(),
        }

        # Only calculate AUC for standard nucleotides, don't forget to offset i
        for i, nuc in enumerate(self.nucs):
            binary_labels = labels == i + 1
            binary_probs = probs[:, i + 1]
            binary_preds = preds == i + 1
            try:
                one_metric[f"auc_{nuc}"] = roc_auc_score(binary_labels, binary_probs)
                one_metric[f"f1_{nuc}"] = f1_score(binary_labels, binary_preds)
            except ValueError:
                one_metric[f"auc_{nuc}"] = float("nan")
                one_metric[f"f1_{nuc}"] = float("nan")
        # Add average AUC
        valid_aucs = [v for k, v in one_metric.items() if k.startswith("auc_") and not np.isnan(v)]
        one_metric["mean_auc"] = np.mean(valid_aucs) if valid_aucs else float("nan")
        return one_metric

    def compute_metrics(self, all_preds, all_probs, all_labels):
        """Evaluate model performance on nucleotide prediction task.

        Returns:
            dict: Dictionary containing metrics including loss if criterion provided

        Note: Label 0 represents non-standard/unknown nucleotides and is excluded
        from performance metrics to focus on ACGU prediction quality.
        """
        # Some metrics are computed only on standard nucleotides
        # Compute filtered versions of the predictions
        filtered_all_preds, filtered_all_probs, filtered_all_labels = [], [], []
        for pred, prob, label in zip(all_preds, all_probs, all_labels, strict=False):
            valid_mask = label != 0
            if len(valid_mask) > 0:
                filt_pred = pred[valid_mask]
                filt_prob = prob[valid_mask]
                filt_label = label[valid_mask]
                filtered_all_preds.append(filt_pred)
                filtered_all_probs.append(filt_prob)
                filtered_all_labels.append(filt_label)

        # Here we have a list of preds [(n1,), (n2,)...] for each residue in each RNA
        # Either compute the overall flattened results, or aggregate by system
        sorted_keys = []
        metrics = []
        for pred, filt_pred, prob, label, filt_label in zip(
                all_preds,
                filtered_all_preds,
                all_probs,
                all_labels,
                filtered_all_labels,
                strict=False,
        ):
            # Can't compute metrics over just one class
            if len(np.unique(label)) == 1:
                continue
            one_metric = self.compute_one_metric(pred, filt_pred, prob, label, filt_label)
            metrics.append([v for k, v in sorted(one_metric.items())])
            # metrics.append(np.array([v for k, v in sorted(one_metric.items())]))
            sorted_keys = sorted(one_metric.keys())
        metrics = np.array(metrics)
        mean_metrics = np.nanmean(metrics, axis=0)
        metrics = {k: v for k, v in zip(sorted_keys, mean_metrics, strict=False)}

        # Get the flattened result, renamed to include "global"
        filtered_all_preds = np.concatenate(filtered_all_preds)
        all_preds = np.concatenate(all_preds)
        filtered_all_probs = np.concatenate(filtered_all_probs)
        all_labels = np.concatenate(all_labels)
        filtered_all_labels = np.concatenate(filtered_all_labels)
        global_metrics = self.compute_one_metric(
            filtered_all_preds,
            all_preds,
            filtered_all_probs,
            filtered_all_labels,
            all_labels,
        )
        metrics_global = {f"global_{k}": v for k, v in global_metrics.items()}
        metrics.update(metrics_global)

        # Add confusion matrix (including non-standard nucleotides)
        cm = confusion_matrix(all_labels, all_preds)
        metrics["confusion_matrix"] = cm.tolist()
        return metrics


class gRNAde(InverseFolding):
    """This class is a subclass of InverseFolding and is used to train a model on the gRNAde dataset.
    
    Task type: multi-class classification
    Task level: residue-level

    :param tuple[int] size_thresholds: range of RNA sizes to keep in the task dataset(default (15, 500))
    """

    # everything is inherited except for process and splitter.
    name = "rna_if_bench"

    def __init__(self, size_thresholds=(15, 300), **kwargs):
        self.splits = {
            # Use sets instead of lists for chains since order doesn't matter
            "pdb_to_chain_train": defaultdict(set),
            "pdb_to_chain_test": defaultdict(set),
            "pdb_to_chain_val": defaultdict(set),
            "pdb_to_chain_all": defaultdict(set),
            "pdb_to_chain_all_single": defaultdict(set),
        }
        # Populate the structure
        data_dir = Path(os.path.dirname(os.path.abspath(__file__))) / "data"
        for split in ["train", "test", "val"]:
            file_path = data_dir / f"{split}_ids_das.txt"
            with open(file_path) as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    pdb_id = line.split("_")[0].lower()
                    chain = line.split("_")[-1]
                    chain_components = list(chain.split("-"))

                    # Using update for sets automatically handles duplicates
                    self.splits[f"pdb_to_chain_{split}"][pdb_id].add(chain)
                    self.splits["pdb_to_chain_all"][pdb_id].add(chain)
                    self.splits["pdb_to_chain_all_single"][pdb_id].update(chain_components)
        super().__init__(size_thresholds=size_thresholds, **kwargs)

    @property
    def default_splitter(self):
        """Returns the splitting strategy to be used for this specific task. In this case, an ad hoc splitter is being applied to match the train, val and test splits used in gRNAde.

        :return: the default splitter to be used for the task
        :rtype: Splitter
        """
        train_names = [
            f"{pdb.lower()}_{chain}"
            for pdb in self.splits["pdb_to_chain_train"]
            for chain in self.splits["pdb_to_chain_train"][pdb]
        ]

        val_names = [
            f"{pdb.lower()}_{chain}"  # .upper()
            for pdb in self.splits["pdb_to_chain_val"]
            for chain in self.splits["pdb_to_chain_val"][pdb]
        ]

        test_names = [
            f"{pdb.lower()}_{chain}"  # .upper()
            for pdb in self.splits["pdb_to_chain_test"]
            for chain in self.splits["pdb_to_chain_test"][pdb]
        ]

        return NameSplitter(train_names, val_names, test_names)

    def process(self) -> RNADataset:
        """"
        Creates the task-specific dataset.

        :return: the task-specific dataset
        :rtype: RNADataset
        """
        pdb_to_single_chains = {
            pdb.lower(): [chain for chain in self.splits["pdb_to_chain_all_single"][pdb]]
            for pdb in self.splits["pdb_to_chain_all_single"]
        }

        chain_filter = ChainFilter(pdb_to_single_chains)
        annote_dummy = DummyAnnotator()

        # Initialize dataset with in_memory=False to avoid loading everything at once
        rna_ids = list(pdb_to_single_chains.keys())
        source_dataset = RNADataset(rna_id_subset=rna_ids, redundancy="all", in_memory=False, debug=self.debug, version=self.version)

        all_rnas = []
        os.makedirs(self.dataset_path, exist_ok=True)

        for rna in tqdm(source_dataset):
            if chain_filter.forward(rna):
                rna = annote_dummy(rna)
                base_graph = rna["rna"]
                pdb = base_graph.name
                for chain in self.splits["pdb_to_chain_all"][pdb]:
                    chain_components = set(chain.split("-"))
                    selected_nodes = [node for node in base_graph.nodes() if node.split(".")[1] in chain_components]
                    selected_chains = base_graph.copy().subgraph(selected_nodes)
                    selected_chains.name = f"{pdb.lower()}_{chain}"
                    self.add_rna_to_building_list(all_rnas=all_rnas, rna=selected_chains)
        dataset = self.create_dataset_from_list(all_rnas)
        return dataset

    def post_process(self):
        print("gRNAde post process")
