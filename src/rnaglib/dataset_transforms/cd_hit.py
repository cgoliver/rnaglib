from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix

from rnaglib.algorithms import get_sequences
from rnaglib.dataset_transforms import DistanceComputer
from rnaglib.utils import cdhit_wrapper


class CDHitComputer(DistanceComputer):
    def __init__(
            self,
            similarity_threshold: float = 0.9,
            **kwargs,
    ):
        self.similarity_threshold = similarity_threshold
        super().__init__(name="cd_hit", **kwargs)

    def forward(self, dataset) -> tuple[np.array, list]:
        """Computes sequence similarity between all pairs of RNAs.

        To deal with multi-chain RNAs we cluster all chains independently
        using CD-Hit. For a given pair of multi-chained RNAs, their overall similarity score
        is given by the Tanimoto coefficient of the sets of clusters assigned to each of the RNA's chains.

        :param dataset: RNA dataset to compute similarity over.
        :returns np.array: Array of pairwise similarities in order of given dataset.
        """
        # prepare input for CD-Hit. One entry per consecutive chunk in sequence.
        ids, sequences = [], []
        for idx, rna in enumerate(dataset):
            # Each chunk get a unique ID, starting with the "idx" of the corresponding RNA
            seqs = get_sequences(rna["rna"], longest_only=False, min_size_return=5, verbose=False)
            ids.extend([f"{idx}-{seq_id.replace('.', '-')}" for seq_id, (seq, _) in seqs.items()], )
            sequences.extend([seq for _, (seq, _) in seqs.items()])

        # For each chunk, get its cluster affectation
        ids_to_cluster, cluster_to_ids = cdhit_wrapper(ids, sequences, sim_thresh=self.similarity_threshold)

        # Group together chunks coming from one RNA
        # TODO: this should be a Counter
        idx_to_clusters = defaultdict(set)
        idxs = set()
        for seq_id, cluster_id in ids_to_cluster.items():
            idx = seq_id.split("-")[0]
            idxs.add(int(idx))
            idx_to_clusters[int(idx)].add(cluster_id)
        idxs = sorted(idxs)

        # Compute RNA-level pairwise Tanimoto (Jaccard) similarity:
        #   sim[i, j] = |S_i ∩ S_j| / |S_i ∪ S_j| = |S_i ∩ S_j| / (|S_i| + |S_j| - |S_i ∩ S_j|)
        # Represent each RNA's cluster set S_i as a row in a binary sparse incidence matrix
        # M of shape (n_rnas, n_clusters) where M[i, c] = 1 iff RNA i belongs to cluster c.
        # Then (M @ M.T)[i, j] = |S_i ∩ S_j| and deg[i] = M.sum(axis=1)[i] = |S_i|.
        n_rnas = len(idxs)
        cluster_to_col = {}
        rows, cols = [], []
        for row_idx, rna_idx in enumerate(idxs):
            for cid in idx_to_clusters[rna_idx]:
                col = cluster_to_col.get(cid)
                if col is None:
                    col = len(cluster_to_col)
                    cluster_to_col[cid] = col
                rows.append(row_idx)
                cols.append(col)

        if n_rnas > 0 and cluster_to_col:
            M = csr_matrix(
                (np.ones(len(rows), dtype=np.float64), (rows, cols)),
                shape=(n_rnas, len(cluster_to_col)),
            )
            inter = (M @ M.T).toarray()                  # |S_i ∩ S_j|
            deg = np.asarray(M.sum(axis=1)).ravel()      # |S_i|
            denom = deg[:, None] + deg[None, :] - inter  # |S_i ∪ S_j|
            sim_mat = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
            np.fill_diagonal(sim_mat, 1.0)
        else:
            sim_mat = np.eye(n_rnas, dtype=np.float64)

        keep_dataset_names = [dataset.all_rnas.inv[i] for i in idxs] if len(idxs) != len(dataset) \
            else list(dataset.all_rnas)
        return sim_mat, keep_dataset_names
