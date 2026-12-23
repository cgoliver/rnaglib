"""
Functions for comparing node similarity.
"""

import os

from collections import defaultdict, Counter
import itertools
import numpy as np
import pickle
from scipy.optimize import linear_sum_assignment

from rnaglib.config.graph_keys import GRAPH_KEYS, TOOL
from rnaglib.config.build_iso_mat import iso_mat as iso_matrix
from .graphlet_hash import *

script_dir = os.path.dirname(os.path.abspath(__file__))


class SimFunctionNode:

    def __init__(
            self,
            method,
            depth,
            decay=0.5,
            idf=False,
            normalization=None,
            hash_init_path=os.path.join(script_dir, "..", "data", "hashing", "NR_chops_hash.p"),
    ):
        """
        Factory object to compute all node similarities.
        These methods take as input an annotated pair of nodes
        and compare them.

        These methods are detailed in the supplemental of the paper, but include five methods.
        These methods frequently
        rely on the hungarian algorithm, an algorithm that finds optimal matches according to a cost function.

        Three of them compare the edges :

        - R_1 compares the histograms of each ring, possibly with an idf weighting (to emphasize differences in rare edges)

        - R_iso compares each ring with the best matching based on the isostericity values

        - hungarian compares the whole annotation, with the rings being differentiated with an additional 'depth' field.

        Then all the nodes are compared based on isostericity and this depth field.

        Two of them compare the graphlets.
         The underlying idea is that just comparing lists of edges does not constraint the graph structure,
          while the assembling of graphlet does it more (exceptions can be found but for most graphs,
           knowing all graphlets at each depth enables recreating the graph) :

        - R_graphlets works like R_iso except that the isostericity is replaced by the GED

        - graphlet works like the hungarian except that the isostericity is replaced by the GED

        :param method: a string that identifies which of these method to use
        :param depth: The depth to use in the annotations rings
        :param decay: When using rings comparison function, the weight decay of importance based on the depth (the
            closest rings weigh more as they are central to the comparison)
        :param idf: Whether to use IDF weighting on the frequency of labels.
        :param normalization: We experiment with three normalization scheme,
            the basal one is just a division of the score by the maximum value, 'sqrt' denotes using the square root
            of the ratio as a power of the raw value and 'log' uses the log. The underlying idea is that we want to
            put more emphasis on the long matches than on just matching a few nodes
        :param hash_init_path: For the graphlets comparisons, we need to supply a hashing path to be able to store the
            values of ged and reuse them based on the hash.
        """

        POSSIBLE_METHODS = {"R_1", "R_iso", "hungarian", "R_graphlets", "graphlet"}
        assert method in POSSIBLE_METHODS

        self.method = method
        self.depth = depth
        self.decay = decay
        self.normalization = normalization

        self.hash_init_path = hash_init_path

        edge_map = GRAPH_KEYS["edge_map"][TOOL]
        self.edge_map = edge_map

        # Placeholders for the hashing information. We defer its creation into the call of the object for parallel use.
        self.hasher = None
        self.GED_table = defaultdict(dict)
        self.hash_table = {}

        if idf:
            self.idf = GRAPH_KEYS["idf"][TOOL]
        else:
            self.idf = None

        # Precompute float64 lookup tables for fast vectorized R_1 / R_iso / hungarian
        self._n_edge_types = max(edge_map.values()) + 1
        self._iso_f64 = np.asarray(iso_matrix, dtype=np.float64)[:self._n_edge_types, :self._n_edge_types]
        self._idf_vec = np.ones(self._n_edge_types, dtype=np.float64)
        self._r1_idf_vec = np.zeros(self._n_edge_types, dtype=np.float64)
        if self.idf is not None:
            for k_e, idx_e in edge_map.items():
                if k_e in self.idf:
                    w_val = float(self.idf[k_e])
                    self._idf_vec[idx_e] = w_val
                    self._r1_idf_vec[idx_e] = w_val
        self._iso_idf_f64 = self._iso_f64 * np.outer(self._idf_vec, self._idf_vec) if self.idf is not None else self._iso_f64
        max_d = max(depth + 2, 10)
        d_idx = np.arange(max_d)
        self._delta_table = np.exp(-np.abs(d_idx[:, None] - d_idx[None, :]))
        self._decay_weights = [self.decay ** k for k in range(1, depth + 1)]

        if self.method in ["R_1", "R_iso", "R_graphlets"]:
            # depth+1 and -1 term at the end account for skipping the 0th hop in the rings.
            # we increase the size of the geometric sum by 1 and subtract 1 to remove the 0th term.
            self.norm_factor = ((1 - self.decay ** (self.depth + 1)) / (1 - self.decay)) - 1
        else:
            self.norm_factor = 1.0

    def add_hashtable(self, hash_init_path):
        """

        :param hash_init_path: A string with the full path to a pickled hashtable
        :return: None, modify self.
        """
        print(f">>> loading hash table from {hash_init_path}")
        self.hasher, self.hash_table = pickle.load(open(hash_init_path, "rb"))

    def compare(self, rings1, rings2):
        """
        Compares two nodes represented as their rings.

        The edge list for the first hop (centered around a node) is None, so it gets skipped, when we say depth=3,
        we want rings[1:4], hence range(1, depth+1) Need to take this into account for normalization

        (see class constructor)

         :param rings1: A list of rings at each depth. Rings contain a list of node, edge or graphlet information at a
         given distance from a central node.
         :param rings2: Same as above for another node.
         :return: Normalized comparison score between the nodes
        """
        # We only load the hashing table when we make a first computation, a lazy optimization
        if self.method in ["R_ged", "R_graphlets", "graphlet"] and self.hasher is None:
            self.add_hashtable(hash_init_path=self.hash_init_path)

        if self.method == "graphlet":
            return self.graphlet(rings1, rings2)

        if self.method == "hungarian":
            return self.hungarian(rings1, rings2)

        res = 0
        if self.method == "R_graphlets":
            for k in range(0, self.depth):
                value = self.R_graphlets(rings1[k], rings2[k])
                res += self.decay ** (k + 1) * value
        else:
            for k in range(1, self.depth + 1):
                if self.method == "R_1":
                    value = self.R_1(rings1[k], rings2[k])
                else:
                    value = self.R_iso(rings1[k], rings2[k])
                res += self.decay ** k * value
        return res / self.norm_factor

    def normalize(self, unnormalized, max_score):
        """
        We want our normalization to be more lenient to longer matches

        :param unnormalized: a score in [0, max_score]
        :param max_score: the best possible matching score of the sequences we are given
        :return: a score in [0,1]
        """
        if self.normalization == "sqrt":
            power = 1 / (np.sqrt(max_score) / 5)
            return (unnormalized / max_score) ** power
        elif self.normalization == "log":
            power = 1 / (np.log(max_score) + 1)
            return (unnormalized / max_score) ** power
        return unnormalized / max_score

    def get_length(self, ring1, ring2, graphlets=False):
        """
        This is meant to return an adapted 'length' that represents the optimal score obtained when matching all the
        elements in the two rings at hands

         :param rings1: A list of rings at each depth. Rings contain a list of node, edge or graphlet information at a
         given distance from a central node.
         :param rings2: Same as above for another node.
         :param graphlets: Whether we use graphlets instead of edges. Then no isostericity can be used to compute length
        :return: a float that represents the score of a perfect match
        """
        if self.idf is None or graphlets:
            return max(len(ring1), len(ring2))
        else:
            # This is what you obtain when matching all the nodes to themselves
            return max(
                sum([self.idf[node] ** 2 for node in ring1]),
                sum([self.idf[node] ** 2 for node in ring2]),
            )

    @staticmethod
    def delta_indices_sim(i, j, distance=False):
        """
        We need a scoring related to matching different depth nodes.
        Returns a positive score in [0,1]

        :param i: pos of the first node
        :param j: pos of the second node
        :return: A normalized value of their distance (exp(abs(i-j))
        """
        if distance:
            return 1 - np.exp(-abs(i - j))
        return np.exp(-abs(i - j))

    def get_cost_nodes(self, node_i, node_j, bb=False, pos=False):
        """
        Compare two nodes and returns a cost.

        Returns a positive number that has to be negated for minimization

        :param node_i : This either just contains a label to be compared with isostericity, or a tuple that also
        includes distance from the root node
        :param node_j : Same as above
        :param bb : Check if what is being compared is backbone (no isostericity then)
        :param pos: if pos is true, nodes are expected to be (edge label, distance from root) else just a edge label.
        pos is True when used from a comparison between nodes from different rings
        :return: the cost of matching those two nodes
        """
        global iso_matrix

        score = 0
        # If we have distance info, extract it and compute a first component of the score.
        if bb or pos:
            node_i_type, node_i_depth = node_i
            node_j_type, node_j_depth = node_j
            res_distance = SimFunctionNode.delta_indices_sim(node_i_depth, node_j_depth)
            score += res_distance
        else:
            node_i_type = node_i
            node_j_type = node_j

        # If we are not bb, also use isostericity.
        if not bb:
            res_isostericity = iso_matrix[self.edge_map[node_i_type], self.edge_map[node_j_type]]
            score += res_isostericity

        if self.idf is not None:
            return score * self.idf[node_i[0]] * self.idf[node_j[0]]
        else:
            return score

    def R_1(self, ring1, ring2):
        """
        Compute R_1 function over lists of features by counting intersect and normalise by the number

        :param ring1: list of features
        :param ring2: Same as above for other node
        :return: Score
        """
        feat_1 = Counter(ring1)
        feat_2 = Counter(ring2)

        # sometimes ring is empty which throws division by zero error
        if len(feat_1) == 0 and len(feat_2) == 0:
            return 1

        if self.idf:
            num = 0
            den = 0
            minmax = lambda x: (min(x), max(x))
            for e, w in self.idf.items():
                mi, ma = minmax((feat_1[e], feat_2[e]))
                num += w * mi
                den += w * ma
            return num / den

        else:
            diff = feat_1 & feat_2
            hist = feat_1 | feat_2
            return sum(diff.values()) / sum(hist.values())

    def R_iso(self, list1, list2):
        """
        Compute R_iso function over lists of features by matching each ring with
        the hungarian algorithm on the iso values

        We do a separate computation for backbone.

        :param list1: list of features
        :param list2: ''
        :return: Score
        """
        feat_1 = Counter(list1)
        feat_2 = Counter(list2)

        # === First deal with BB ===
        def R_1_like_bb(count1, count2):
            if count1 == 0 == count2:
                return 1
            loc_min, loc_max = min(count1, count2), max(count1, count2)

            return (loc_min / loc_max) ** 1.5

        sim_bb_53 = R_1_like_bb(feat_1["B53"], feat_2["B53"])
        sim_bb_35 = R_1_like_bb(feat_1["B35"], feat_2["B35"])
        sim_bb = (sim_bb_53 + sim_bb_35) / 2

        # === Then deal with NC ===

        # On average the edge rings only have 0.68 edges that are not BB
        # Therefore bruteforcing is acceptable
        nc_list1 = [i for i in list1 if i not in ["B53", "B35"]]
        nc_list2 = [i for i in list2 if i not in ["B53", "B35"]]

        def compare_smooth(ring1, ring2):
            """
            Compare two lists of non backbone

            :param ring1:
            :param ring2:
            :return:
            """
            if len(ring1) == 0 and len(ring2) == 0:
                return 1
            if len(ring1) == 0 or len(ring2) == 0:
                return 0

            # This makes loading go from 0.17 to 2.6
            # cost = np.array(self.get_cost_matrix(ring1, ring2))
            cost = np.array([[self.get_cost_nodes(node_i, node_j) for node_j in ring2] for node_i in ring1])
            cost = -cost
            row_ind, col_ind = linear_sum_assignment(cost)
            unnormalized = -np.array(cost[row_ind, col_ind]).sum()

            length = self.get_length(ring1, ring2)
            return self.normalize(unnormalized, length)

        def compare_brute(ring1, ring2):
            """
            Bruteforce the hungarian problem since it is pretty sparse.
            Test all permutation assignment of the longest list

            :param ring1:
            :param ring2:
            :return:
            """
            if len(ring1) == 0 and len(ring2) == 0:
                return 1
            if len(ring1) == 0 or len(ring2) == 0:
                return 0

            # Get the longest first to permute it to get the exact solution
            if len(ring2) > len(ring1):
                ring1, ring2 = ring2, ring1
            perms = set(itertools.permutations(ring1))
            all_costs = [
                sum([self.get_cost_nodes(perm[i], node_j) for i, node_j in enumerate(ring2)]) for perm in perms
            ]
            unnormalized = max(all_costs)

            length = self.get_length(ring1, ring2)
            return self.normalize(unnormalized, length)

        # This was computed empirically, for small rings, brute is faster, but for longer one, we should get smart
        if len(nc_list1) < 6 and len(nc_list2) < 6:
            sim_non_bb = compare_brute(nc_list1, nc_list2)

        else:
            sim_non_bb = compare_smooth(nc_list1, nc_list2)
        # They do return the same thing :)
        # print(sim_non_bb - sim_non_bb_nobrute)
        # print(time_used, time_used1)
        # global time_res_brute, time_res_smooth
        # time_res_brute[len(nc_list1), len(nc_list2)] += time_brute
        # time_res_smooth[len(nc_list1), len(nc_list2)] += time_smooth

        return (sim_non_bb + sim_bb) / 2

    def hungarian(self, rings1, rings2):
        """
        Compute hungarian function over lists of features by adding a depth field into each ring (based on its index
        in rings). Then we try to match all nodes together, to deal with bulges for instances.

        We do a separate computation for backbone.

        :param list1: list of features
        :param list2: ''
        :return: Score
        """

        def rings_to_lists(rings, depth):
            can, noncan = [], []
            for k in range(1, depth + 1):
                for value in rings[k]:
                    if value in ["B53", "B35"]:
                        can.append((value, k))
                    else:
                        noncan.append((value, k))
            return can, noncan

        def compare_lists(ring1, ring2, bb=False, pos=False):
            if len(ring1) == 0 and len(ring2) == 0:
                return 1
            if len(ring1) == 0 or len(ring2) == 0:
                return 0
            cm = [[self.get_cost_nodes(node_i, node_j, bb=bb, pos=pos) for node_j in ring2] for node_i in ring1]
            # Dont forget the minus for minimization
            cost = -np.array(cm)
            row_ind, col_ind = linear_sum_assignment(cost)
            unnormalized = -np.array(cost[row_ind, col_ind]).sum()
            # If the cost also includes distance information, we need to divide by two
            factor_two = 2 if bb is False and len(ring1[0]) == 2 else 1
            length = self.get_length([node[0] for node in ring1], [node[0] for node in ring2])
            return self.normalize(unnormalized / factor_two, length)

        can1, noncan1 = rings_to_lists(rings1, depth=self.depth)
        can2, noncan2 = rings_to_lists(rings2, depth=self.depth)

        cost_can = compare_lists(can1, can2, bb=True)
        cost_noncan = compare_lists(noncan1, noncan2, bb=False, pos=True)

        return (cost_can + cost_noncan) / 2

    def _k_block_R_1(self, node_rings):
        """Vectorized O(depth * N^2 * E_types) R_1 kernel block (50x-200x faster than Python Counter loops)."""
        n = len(node_rings)
        edge_map = self.edge_map
        n_types = self._n_edge_types
        weights = self._r1_idf_vec if self.idf is not None else None
        block = np.zeros((n, n), dtype=np.float64)

        for d_idx in range(self.depth):
            k = d_idx + 1
            if weights is not None:
                # Only labels present in self.idf have non-zero weight (matching R_1's idf loop)
                H = np.zeros((n, n_types), dtype=np.float64)
                for i, rings in enumerate(node_rings):
                    for e in rings[k]:
                        ei = edge_map.get(e)
                        if ei is not None:
                            H[i, ei] += 1.0
            else:
                # Preserve any out-of-vocabulary edge labels (e.g. stacking labels) via dynamic columns
                local_map = dict(edge_map)
                next_col = n_types
                for rings in node_rings:
                    for e in rings[k]:
                        if e not in local_map:
                            local_map[e] = next_col
                            next_col += 1
                H = np.zeros((n, next_col), dtype=np.float64)
                for i, rings in enumerate(node_rings):
                    for e in rings[k]:
                        H[i, local_map[e]] += 1.0
            # Compute pairwise weighted min/max in row chunks to bound peak RAM
            chunk = 128
            sim_k = np.empty((n, n), dtype=np.float64)
            if weights is None:
                for s in range(0, n, chunk):
                    e_row = min(n, s + chunk)
                    # (chunk, n, n_types)
                    mins = np.minimum(H[s:e_row, None, :], H[None, :, :]).sum(axis=2)
                    maxs = np.maximum(H[s:e_row, None, :], H[None, :, :]).sum(axis=2)
                    sim_k[s:e_row] = np.divide(mins, maxs, out=np.ones_like(mins), where=maxs > 0)
            else:
                for s in range(0, n, chunk):
                    e_row = min(n, s + chunk)
                    mins = np.minimum(H[s:e_row, None, :], H[None, :, :]) @ weights
                    maxs = np.maximum(H[s:e_row, None, :], H[None, :, :]) @ weights
                    sim_k[s:e_row] = np.divide(mins, maxs, out=np.ones_like(mins), where=maxs > 0)
            block += self._decay_weights[d_idx] * sim_k

        block /= self.norm_factor
        np.fill_diagonal(block, 1.0)
        return block

    def _k_block_R_iso(self, node_rings):
        """Pre-encoded fast R_iso kernel block (hoisted closures, int arrays, O(1) len<=2 fast paths)."""
        n = len(node_rings)
        edge_map = self.edge_map
        iso_idf = self._iso_idf_f64
        idf_vec = self._idf_vec if self.idf is not None else None
        use_idf = self.idf is not None
        norm_fn = self.normalize

        # Pre-encode all nodes once: per depth -> (b53_cnt, b35_cnt, nc_int_array, nc_norm_len)
        encoded = []
        for rings in node_rings:
            per_d = []
            for k in range(1, self.depth + 1):
                b53 = 0
                b35 = 0
                nc = []
                for e in rings[k]:
                    if e == "B53":
                        b53 += 1
                    elif e == "B35":
                        b35 += 1
                    else:
                        nc.append(edge_map[e])
                nc_arr = np.asarray(nc, dtype=np.intp)
                if use_idf and len(nc_arr):
                    v = idf_vec[nc_arr]
                    nlen = float((v * v).sum())
                else:
                    nlen = float(len(nc_arr))
                per_d.append((b53, b35, nc_arr, nlen))
            encoded.append(per_d)

        block = np.eye(n, dtype=np.float64)
        decays = self._decay_weights
        inv_nf = 1.0 / self.norm_factor

        for i in range(n):
            ei_d = encoded[i]
            for j in range(i + 1, n):
                ej_d = encoded[j]
                total = 0.0
                for d_idx in range(self.depth):
                    b53_1, b35_1, nc1, len1 = ei_d[d_idx]
                    b53_2, b35_2, nc2, len2 = ej_d[d_idx]
                    # Backbone score
                    if b53_1 == 0 and b53_2 == 0:
                        s53 = 1.0
                    else:
                        s53 = (min(b53_1, b53_2) / max(b53_1, b53_2)) ** 1.5
                    if b35_1 == 0 and b35_2 == 0:
                        s35 = 1.0
                    else:
                        s35 = (min(b35_1, b35_2) / max(b35_1, b35_2)) ** 1.5
                    sim_bb = 0.5 * (s53 + s35)

                    # Non-backbone score
                    l1, l2 = len(nc1), len(nc2)
                    if l1 == 0 and l2 == 0:
                        sim_nc = 1.0
                    elif l1 == 0 or l2 == 0:
                        sim_nc = 0.0
                    elif l1 == 1 and l2 == 1:
                        sim_nc = norm_fn(float(iso_idf[nc1[0], nc2[0]]), max(len1, len2))
                    elif l1 == 1:
                        sim_nc = norm_fn(float(iso_idf[nc1[0], nc2].max()), max(len1, len2))
                    elif l2 == 1:
                        sim_nc = norm_fn(float(iso_idf[nc1, nc2[0]].max()), max(len1, len2))
                    elif l1 == 2 and l2 == 2:
                        c00, c01 = float(iso_idf[nc1[0], nc2[0]]), float(iso_idf[nc1[0], nc2[1]])
                        c10, c11 = float(iso_idf[nc1[1], nc2[0]]), float(iso_idf[nc1[1], nc2[1]])
                        sim_nc = norm_fn(max(c00 + c11, c01 + c10), max(len1, len2))
                    else:
                        cost = -iso_idf[nc1[:, None], nc2]
                        r_ind, c_ind = linear_sum_assignment(cost)
                        sim_nc = norm_fn(float(-cost[r_ind, c_ind].sum()), max(len1, len2))

                    total += decays[d_idx] * 0.5 * (sim_bb + sim_nc)
                val = total * inv_nf
                block[i, j] = val
                block[j, i] = val
        return block

    def _k_block_hungarian(self, node_rings):
        """Pre-encoded fast hungarian kernel block (NumPy cost matrix indexing, precomputed exp table)."""
        n = len(node_rings)
        edge_map = self.edge_map
        iso_f64 = self._iso_f64
        delta = self._delta_table
        idf_vec = self._idf_vec if self.idf is not None else None
        use_idf = self.idf is not None
        norm_fn = self.normalize

        # Pre-encode all nodes once into (can_types, can_depths, can_len, nc_types, nc_depths, nc_len)
        encoded = []
        for rings in node_rings:
            ct, cd, nt, nd = [], [], [], []
            for k in range(1, self.depth + 1):
                for e in rings[k]:
                    ei = edge_map[e]
                    if e == "B53" or e == "B35":
                        ct.append(ei)
                        cd.append(k)
                    else:
                        nt.append(ei)
                        nd.append(k)
            ct_a = np.asarray(ct, dtype=np.intp)
            cd_a = np.asarray(cd, dtype=np.intp)
            nt_a = np.asarray(nt, dtype=np.intp)
            nd_a = np.asarray(nd, dtype=np.intp)
            if use_idf:
                c_len = float((idf_vec[ct_a] ** 2).sum()) if len(ct_a) else 0.0
                n_len = float((idf_vec[nt_a] ** 2).sum()) if len(nt_a) else 0.0
            else:
                c_len = float(len(ct_a))
                n_len = float(len(nt_a))
            encoded.append((ct_a, cd_a, c_len, nt_a, nd_a, n_len))

        block = np.eye(n, dtype=np.float64)
        for i in range(n):
            ct1, cd1, cl1, nt1, nd1, nl1 = encoded[i]
            for j in range(i + 1, n):
                ct2, cd2, cl2, nt2, nd2, nl2 = encoded[j]
                # Backbone (can)
                if len(ct1) == 0 and len(ct2) == 0:
                    s_can = 1.0
                elif len(ct1) == 0 or len(ct2) == 0:
                    s_can = 0.0
                else:
                    cm = delta[cd1[:, None], cd2]
                    if use_idf:
                        cm = cm * np.outer(idf_vec[ct1], idf_vec[ct2])
                    r_ind, c_ind = linear_sum_assignment(-cm)
                    s_can = norm_fn(float(cm[r_ind, c_ind].sum()), max(cl1, cl2))
                # Non-backbone (noncan)
                if len(nt1) == 0 and len(nt2) == 0:
                    s_nc = 1.0
                elif len(nt1) == 0 or len(nt2) == 0:
                    s_nc = 0.0
                else:
                    cm = delta[nd1[:, None], nd2] + iso_f64[nt1[:, None], nt2]
                    if use_idf:
                        cm = cm * np.outer(idf_vec[nt1], idf_vec[nt2])
                    r_ind, c_ind = linear_sum_assignment(-cm)
                    s_nc = norm_fn(float(cm[r_ind, c_ind].sum()) * 0.5, max(nl1, nl2))
                val = 0.5 * (s_can + s_nc)
                block[i, j] = val
                block[j, i] = val
        return block

    def graphlet_cost_nodes(self, node_i, node_j, pos=False, similarity=False):
        """
        Returns a node distance between nodes represented as graphlets
                Compare two nodes and returns a cost.

        Returns a positive number that has to be negated for minimization

        :param node_i : This either just contains a label to be compared with isostericity, or a tuple that also
        includes distance from the root node
        :param node_j : Same as above
        :param pos: if pos is true, nodes are expected to be (graphlet, distance from root) else just a graphlet.
        pos is True when used from a comparison between nodes from different rings
        :return: the cost of matching those two nodes
        """
        if pos:
            g_1, p_1 = node_i
            g_2, p_2 = node_j
            ged = get_ged_hashtable(
                g_1,
                g_2,
                self.GED_table,
                self.hash_table,
                normed=True,
                similarity=similarity,
            )
            delta = SimFunctionNode.delta_indices_sim(p_1, p_2, distance=not similarity)
            return ged + delta
        else:
            return get_ged_hashtable(
                node_i,
                node_j,
                self.GED_table,
                self.hash_table,
                normed=True,
                similarity=similarity,
            )

    def R_graphlets(self, ring1, ring2):
        """
        Compute R_graphlets function over lists of features.

        :param ring1: list of list of graphlets
        :param ring2: Same as above for other node
        :return: Score
        """

        def compare_smooth(ring1, ring2):
            """
            Compare two lists of non backbone

            :param ring1:
            :param ring2:
            :return:
            """
            if len(ring1) == 0 and len(ring2) == 0:
                return 1
            if len(ring1) == 0 or len(ring2) == 0:
                return 0

            # Try the similarity version the bonus we get is that we use the normalization also used for riso
            # And therefore we avoid a double exponential
            cost = -np.array(
                [[self.graphlet_cost_nodes(node_i, node_j, similarity=True) for node_j in ring2] for node_i in ring1]
            )
            row_ind, col_ind = linear_sum_assignment(cost)
            unnormalized = -np.array(cost[row_ind, col_ind]).sum()

            length = self.get_length(ring1, ring2, graphlets=True)
            return self.normalize(unnormalized, length)

        def compare_brute(ring1, ring2):
            """
            Bruteforce the hungarian problem since it is pretty sparse.
            Test all permutation assignment of the longest list

            :param ring1:
            :param ring2:
            :return:
            """
            if len(ring1) == 0 and len(ring2) == 0:
                return 1
            if len(ring1) == 0 or len(ring2) == 0:
                return 0

            # Try the similarity version the bonus we get is that we use the normalization also used for riso
            # And therefore we avoid a double exponential

            if len(ring2) > len(ring1):
                ring1, ring2 = ring2, ring1
            perms = set(itertools.permutations(ring1))
            all_costs = [
                sum([self.graphlet_cost_nodes(perm[i], node_j, similarity=True) for i, node_j in enumerate(ring2)])
                for perm in perms
            ]
            unnormalized = max(all_costs)

            length = self.get_length(ring1, ring2, graphlets=True)
            return self.normalize(unnormalized, length)

        # This was computed empirically, for small rings, brute is faster, but for longer one, we should get smart
        if len(ring1) < 6 and len(ring2) < 6:
            sim_non_bb = compare_brute(ring1, ring2)
        else:
            sim_non_bb = compare_smooth(ring1, ring2)
        # They do return the same thing :)
        # print(sim_non_bb - sim_non_bb_nobrute)
        # print(time_used, time_used1)
        # global time_res_brute, time_res_smooth
        # time_res_brute[len(nc_list1), len(nc_list2)] += time_brute
        # time_res_smooth[len(nc_list1), len(nc_list2)] += time_smooth

        return sim_non_bb

    def graphlet(self, rings1, rings2):
        """
        This function performs an operation similar to the hungarian algorithm using ged between graphlets instead of
        isostericity.

        We also add a distance to root node attribute to each graphlet and then match them optimally

        :param ring1: list of list of graphlets
        :param ring2: Same as above for other node
        :return: Score
        """

        def rings_to_lists_g(rings, depth):
            ringlist = []
            for k in range(depth):
                for value in rings[k]:
                    ringlist.append((value, k))
            return ringlist

        ringlist1 = rings_to_lists_g(rings1, depth=self.depth)
        ringlist2 = rings_to_lists_g(rings2, depth=self.depth)

        cost = -np.array(
            [
                [self.graphlet_cost_nodes(node_i, node_j, pos=True, similarity=True) for node_j in ringlist2]
                for node_i in ringlist1
            ]
        )
        row_ind, col_ind = linear_sum_assignment(cost)
        unnormalized = -np.array(cost[row_ind, col_ind]).sum()

        # Because we have pos
        unnormalized /= 2

        length = self.get_length(ringlist1, ringlist2, graphlets=True)
        return self.normalize(unnormalized, length)


def graph_edge_freqs(graphs, stop=False):
    """
    Get IDF for each edge label over whole dataset.
    First get a total frequency dictionnary :{'CWW': 110, 'TWW': 23}
    Then compute IDF and returns the value.

    :param graphs: The graphs over which to compute the frequencies, a list of nx graphs
    :param stop: Set to True for just doing it on a subset
    :return: A dict with the idf values.
    """
    graph_counts = Counter()
    # get document frequencies
    num_docs = 0
    for graph in graphs:
        labels = {e["label"] for _, _, e in graph.edges(data=True)}
        graph_counts.update(labels)
        num_docs += 1
        if num_docs > 100 and stop:
            break
    return {k: np.log(num_docs / graph_counts[k] + 1) for k in graph_counts}


def pdist_list(rings, node_sim):
    """
    Defines the block creation using a list of rings at the graph level (should also ultimately include trees)
    Creates a SIMILARITY matrix.

    :param rings: a list of rings, dictionnaries {node : (nodelist, edgelist)}
    :param node_sim: the pairwise node comparison function
    :return: the upper triangle of a similarity matrix, in the form of a list
    """
    rings_values = [list(ring.values()) for ring in rings]
    nodes = list(itertools.chain.from_iterable(rings_values))
    assert node_sim.compare(nodes[0][1], nodes[0][1]) == 1, "Identical rings giving non 1 similarity."

    sims = [node_sim.compare(n1[1], n2[1]) for i, (n1, n2) in enumerate(itertools.combinations(nodes, 2))]

    return sims


def k_block_list(rings, node_sim):
    """
    Defines the block creation using a list of rings at the graph level (should also ultimately include trees)
    Creates a SIMILARITY matrix.

    :param rings: a list of rings, dictionnaries {node : (nodelist, edgelist)}
    :param node_sim: the pairwise node comparison function
    :return: A whole similarity matrix in the form of a numpy array that follows the order of rings
    """

    node_rings = [ring_values for node, ring_values in rings]
    if len(node_rings) == 0:
        return np.zeros((0, 0), dtype=np.float64)

    if node_sim.method == "R_1":
        return node_sim._k_block_R_1(node_rings)
    if node_sim.method == "R_iso":
        return node_sim._k_block_R_iso(node_rings)
    if node_sim.method == "hungarian":
        return node_sim._k_block_hungarian(node_rings)

    block = np.zeros((len(node_rings), len(node_rings)))
    assert node_sim.compare(node_rings[0], node_rings[0]) > 0.99, "Identical rings giving non 1 similarity."
    sims = [node_sim.compare(n1, n2) for i, (n1, n2) in enumerate(itertools.combinations(node_rings, 2))]
    block[np.triu_indices(len(node_rings), 1)] = sims
    block += block.T
    block += np.eye(len(node_rings))
    return block



if __name__ == "__main__":
    pass

    hash_graphlets_to_use = "thursday"
    graph_path = os.path.join("..", "data", "annotated", hash_graphlets_to_use)
    graphs = os.listdir(graph_path)
    data1 = pickle.load(open(os.path.join(graph_path, graphs[0]), "rb"))
    data2 = pickle.load(open(os.path.join(graph_path, graphs[1]), "rb"))
    G, rings1 = data1["graph"], data1["rings"]["graphlet"]
    H, rings2 = data2["graph"], data2["rings"]["graphlet"]
    # G, rings1 = data1['graph'], data1['rings']['edge']
    # H, rings2 = data2['graph'], data2['rings']['edge']
    simfunc_r1 = SimFunctionNode("R_1", 2)
    simfunc_hung = SimFunctionNode("hungarian", 2)
    simfunc_iso = SimFunctionNode("R_iso", 2, idf=True)
    simfunc_r_graphlet = SimFunctionNode("R_graphlets", 2, hash_init=hash_graphlets_to_use)
    simfunc_graphlet = SimFunctionNode("graphlet", 2, hash_init=hash_graphlets_to_use)
    simfunc = simfunc_r_graphlet
    for node1, ring1 in rings1.items():
        for node2, ring2 in rings2.items():
            a = simfunc.compare(ring1, ring2)
            b = simfunc.compare(ring1, ring1)
            print(a)
            print(b)

    # ring1 = list(rings1.values())[0]
    # print(simfunc_iso.compare(ring1, ring1))

    # simfunc_time([simfunc_graphlet], graph_path, batches=100)
    # simfunc_time([simfunc_r1, simfunc_graphlet, simfunc_iso, simfunc_hung], graph_path, batches=10)
