import os
import pickle

import torch
import networkx as nx
from torch_geometric.utils import to_undirected, coalesce
from typing import List
import numpy as np

from rnaglib.config.feature_encoders import NODE_FEATURE_MAP, EDGE_FEATURE_MAP
from rnaglib.algorithms import fix_buggy_edges, internal_coords, internal_vecs, rbf_expansion, positional_encoding, normed_vec, get_backbone_coords, forward_reverse_vecs, get_sequences
from rnaglib.transforms.featurize.features import _supports_fast_encode_nodes
from rnaglib.utils import rbf_expand

from .representation import Representation

# Small epsilon value added to distances to avoid division by zero
DISTANCE_EPS = 0.001

class GVPGraphRepresentation(Representation):
    """
    Converts RNA into a graph akin to be processed by a GVP (geometric vector perceptron)-
    like architecture where nodes are residues and edges are either base pairs or backbones.
    Node and edge features include both scalar and vector features.

    :param bool clean_edges

    References: 
    Jing, B., Eismann, S., Suriana, P., Townshend, R. J., & Dror, R. (2020). Learning
    from protein structure with geometric vector perceptrons. arXiv preprint arXiv:2009.01411.

    Chaitanya K. Joshi, Arian R. Jamasb, Ramon Viñas, Charles Harris, Simon Mathis, Alex Morehead, 
    and Pietro Liò. gRNAde: Geometric Deep Learning for 3D RNA inverse design. International 
    Conference on Learning Representations 2025.
    """

    def __init__(
        self,
        clean_edges = True,
        graph_construction: str = "knn",
        top_k: int = 16,
        node_scalar_features: List[str] = ["nt_code"],
        node_vector_features: List[str] = ["forward_reverse_unit_vectors"],
        edge_scalar_features: List[str] = ["RBF"],
        edge_vector_features: List[str] = ["unit_vector"],
        num_rbf: int = 32,
        num_posenc: int = 32,
        pyrimidine_representative: str = "P",
        purine_representative: str = "P",
        pyrimidine_bead_atoms: List[str] = ["P","C4'","N1"],
        purine_bead_atoms: List[str] = ["P","C4'","N9"],
        distance_eps: float = DISTANCE_EPS,
        distograms_path = None,
        distogram_files_prefix="distogram_",
        distogram_files_suffix="_model_0.pkl",
        nb_disto_bins=64,
        **kwargs,
    ):
        self.graph_construction = graph_construction
        self.top_k = top_k
        self.node_scalar_features = node_scalar_features
        self.node_vector_features = node_vector_features
        self.edge_scalar_features = edge_scalar_features
        self.edge_vector_features = edge_vector_features
        self.num_rbf = num_rbf
        self.num_posenc = num_posenc
        self.purine_representative = purine_representative
        self.pyrimidine_representative = pyrimidine_representative
        self.clean_edges = clean_edges
        self.pyrimidine_bead_atoms = pyrimidine_bead_atoms
        self.purine_bead_atoms = purine_bead_atoms
        self.distance_eps = distance_eps
        self.distograms_path = distograms_path
        self.distogram_files_prefix = distogram_files_prefix
        self.distogram_files_suffix = distogram_files_suffix
        self.nb_disto_bins = nb_disto_bins

        super().__init__(**kwargs)
        pass

    def __call__(self, rna_graph, features_dict):

        if self.clean_edges:
            if not isinstance(rna_graph, list):
                base_graph = fix_buggy_edges(graph=rna_graph)
            else:
                base_graph = [fix_buggy_edges(graph=conf_graph) for conf_graph in rna_graph]
        else:
            base_graph = rna_graph

        return self.to_pyg(base_graph, features_dict)

    def to_pyg(self, graph, features_dict):

        from torch_geometric.data import Data
        from_multi_state = isinstance(graph, list)
        if from_multi_state:
            graph_list = graph
            features_dict_list = features_dict
        else:
            graph_list = [graph]
            features_dict_list = [features_dict]

        nucleotide_coords_list = []
        node_s_list = []
        node_v_list = []
        edge_index_list = []
        node_map_list = []

        for graph, features_dict in zip(graph_list, features_dict_list):
            # Get ordered, contiguous RNA sequence chunks (gap_tolerance=1 splits at any break)
            chain_seqs = get_sequences(graph, gap_tolerance=1, longest_only=False, min_size_return=1, verbose=False)
            if not chain_seqs:
                chain_seqs = get_sequences(graph, gap_tolerance=1, longest_only=False, min_size_return=0, verbose=False)
            global_index = 0
            node_map = {}
            # Indices at which the forward vector can't be computed (before discontinuities or at chain ends)
            no_forward = []
            # Indices at which the backward vector can't be computed (right after discontinuities or at chain beginnings)
            no_backward = []

            for chain in chain_seqs:
                no_backward.append(global_index)
                for resname in chain_seqs[chain][1]:
                    node_map[resname] = global_index
                    global_index += 1
                no_forward.append(global_index - 1)

            # Retrieve features natively available in the base graph
            base_graph_node_features = list(graph.nodes[next(iter(graph.nodes()))].keys()) if graph.number_of_nodes() > 0 else []
            base_graph_edge_features = list(graph.edges[next(iter(graph.edges()))].keys()) if graph.number_of_edges() > 0 else []

            # Encode target variable(s)
            y = None
            if "nt_targets" in features_dict:
                list_y = [features_dict["nt_targets"][n] for n in node_map.keys()]
                # In the case of single target, pytorch CE loss expects shape (n,) and not (n,1)
                # For multi-target cases, we stack to get (n,d)
                if len(list_y[0]) == 1:
                    y = torch.cat(list_y)
                else:
                    y = torch.stack(list_y)
            if "rna_targets" in features_dict:
                y = features_dict["rna_targets"].clone().detach()

            # Get backbone coordinates
            nucleotide_coords, mask_coords = get_backbone_coords(graph, node_map, [self.pyrimidine_representative], [self.purine_representative])
            nucleotide_coords = nucleotide_coords[:, 0, :]
            compute_frame_coords = False
            if any(feat in self.node_scalar_features for feat in ["dihedrals","angles","lengths"]) or "internal_vecs" in self.node_vector_features:
                compute_frame_coords = True
                coords, mask_coords = get_backbone_coords(graph, node_map, self.pyrimidine_bead_atoms, self.purine_bead_atoms)

            # Mask for missing coordinates for any backbone atom: num_res
            mask_coords = torch.BoolTensor(mask_coords)
            masked_coords = nucleotide_coords[mask_coords]
            nucleotide_coords_list.append(masked_coords)

            # Encode node scalar features
            conf_node_s_list = []
            nodes_dict = graph._node
            nodes_data = None
            for feature in self.node_scalar_features:
                if feature in base_graph_node_features:
                    enc = NODE_FEATURE_MAP[feature]
                    if _supports_fast_encode_nodes(enc):
                        if nodes_data is None:
                            nodes_data = [(n, nodes_dict[n]) for n in node_map]
                        node_feature_tensor = enc.encode_nodes(nodes_data, feature)
                    else:
                        node_feature_tensor = torch.stack([enc.encode(nodes_dict[n][feature]) for n in node_map])
                    conf_node_s_list.append(node_feature_tensor)
            if compute_frame_coords:
                dihedrals, angles, lengths = internal_coords(coords, mask_coords)
            if "dihedrals" in self.node_scalar_features:
                conf_node_s_list += [torch.cos(dihedrals), torch.sin(dihedrals)]
            if "angles" in self.node_scalar_features:
                conf_node_s_list += [torch.cos(angles), torch.sin(angles)]
            if "lengths" in self.node_scalar_features:
                lengths = torch.log(lengths + self.distance_eps)
                conf_node_s_list.append(lengths)
            node_s = torch.cat(conf_node_s_list, dim = -1)[mask_coords]

            # Encode node vector features
            conf_node_v_list = []
            if "forward_reverse_unit_vectors" in self.node_vector_features:
                forward_reverse_vecs_feat = forward_reverse_vecs(nucleotide_coords, no_forward, no_backward)
                conf_node_v_list.append(forward_reverse_vecs_feat)
            if "internal_vecs" in self.node_vector_features:
                internal_vecs_feat = internal_vecs(coords)
                conf_node_v_list.append(internal_vecs_feat)
            node_v = torch.cat(conf_node_v_list, dim = -2)[mask_coords]

            node_s, node_v = map(
                torch.nan_to_num,
                (node_s, node_v)
            )
            node_s_list.append(node_s)
            node_v_list.append(node_v)

            # Remove residues with missing coordinates or non-standard nucleotides
            if "nt_targets" in features_dict:
                y = y[mask_coords]
            if compute_frame_coords:
                coords = coords[mask_coords]

            new_indices = torch.cumsum(mask_coords.long(), dim=0) - 1
            # update node map to account for the residue cropping
            new_node_map = {res: int(new_indices[node_map[res]]) for res in node_map if mask_coords[node_map[res]]}
            node_map_list.append(new_node_map)

            if self.graph_construction == "knn":
                # K-nearest neighbour graph (use O(N log N) cKDTree for large RNAs on CPU)
                num_valid = masked_coords.size(0)
                k = min(self.top_k, max(0, num_valid - 1))
                if k == 0:
                    edge_index = torch.empty((2, 0), dtype=torch.long, device=masked_coords.device)
                elif num_valid > 512 and masked_coords.device.type == "cpu" and bool(torch.isfinite(masked_coords).all()):
                    from scipy.spatial import cKDTree

                    coords_np = masked_coords.detach().numpy()
                    tree = cKDTree(coords_np)
                    _, nn_idx = tree.query(coords_np, k=k + 1)
                    if nn_idx.ndim == 1:
                        nn_idx = nn_idx[:, None]
                    self_pos = np.arange(num_valid)[:, None]
                    not_self = nn_idx != self_pos
                    mask = not_self & (np.cumsum(not_self, axis=1) <= k)
                    src = np.repeat(np.arange(num_valid, dtype=np.int64), k)
                    tgt = nn_idx[mask].astype(np.int64)
                    edge_index = to_undirected(torch.from_numpy(np.vstack([src, tgt])))
                else:
                    dist_matrix = torch.cdist(masked_coords, masked_coords)
                    dist_matrix.fill_diagonal_(float("inf"))
                    _, neighbor_indices = dist_matrix.topk(k, dim=1, largest=False)
                    source = torch.arange(num_valid, device=masked_coords.device).repeat_interleave(k)
                    target = neighbor_indices.flatten()
                    edge_index = to_undirected(torch.stack([source, target], dim=0))
            elif self.graph_construction == "base_pair":
                # Base-pairing graph
                edge_list = [[new_node_map[u], new_node_map[v]] for u, v in sorted(graph.edges()) if u in new_node_map and v in new_node_map]
                edge_index = torch.tensor(edge_list, dtype=torch.long).T if edge_list else torch.empty((2, 0), dtype=torch.long)
            edge_index_list.append(edge_index)
        
        if from_multi_state:
            node_s = torch.stack(node_s_list).permute(1,0,2)
            node_v = torch.stack(node_v_list).permute(1,0,2,3)
            edge_index = to_undirected(
                coalesce(torch.concat(edge_index_list, dim=1))
            )
        else:
            node_s = node_s_list[0]
            node_v = node_v_list[0]
            edge_index = edge_index_list[0]

        edge_s_list = []
        edge_v_list = []
        for graph, features_dict, nucleotide_coords, cur_node_map in zip(graph_list, features_dict_list, nucleotide_coords_list, node_map_list):

            # Compute edge displacement vector once for both edge_v and edge_lengths
            raw_edge_vector = nucleotide_coords[edge_index[0]] - nucleotide_coords[edge_index[1]]

            # Encode edge vector features
            conf_edge_v_list = []
            if "unit_vector" in self.edge_vector_features:
                # Edge displacement vectors: num_edges x 1 x 3
                edge_vector = normed_vec(raw_edge_vector).unsqueeze_(-2)
                conf_edge_v_list.append(edge_vector)
            edge_v = torch.cat(conf_edge_v_list, dim=-2)

            # Encode edge scalar features
            conf_edge_s_list = []

            if self.graph_construction == "base_pair":
                edges_data = None
                for feature in self.edge_scalar_features:
                    if feature in base_graph_edge_features:
                        if edges_data is None:
                            inverted_dict = {v: k for k, v in cur_node_map.items()}
                            edge_pairs = edge_index.t().tolist()
                            edges_data = [
                                (i, graph.get_edge_data(inverted_dict[u_i], inverted_dict[v_i]) or {})
                                for i, (u_i, v_i) in enumerate(edge_pairs)
                            ]
                        enc = EDGE_FEATURE_MAP[feature]
                        if _supports_fast_encode_nodes(enc):
                            edge_feature_tensor = enc.encode_nodes(edges_data, feature)
                        else:
                            feature_list = [
                                enc.encode(edata[feature]) if feature in edata else enc.encode_default()
                                for _, edata in edges_data
                            ]
                            if feature_list:
                                edge_feature_tensor = torch.stack(feature_list)
                            else:
                                default_feat = enc.encode_default()
                                edge_feature_tensor = torch.empty((0, *default_feat.shape), dtype=default_feat.dtype)
                        conf_edge_s_list.append(edge_feature_tensor)

            edge_lengths = torch.sqrt((raw_edge_vector ** 2).sum(dim=-1) + self.distance_eps)
            if "lengths" in self.edge_scalar_features:
                log_edge_lengths = torch.log(edge_lengths).unsqueeze(-1)
                conf_edge_s_list.append(log_edge_lengths)
            if "RBF" in self.edge_scalar_features:
                # Edge RBF features
                edge_rbf = rbf_expansion(edge_lengths, num_rbf=self.num_rbf)
                conf_edge_s_list.append(edge_rbf)
            if "disto_like_RBF" in self.edge_scalar_features:
                edge_rbf = rbf_expand(edge_lengths, num_bins=self.num_rbf)
                conf_edge_s_list.append(edge_rbf)
            if "disto_features" in self.edge_scalar_features:
                with open(os.path.join(self.distograms_path, f"{self.distogram_files_prefix}{graph.name}{self.distogram_files_suffix}"), "rb") as f:
                    distogram_dict = pickle.load(f)
                    distogram = distogram_dict["distogram"]["softmax"]
                nb_bins = distogram.shape[2]
                chain_dict = get_sequences(graph, verbose=False)
                sorted_distogram_residues = [item for chain in sorted(chain_dict.keys()) for item in chain_dict[chain][1]]
                distogram_map = {n: i for i, n in enumerate(sorted_distogram_residues)}
                sorted_graph_residues = list(cur_node_map.keys())
                # Vectorized distogram index lookup + batched RBF fallback for missing entries
                node_to_disto = np.array([distogram_map.get(r, -1) for r in sorted_graph_residues], dtype=np.int64)
                ei_np = edge_index.detach().cpu().numpy()
                di = node_to_disto[ei_np[0]]
                dj = node_to_disto[ei_np[1]]
                valid_e = (di >= 0) & (dj >= 0)
                disto_np = np.empty((edge_index.size(1), nb_bins), dtype=np.float32)
                if np.any(valid_e):
                    disto_np[valid_e] = distogram[di[valid_e], dj[valid_e]]
                if not np.all(valid_e):
                    missing_idx = torch.from_numpy(np.flatnonzero(~valid_e)).to(edge_lengths.device)
                    disto_np[~valid_e] = rbf_expand(edge_lengths[missing_idx], num_bins=nb_bins).detach().cpu().numpy()
                disto_features = torch.from_numpy(disto_np).to(edge_lengths.device)
                conf_edge_s_list.append(disto_features)
            if "posenc" in self.edge_scalar_features:
                # Edge positional encodings: num_edges x num_conf x num_posenc
                edge_posenc = positional_encoding(
                    (edge_index[0] - edge_index[1])[..., None], self.num_posenc
                )
                conf_edge_s_list.append(edge_posenc)
            edge_s = torch.cat(conf_edge_s_list, dim=-1)

            edge_s, edge_v = map(
                torch.nan_to_num,
                (edge_s, edge_v)
            )
            edge_s_list.append(edge_s)
            edge_v_list.append(edge_v)
        
        if from_multi_state:
            edge_s = torch.stack(edge_s_list).permute(1,0,2)
            edge_v = torch.stack(edge_v_list).permute(1,0,2,3)
        else:
            edge_s = edge_s_list[0]
            edge_v = edge_v_list[0]

        num_nodes = node_s.shape[0]

        return Data(h_V=(node_s, node_v), y=y, edge_index=edge_index, h_E=(edge_s, edge_v), num_nodes=num_nodes)
    

    @property
    def name(self):
        return "gvp_graph"

    def batch(self, samples):
        """
        Batch a list of graph samples

        :param samples: A list of the output from this representation
        :return: a batched version of it.
        """
        from torch_geometric.data import Batch
        batch = Batch.from_data_list(samples)
        # sometimes batching changes dtype from int to float32?
        batch.edge_index = batch.edge_index.to(torch.int64)
        return batch
