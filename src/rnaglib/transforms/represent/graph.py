import torch
import networkx as nx

from rnaglib.config.graph_keys import GRAPH_KEYS, TOOL
from rnaglib.algorithms import fix_buggy_edges, parse_residue_position
from rnaglib.utils import rbf_expand

from .representation import Representation


def residue_order_key(graph):
    """Sort key ordering the residues of ``graph`` by chain, then along the chain.

    Uses the sequence position (``label_seq_id``) when every residue has one, otherwise the author residue number and
    insertion code from the node ID (``<pdbid>.<chain>.<number><insertion code>``).
    """
    if all(isinstance(data.get("label_seq_id"), int) for _, data in graph.nodes(data=True)):
        return lambda n: (graph.nodes[n]["chain_id"], graph.nodes[n]["label_seq_id"])

    def author_key(n):
        number, icode = parse_residue_position(n.split(".")[-1])
        return graph.nodes[n]["chain_id"], number, icode

    return author_key


class GraphRepresentation(Representation):
    """
    Converts RNA into a Leontis-Westhof graph (2.5D) where nodes are residues
    and edges are either base pairs or backbones. Base pairs are annotated with the
    Leontis-Westhof classification for canonical and non-canonical base pairs.
    """

    def __init__(
        self,
        framework="nx",
        clean_edges=True,
        edge_map=GRAPH_KEYS["edge_map"][TOOL],
        etype_key="LW",
        graph_construction="base_pair",
        top_k=16,
        threshold=10,
        representative="P",
        purine_representative="P",
        pyrimidine_representative="P",
        distance_edge_features=False,
        **kwargs,
    ):

        authorized_frameworks = {"nx", "dgl", "pyg"}
        assert framework in authorized_frameworks, (
            f"Framework {framework} not supported for this representation. " f"Choose one of {authorized_frameworks}."
        )
        self.framework = framework

        self.clean_edges = clean_edges
        self.etype_key = etype_key
        self.edge_map = edge_map

        self.graph_construction = graph_construction
        self.top_k = top_k
        self.threshold = threshold
        self.representative = representative
        self.purine_representative = purine_representative
        self.pyrimidine_representative = pyrimidine_representative
        self.distance_edge_features = distance_edge_features

        super().__init__(**kwargs)
        pass

    def __call__(self, rna_graph, features_dict):
        if self.clean_edges:
            base_graph = fix_buggy_edges(graph=rna_graph, label=self.etype_key, edge_map=self.edge_map)
        else:
            base_graph = rna_graph

        if self.framework == "nx":
            return self.to_nx(base_graph, features_dict)
        if self.framework == "dgl":
            return self.to_dgl(base_graph, features_dict)
        if self.framework == "pyg":
            return self.to_pyg(base_graph, features_dict)

    def to_nx(self, graph, features_dict):
        # Get Edge Labels
        edge_type = {(u, v): self.edge_map[data[self.etype_key]] for u, v, data in graph.edges(data=True)}
        nx.set_edge_attributes(graph, name="edge_type", values=edge_type)

        # Add features and targets
        for name, encoding in features_dict.items():
            nx.set_node_attributes(graph, name=name, values=encoding)
        return graph

    def to_dgl(self, graph, features_dict):
        import dgl

        nx_graph = self.to_nx(graph, features_dict)

        # Careful ! When doing this, the graph nodes get sorted.
        g_dgl = dgl.from_networkx(nx_graph=nx_graph, edge_attrs=["edge_type"], node_attrs=features_dict.keys())
        return g_dgl

    def to_pyg(self, graph, features_dict):
        from torch_geometric.data import Data

        # for some reason from_networkx is not working so doing by hand
        # not super efficient at the moment
        node_map = {n: i for i, n in enumerate(sorted(graph.nodes(), key=residue_order_key(graph)))}
        x, y = None, None

        if "nt_features" in features_dict:

            x = (
                torch.stack([features_dict["nt_features"][n] for n in node_map.keys()])
                if "nt_features" in features_dict
                else None
            )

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

        dist_matrix = None
        if self.graph_construction in ["knn", "threshold"] or self.distance_edge_features:

            if self.purine_representative != self.pyrimidine_representative:

                all_heavy_atoms = nx.get_node_attributes(graph, "heavy_atoms")
                all_attrs_pyrimidine_rep = {
                    n: atoms.get(self.pyrimidine_representative) if atoms is not None else None
                    for n, atoms in all_heavy_atoms.items()
                }
                all_attrs_purine_rep = {
                    n: atoms.get(self.purine_representative) if atoms is not None else None
                    for n, atoms in all_heavy_atoms.items()
                }
                all_attrs_base_identity = nx.get_node_attributes(graph, "nt")
                pyrimidine_rep_coords_list = [
                    all_attrs_pyrimidine_rep[n] if all_attrs_pyrimidine_rep.get(n) is not None else 3 * [float("nan")]
                    for n in node_map.keys()
                ]
                purine_rep_coords_list = [
                    all_attrs_purine_rep[n] if all_attrs_purine_rep.get(n) is not None else 3 * [float("nan")]
                    for n in node_map.keys()
                ]
                purine_mask_list = [all_attrs_base_identity.get(n) in ["A", "G"] for n in node_map.keys()]
                pyrimidine_rep_coords = torch.tensor(pyrimidine_rep_coords_list, dtype=torch.float32).reshape(-1, 3)
                purine_rep_coords = torch.tensor(purine_rep_coords_list, dtype=torch.float32).reshape(-1, 3)
                purine_mask = torch.tensor(purine_mask_list, dtype=torch.bool).view(-1, 1)
                nucleotide_coords = torch.where(purine_mask, purine_rep_coords, pyrimidine_rep_coords)

            else:

                all_attrs = nx.get_node_attributes(graph, f"xyz_{self.representative}")
                nucleotide_coords_list = [
                    all_attrs[n] if all_attrs.get(n) is not None else 3 * [float("nan")]
                    for n in node_map.keys()
                ]
                nucleotide_coords = torch.tensor(nucleotide_coords_list, dtype=torch.float32).reshape(-1, 3)

        if self.graph_construction == "knn":
            num_nodes = nucleotide_coords.size(0)
            k = min(self.top_k, max(0, num_nodes - 1))
            if k <= 0:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=nucleotide_coords.device)
            elif num_nodes > 512 and nucleotide_coords.device.type == "cpu":
                import numpy as np
                from scipy.spatial import cKDTree

                coords_np = nucleotide_coords.detach().numpy()
                valid_idx = np.flatnonzero(np.isfinite(coords_np).all(axis=1))
                n_valid = len(valid_idx)
                k_eff = min(k, max(0, n_valid - 1))
                if k_eff <= 0:
                    edge_index = torch.empty((2, 0), dtype=torch.long)
                else:
                    tree = cKDTree(coords_np[valid_idx])
                    _, nn_local = tree.query(coords_np[valid_idx], k=k_eff + 1)
                    if nn_local.ndim == 1:
                        nn_local = nn_local[:, None]
                    # Exclude self (first neighbor is self when points are distinct; handle ties safely)
                    src_rep = np.repeat(valid_idx, k_eff)
                    # Filter out self from the k_eff+1 results per row
                    self_pos = np.arange(n_valid)[:, None]
                    not_self = nn_local != self_pos
                    # Keep first k_eff non-self entries per row
                    keep = np.cumsum(not_self, axis=1) <= k_eff
                    mask = not_self & keep
                    tgt_local = nn_local[mask]
                    tgt_global = valid_idx[tgt_local]
                    order = np.argsort(src_rep.astype(np.int64) * num_nodes + tgt_global.astype(np.int64))
                    edge_index = torch.from_numpy(np.vstack([src_rep[order], tgt_global[order]])).long()
            else:
                dist_matrix = torch.cdist(nucleotide_coords, nucleotide_coords)
                graph_dist_matrix = dist_matrix.masked_fill(torch.isnan(dist_matrix), float("inf"))
                graph_dist_matrix.fill_diagonal_(float("inf"))
                topk_dists, neighbor_indices = graph_dist_matrix.topk(k, dim=1, largest=False)
                valid_mask = torch.isfinite(topk_dists)
                source = torch.arange(num_nodes, device=nucleotide_coords.device).unsqueeze(1).expand_as(neighbor_indices)
                source = source[valid_mask]
                target = neighbor_indices[valid_mask]
                order = torch.argsort(source * num_nodes + target)
                edge_index = torch.stack([source[order], target[order]], dim=0)
            edge_attrs = torch.zeros(edge_index.shape[1], dtype=torch.long)

        elif self.graph_construction == "threshold":
            num_nodes = nucleotide_coords.size(0)
            if self.threshold <= 0:
                edge_index = torch.empty((2, 0), dtype=torch.long, device=nucleotide_coords.device)
            elif num_nodes > 512 and nucleotide_coords.device.type == "cpu":
                import numpy as np
                from scipy.spatial import cKDTree

                coords_np = nucleotide_coords.detach().numpy()
                valid_idx = np.flatnonzero(np.isfinite(coords_np).all(axis=1))
                if len(valid_idx) < 2:
                    edge_index = torch.empty((2, 0), dtype=torch.long)
                else:
                    tree = cKDTree(coords_np[valid_idx])
                    pairs = tree.query_pairs(r=float(self.threshold), output_type="ndarray")
                    if len(pairs) == 0:
                        edge_index = torch.empty((2, 0), dtype=torch.long)
                    else:
                        u = valid_idx[pairs[:, 0]]
                        v = valid_idx[pairs[:, 1]]
                        # query_pairs uses <= threshold; keep strict < threshold to match original
                        d = np.linalg.norm(coords_np[u] - coords_np[v], axis=1)
                        strict = d < self.threshold
                        u, v = u[strict], v[strict]
                        if len(u) == 0:
                            edge_index = torch.empty((2, 0), dtype=torch.long)
                        else:
                            src = np.concatenate([u, v])
                            tgt = np.concatenate([v, u])
                            order = np.argsort(src.astype(np.int64) * num_nodes + tgt.astype(np.int64))
                            edge_index = torch.from_numpy(np.vstack([src[order], tgt[order]])).long()
            else:
                dist_matrix = torch.cdist(nucleotide_coords, nucleotide_coords)
                graph_dist_matrix = dist_matrix.clone()
                graph_dist_matrix.fill_diagonal_(float("inf"))
                edges = torch.nonzero(graph_dist_matrix < self.threshold, as_tuple=False)
                edge_index = edges.t().contiguous()
            edge_attrs = torch.zeros(edge_index.shape[1], dtype=torch.long)

        else:
            edges = sorted(graph.edges(data=True), key=lambda e: (node_map[e[0]], node_map[e[1]]))
            if edges:
                edge_index = torch.tensor([[node_map[u], node_map[v]] for u, v, _ in edges], dtype=torch.long).T
                edge_attrs = torch.tensor([self.edge_map[data[self.etype_key]] for _, _, data in edges], dtype=torch.long)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attrs = torch.empty((0,), dtype=torch.long)

        if self.distance_edge_features:
            if dist_matrix is not None:
                edge_distances = dist_matrix[edge_index[0, :], edge_index[1, :]]
            elif edge_index.numel() > 0:
                # O(E) distance calculation instead of O(N^2) dense torch.cdist
                edge_distances = torch.linalg.norm(
                    nucleotide_coords[edge_index[0]] - nucleotide_coords[edge_index[1]], dim=-1
                )
            else:
                edge_distances = torch.empty((0,), dtype=torch.float32, device=nucleotide_coords.device)
            edge_distances = torch.nan_to_num(edge_distances, nan=0.0)
            edge_feats = rbf_expand(dists=edge_distances, num_bins=64, min_distance=2.0, max_distance=22.0)
            return Data(x=x, y=y, edge_attr=edge_attrs, edge_index=edge_index, edge_feats=edge_feats)
        
        return Data(x=x, y=y, edge_attr=edge_attrs, edge_index=edge_index)


    @property
    def name(self):
        return "graph"

    def batch(self, samples):
        """
        Batch a list of graph samples

        :param samples: A list of the output from this representation
        :return: a batched version of it.
        """
        if self.framework == "nx":
            return samples
        if self.framework == "dgl":
            import dgl

            batched_graph = dgl.batch([sample for sample in samples])
            return batched_graph
        if self.framework == "pyg":
            from torch_geometric.data import Batch
            batch = Batch.from_data_list(samples)
            # sometimes batching changes dtype from int to float32?
            batch.edge_index = batch.edge_index.to(torch.int64)
            batch.edge_attr = batch.edge_attr.to(torch.int64)
            try:
                batch.edge_feats = batch.edge_feats.to(torch.float32)
                batch.has_edge_feats_mask = torch.tensor([~torch.isnan(sample.edge_feats).any() for sample in samples])
            except:
                pass
            return batch
