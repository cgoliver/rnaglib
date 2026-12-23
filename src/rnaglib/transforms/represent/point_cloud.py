import torch
import numpy as np

from .representation import Representation


DEFAULT_COORD_KEYS = ("xyz_P", "xyz_centroid", "C5prime_xyz", "P_xyz")


def _extract_node_coords(attrs, coord_key=None):
    """Extract a 3D coordinate vector from a residue's attribute dictionary."""
    if coord_key is not None:
        coords = attrs[coord_key]
        return [np.nan, np.nan, np.nan] if coords is None else coords

    found_key = False
    for key in DEFAULT_COORD_KEYS:
        if key in attrs:
            found_key = True
            if attrs[key] is not None:
                return attrs[key]
    if found_key:
        return [np.nan, np.nan, np.nan]
    raise KeyError(
        f"No coordinate attribute found among {DEFAULT_COORD_KEYS}. "
        f"Available node keys: {sorted(attrs.keys())}"
    )


def get_point_cloud_dict(rna_graph, features_dict, sort=False, coord_key=None):
    """
    This is factored out because this computation is also used by the voxel based representation.

    :param rna_graph: NetworkX graph representing an RNA structure.
    :param features_dict: Dictionary of encoded node/graph features and targets.
    :param sort: Whether to sort nodes before constructing tensors.
    :param coord_key: Optional node attribute key for 3D coordinates. If ``None``,
        falls back through ``('xyz_P', 'xyz_centroid', 'C5prime_xyz', 'P_xyz')``.
    :return: Dictionary containing stacked point cloud coordinates, features, targets, and node IDs.
    """
    node_names = []
    coords_list = []
    has_feats = "nt_features" in features_dict
    has_targets = "nt_targets" in features_dict
    feats_list = [] if has_feats else None
    targets_list = [] if has_targets else None
    nt_feats = features_dict["nt_features"] if has_feats else None
    nt_targets = features_dict["nt_targets"] if has_targets else None

    node_iterator = rna_graph.nodes.data()
    node_iterator = sorted(node_iterator) if sort else node_iterator
    for node, attrs in node_iterator:
        node_names.append(node)
        coords_list.append(_extract_node_coords(attrs, coord_key=coord_key))
        if has_feats:
            feats_list.append(nt_feats[node])
        if has_targets:
            targets_list.append(nt_targets[node])

    stacked_res_dict = {
        "point_cloud_coords": torch.from_numpy(np.asarray(coords_list, dtype=np.float64))
        if coords_list
        else torch.empty((0, 3), dtype=torch.float64),
    }
    if has_feats:
        stacked_res_dict["point_cloud_feats"] = torch.stack(feats_list, dim=0)
    if has_targets:
        stacked_res_dict["point_cloud_targets"] = torch.stack(targets_list, dim=0)
    stacked_res_dict["point_cloud_nodes"] = node_names
    return stacked_res_dict


class PointCloudRepresentation(Representation):
    """
    Converts RNA into a point cloud based representation
    """

    def __init__(self, hstack=True, sorted_nodes=True, coord_key=None, **kwargs):
        super().__init__(**kwargs)
        self.hstack = hstack
        self.sorted_nodes = sorted_nodes
        self.coord_key = coord_key

    def __call__(self, rna_graph, features_dict):
        return get_point_cloud_dict(
            rna_graph=rna_graph,
            features_dict=features_dict,
            sort=self.sorted_nodes,
            coord_key=self.coord_key,
        )

    @property
    def name(self):
        return "point_cloud"

    def batch(self, samples):
        """
        Batch a list of point cloud samples

        :param samples: A list of the output from this representation
        :return: a batched version of it.
        """
        pc_batch = {}
        for key, value in samples[0].items():
            if self.hstack:
                if key == 'point_cloud_nodes':
                    pc_batch[key] = [node_id for sample in samples for node_id in sample[key]]
                else:
                    pc_batch[key] = torch.cat([sample[key] for sample in samples], dim=0)
            else:
                pc_batch[key] = [sample[key] for sample in samples]
        return pc_batch
