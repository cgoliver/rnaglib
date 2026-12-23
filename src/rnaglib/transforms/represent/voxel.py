import os
import sys

import copy
import networkx as nx
import numpy as np
import torch

from .representation import Representation
from .point_cloud import get_point_cloud_dict


def get_bins(coords, spacing, padding, xyz_min=None, xyz_max=None):
    """
    Compute the 3D bins from the coordinates
    """
    if xyz_min is None:
        xm, ym, zm = np.nanmin(coords, axis=0) - padding
    else:
        xm, ym, zm = xyz_min - padding
    if xyz_max is None:
        xM, yM, zM = np.nanmax(coords, axis=0) + padding
    else:
        xM, yM, zM = xyz_max + padding

    # print(xm)
    # print(xM)
    # print(spacing)
    xi = np.arange(xm, xM, spacing)
    yi = np.arange(ym, yM, spacing)
    zi = np.arange(zm, zM, spacing)
    return xi, yi, zi


def just_one(coord, xi, yi, zi, sigma, feature, total_grid, use_multiprocessing=False):
    """Evaluate a separable 3D Gaussian kernel around ``coord`` onto the local subgrid."""
    nx_len, ny_len, nz_len = xi.size, yi.size, zi.size

    bound = int(4 * sigma)
    x, y, z = float(coord[0]), float(coord[1]), float(coord[2])
    binx = int(np.searchsorted(xi, x, side="right"))
    biny = int(np.searchsorted(yi, y, side="right"))
    binz = int(np.searchsorted(zi, z, side="right"))
    min_bounds_x, max_bounds_x = max(0, binx - bound), min(nx_len, binx + bound)
    min_bounds_y, max_bounds_y = max(0, biny - bound), min(ny_len, biny + bound)
    min_bounds_z, max_bounds_z = max(0, binz - bound), min(nz_len, binz + bound)

    # Separable 3D RBF: exp(-||p - c||^2 / (2 * sigma^2)) = gx(x) * gy(y) * gz(z)
    inv_2s2 = -0.5 / (sigma * sigma)
    gx = np.exp((xi[min_bounds_x:max_bounds_x] - x) ** 2 * inv_2s2)
    gy = np.exp((yi[min_bounds_y:max_bounds_y] - y) ** 2 * inv_2s2)
    gz = np.exp((zi[min_bounds_z:max_bounds_z] - z) ** 2 * inv_2s2)
    subgrid = (gx[:, None, None] * gy[None, :, None]) * gz[None, None, :]

    # Broadcast the feature throughout the local grid.
    subgrid_feature = feature[:, None, None, None] * subgrid[None, ...]

    # Add on the first grid
    if not use_multiprocessing:
        total_grid[:, min_bounds_x:max_bounds_x, min_bounds_y:max_bounds_y,
                   min_bounds_z:max_bounds_z] += subgrid_feature
    else:
        return min_bounds_x, max_bounds_x, min_bounds_y, max_bounds_y, min_bounds_z, max_bounds_z, subgrid_feature


def gaussian_blur(coords, xi, yi, zi, features=None, sigma=1., use_multiprocessing=False):
    """

    :param coords: (n_points, 3)
    :param xi:
    :param yi:
    :param zi:
    :param features: (n_points, dim) or None
    :param sigma:
    :param use_multiprocessing:
    :return:
    """

    nx_len, ny_len, nz_len = xi.size, yi.size, zi.size
    features = np.ones((len(coords), 1)) if features is None else np.asarray(features)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    feature_len = features.shape[1]
    total_grid = np.zeros(shape=(feature_len, nx_len, ny_len, nz_len))

    valid_mask = ~np.isnan(coords).any(axis=1)
    valid_coords = coords[valid_mask]
    valid_features = features[valid_mask]

    if use_multiprocessing:
        import multiprocessing
        args = [
            (valid_coords[i], xi, yi, zi, sigma, valid_features[i], None, True)
            for i in range(len(valid_coords))
        ]
        with multiprocessing.Pool() as pool:
            grids_to_add = pool.starmap(just_one, args)
        for min_bounds_x, max_bounds_x, min_bounds_y, max_bounds_y, min_bounds_z, max_bounds_z, subgrid in grids_to_add:
            total_grid[:, min_bounds_x:max_bounds_x, min_bounds_y:max_bounds_y, min_bounds_z:max_bounds_z] += subgrid
    else:
        bound = int(4 * sigma)
        inv_2s2 = -0.5 / (sigma * sigma)
        # Vectorized bin lookup once for all valid points
        bins_x = np.searchsorted(xi, valid_coords[:, 0], side="right")
        bins_y = np.searchsorted(yi, valid_coords[:, 1], side="right")
        bins_z = np.searchsorted(zi, valid_coords[:, 2], side="right")
        for i in range(len(valid_coords)):
            x, y, z = valid_coords[i]
            bx, by, bz = int(bins_x[i]), int(bins_y[i]), int(bins_z[i])
            x0, x1 = max(0, bx - bound), min(nx_len, bx + bound)
            y0, y1 = max(0, by - bound), min(ny_len, by + bound)
            z0, z1 = max(0, bz - bound), min(nz_len, bz + bound)
            if x0 >= x1 or y0 >= y1 or z0 >= z1:
                continue
            gx = np.exp((xi[x0:x1] - x) ** 2 * inv_2s2)
            gy = np.exp((yi[y0:y1] - y) ** 2 * inv_2s2)
            gz = np.exp((zi[z0:z1] - z) ** 2 * inv_2s2)
            subgrid = (gx[:, None, None] * gy[None, :, None]) * gz[None, None, :]
            total_grid[:, x0:x1, y0:y1, z0:z1] += valid_features[i][:, None, None, None] * subgrid[None, ...]
    return total_grid


def get_grid(coords, features=None, spacing=2, padding=3, xyz_min=None, xyz_max=None, sigma=1.):
    """
    Generate a grid from the coordinates
    :param coords: (n,3) array
    :param features: (n,k) array
    :param spacing:
    :param padding:
    :param xyz_min:
    :param xyz_max:
    :param sigma:
    :return:
    """
    xi, yi, zi = get_bins(coords, spacing, padding, xyz_min, xyz_max)
    grid = gaussian_blur(coords, xi, yi, zi, features=features, sigma=sigma)
    return grid


class VoxelRepresentation(Representation):
    """
    Converts RNA into a voxel based representation
    """

    def __init__(self, spacing=2, padding=3, sigma=1., coord_key=None, **kwargs):
        super().__init__(**kwargs)
        self.spacing = spacing
        self.padding = padding
        self.sigma = sigma
        self.coord_key = coord_key

    def __call__(self, rna_graph, features_dict):
        # If we need voxels, let's do the computations.
        # We redo the point cloud computations that are fast compared to voxels
        point_cloud_dict = get_point_cloud_dict(
            rna_graph, features_dict, sort=False, coord_key=self.coord_key
        )

        point_cloud_coords = point_cloud_dict['point_cloud_coords']

        output_dim = 0
        if "point_cloud_feats" in point_cloud_dict:
            stacked_feats = point_cloud_dict['point_cloud_feats']
            input_dim = stacked_feats.shape[1]
        # If no features are provided, use a one hot encoding
        else:
            stacked_feats = torch.ones(size=(len(point_cloud_coords), 1))
            input_dim = 1
        to_embed = [stacked_feats]
        if "point_cloud_targets" in point_cloud_dict:
            stacked_targets = point_cloud_dict['point_cloud_targets']
            output_dim = stacked_targets.shape[1]
            to_embed.append(stacked_targets)

        if output_dim > 0:
            features = torch.hstack((stacked_feats, stacked_targets))
        else:
            features = stacked_feats

        features = features.numpy()  # TODO : port in torch to avoid back and forth
        coords = point_cloud_coords.numpy()
        voxel_representation = get_grid(coords=coords, features=features,
                                        spacing=self.spacing, padding=self.padding, sigma=self.sigma)
        voxel_representation = torch.from_numpy(voxel_representation)

        res_dict = {'voxel_feats': voxel_representation[:input_dim]}
        if output_dim > 0:
            res_dict['voxel_target'] = voxel_representation[-output_dim:]
        return res_dict

    @property
    def name(self):
        return "voxel"

    def batch(self, samples):
        """
        Batch a list of voxel samples

        :param samples: A list of the output from this representation
        :return: a batched version of it.
        """
        voxel_batch = {}
        for key, value in samples[0].items():
            voxel_batch[key] = [sample[key] for sample in samples]
        return voxel_batch
