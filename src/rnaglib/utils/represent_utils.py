from functools import lru_cache
import torch


@lru_cache(maxsize=32)
def _rbf_centers_and_width(num_bins: int, min_distance: float, max_distance: float):
    width = (max_distance - min_distance) / (num_bins - 2)
    centers = torch.empty(num_bins, dtype=torch.float32)
    centers[0] = 1.0
    if num_bins > 2:
        centers[1:-1] = min_distance + width * (torch.arange(1, num_bins - 1, dtype=torch.float32) - 0.5)
    centers[-1] = max_distance
    return centers.view(1, -1), width


def rbf_expand(dists, num_bins: int = 64, min_distance=2.0, max_distance=22.0, gamma=None):
    centers, width = _rbf_centers_and_width(int(num_bins), float(min_distance), float(max_distance))
    if centers.device != dists.device or centers.dtype != dists.dtype:
        centers = centers.to(device=dists.device, dtype=dists.dtype)

    if gamma is None:
        gamma = 1.0 / (width ** 2)

    if dists.dim() == 0:
        dists = dists.view(1, 1)
    elif dists.dim() == 1:
        dists = dists.unsqueeze(-1)  # [E, 1]

    # Calculate standard Gaussian for all: [E, num_bins]
    diff = dists - centers
    rbf = torch.exp(-gamma * diff.pow(2))

    # Apply saturation to the tail: if dist > max_distance, force value to 1.0
    rbf[:, -1] = torch.where(dists[:, 0] > max_distance, 1.0, rbf[:, -1])

    return rbf