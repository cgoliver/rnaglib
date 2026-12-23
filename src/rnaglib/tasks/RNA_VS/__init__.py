from .ligands import (
    ATOM_FEATURE_DIM,
    NUM_BOND_TYPES,
    EvalLigandRepresentation,
    LigandEncoder,
    MatchedDecoyBuilder,
    MolFingerprintEncoder,
    MolGraphEncoder,
    TrainLigandRepresentation,
    canonicalize_smiles,
    load_matched_decoy_pool,
    load_robin_hts,
)
from .task import InPocketRepresentation, VirtualScreening, bedroc_score, compute_vs_metrics, enrichment_factor

_MODEL_EXPORTS = {
    "DualEncoderVSModel",
    "LigandFPEncoder",
    "LigandGraphEncoder",
    "PocketRGCN",
    "VSPygModel",
}


def __getattr__(name: str):
    """Lazily expose PyG model classes so importing ``rnaglib.tasks`` does not eagerly import ``torch_geometric``."""
    if name in _MODEL_EXPORTS:
        from . import model as _model

        return getattr(_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ATOM_FEATURE_DIM",
    "NUM_BOND_TYPES",
    "DualEncoderVSModel",
    "EvalLigandRepresentation",
    "InPocketRepresentation",
    "LigandEncoder",
    "LigandFPEncoder",
    "LigandGraphEncoder",
    "MatchedDecoyBuilder",
    "MolFingerprintEncoder",
    "MolGraphEncoder",
    "PocketRGCN",
    "TrainLigandRepresentation",
    "VSPygModel",
    "VirtualScreening",
    "bedroc_score",
    "canonicalize_smiles",
    "compute_vs_metrics",
    "enrichment_factor",
    "load_matched_decoy_pool",
    "load_robin_hts",
]
