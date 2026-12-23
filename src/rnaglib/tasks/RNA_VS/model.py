"""Simple PyG dual-encoder baseline for RNA_VS (standard BCE loss).

Designed as clean benchmarking infrastructure: any RNA structure encoder producing
a pocket embedding ``[B, d_rna]`` can be plugged into ``DualEncoderVSModel``
alongside either the fingerprint MLP (``"morgan"`` / ``"maccs"``) or 2D molecular
RGCN (``"graph"``) ligand encoder.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_add_pool
from torch_geometric.nn.aggr import AttentionalAggregation

from rnaglib.tasks.RNA_VS.ligands import ATOM_FEATURE_DIM, NUM_BOND_TYPES


class PocketRGCN(nn.Module):
    """Simple 2.5D RGCN pocket encoder with ``in_pocket``-masked attention pooling."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_rels: int = 20,
        dropout: float = 0.2,
        subset_pocket_nodes: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.subset_pocket_nodes = subset_pocket_nodes

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden_dim, hidden_dim, num_rels) for _ in range(num_layers)]
        )
        # LayerNorm (rather than BatchNorm) stays well-defined at batch_size=1 during per-pocket evaluation.
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.pool = AttentionalAggregation(gate_nn=nn.Linear(hidden_dim, 1))

    def forward(self, pocket_batch: dict) -> torch.Tensor:
        data = pocket_batch["graph"]
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        x = F.relu(self.input_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.dropout(F.relu(x), p=self.dropout, training=self.training)

        num_graphs = int(data.num_graphs)
        if self.subset_pocket_nodes and "in_pocket" in pocket_batch:
            mask = pocket_batch["in_pocket"].to(device=x.device, dtype=torch.bool)
            if mask.numel() == x.size(0) and mask.any():
                # Use scatter_add_ (supported on CPU/CUDA/MPS) to ensure every graph has >=1 pooled node
                per_graph_count = torch.zeros(num_graphs, dtype=torch.long, device=x.device)
                per_graph_count.scatter_add_(0, batch, mask.long())
                per_graph_any = per_graph_count > 0
                if per_graph_any.all():
                    return self.pool(x[mask], batch[mask], dim_size=num_graphs)
                effective_mask = mask | ~per_graph_any[batch]
                return self.pool(x[effective_mask], batch[effective_mask], dim_size=num_graphs)

        return self.pool(x, batch, dim_size=num_graphs)


class LigandFPEncoder(nn.Module):
    """Simple MLP encoder for fixed-length molecular fingerprints (Morgan / MACCS)."""

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 128, out_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LigandGraphEncoder(nn.Module):
    """Simple 2D molecular RGCN encoder for PyG ligand graphs."""

    def __init__(
        self,
        in_dim: int = ATOM_FEATURE_DIM,
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_layers: int = 3,
        num_rels: int = NUM_BOND_TYPES,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.dropout = dropout
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden_dim, hidden_dim, num_rels) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.proj = nn.Linear(hidden_dim * num_layers, out_dim)

    def forward(self, data) -> torch.Tensor:
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = F.relu(self.input_proj(x))
        jk = []
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index, edge_attr)
            h = norm(h)
            h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
            jk.append(h)
        pooled = global_add_pool(torch.cat(jk, dim=1), batch, size=int(data.num_graphs))
        return self.proj(pooled)


class DualEncoderVSModel(nn.Module):
    """Dual-encoder virtual screening model: ``[rna_emb, lig_emb] -> MLP -> logit``."""

    def __init__(
        self,
        rna_encoder: nn.Module,
        ligand_encoder: nn.Module,
        rna_dim: int = 64,
        lig_dim: int = 64,
        head_hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.rna_encoder = rna_encoder
        self.ligand_encoder = ligand_encoder
        self.head = nn.Sequential(
            nn.Linear(rna_dim + lig_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _move_pocket_batch(self, pocket_batch: dict) -> dict:
        dev = self.device
        return {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in pocket_batch.items()}

    def forward(self, pocket_batch: dict, ligands) -> torch.Tensor:
        pocket_batch = self._move_pocket_batch(pocket_batch)
        ligands = ligands.to(self.device)
        rna_emb = self.rna_encoder(pocket_batch)
        lig_emb = self.ligand_encoder(ligands)
        return self.head(torch.cat([rna_emb, lig_emb], dim=1)).squeeze(-1)

    @torch.no_grad()
    def encode_pocket(self, pocket_batch: dict) -> torch.Tensor:
        """Encode a single pocket (batch size 1) once for repeated ligand scoring."""
        pocket_batch = self._move_pocket_batch(pocket_batch)
        return self.rna_encoder(pocket_batch)  # [1, rna_dim]

    @torch.no_grad()
    def score_with_pocket_emb(self, rna_emb: torch.Tensor, ligands) -> torch.Tensor:
        """Score a pre-encoded pocket embedding against ``M`` candidate ligands."""
        ligands = ligands.to(self.device)
        lig_emb = self.ligand_encoder(ligands)  # [M, lig_dim]
        rna_exp = rna_emb.expand(lig_emb.size(0), -1)
        return self.head(torch.cat([rna_exp, lig_emb], dim=1)).squeeze(-1)

    @torch.no_grad()
    def predict_ligands(self, pocket_batch: dict, ligands) -> torch.Tensor:
        """Score a single pocket (batch size 1) against ``M`` candidate ligands."""
        return self.score_with_pocket_emb(self.encode_pocket(pocket_batch), ligands)


class VSPygModel:
    """Thin training/evaluation wrapper around ``DualEncoderVSModel`` using standard BCE loss."""

    @classmethod
    def from_task(cls, task, **model_args):
        meta = task.metadata
        lig_dim = (
            meta["ligand_feature_dim"]
            if "ligand_feature_dim" in meta
            else (task.ligand_encoder.feature_dim if task.ligand_encoder is not None else None)
        )
        return cls(
            num_node_features=meta["num_node_features"],
            ligand_encoding=meta.get("ligand_encoding", task.ligand_encoding),
            ligand_feature_dim=lig_dim,
            **model_args,
        )

    def __init__(
        self,
        num_node_features: int,
        ligand_encoding: str = "morgan",
        ligand_feature_dim: Optional[int] = None,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_unique_edge_attrs: int = 20,
        dropout_rate: float = 0.2,
        subset_pocket_nodes: bool = True,
        device: Optional[str] = None,
    ):
        self.ligand_encoding = ligand_encoding.lower()
        rna_encoder = PocketRGCN(
            in_dim=num_node_features,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_rels=num_unique_edge_attrs,
            dropout=dropout_rate,
            subset_pocket_nodes=subset_pocket_nodes,
        )
        if self.ligand_encoding == "graph":
            lig_encoder = LigandGraphEncoder(
                in_dim=ligand_feature_dim or ATOM_FEATURE_DIM,
                hidden_dim=hidden_dim,
                out_dim=hidden_dim,
                dropout=dropout_rate,
            )
        else:
            default_fp_dim = 166 if self.ligand_encoding == "maccs" else 1024
            lig_encoder = LigandFPEncoder(
                in_dim=ligand_feature_dim or default_fp_dim,
                hidden_dim=max(hidden_dim * 2, 128),
                out_dim=hidden_dim,
                dropout=dropout_rate,
            )

        self.model = DualEncoderVSModel(
            rna_encoder=rna_encoder,
            ligand_encoder=lig_encoder,
            rna_dim=hidden_dim,
            lig_dim=hidden_dim,
            head_hidden_dim=hidden_dim,
            dropout=dropout_rate,
        )
        # Plain BCE baseline by design (benchmarking infrastructure rather than a custom loss method).
        self.criterion = nn.BCEWithLogitsLoss()
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        self.optimizer = None
        self.configure_training()

    def configure_training(self, learning_rate: float = 1e-3, weight_decay: float = 0.0):
        self.model.to(self.device)
        self.criterion = self.criterion.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def _step_batch(self, batch: dict) -> torch.Tensor:
        ligands = batch["ligand"]["ligands"]
        actives = batch["ligand"]["actives"].to(self.device)
        logits = self.model(batch, ligands)
        return self.criterion(logits, actives)

    def train_model(self, task, epochs: int = 20, log_every: int = 5):
        if self.optimizer is None:
            self.configure_training()

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            for batch in task.train_dataloader:
                self.optimizer.zero_grad()
                loss = self._step_batch(batch)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for batch in task.val_dataloader:
                        val_loss += self._step_batch(batch).item()
                tr_avg = train_loss / max(1, len(task.train_dataloader))
                va_avg = val_loss / max(1, len(task.val_dataloader))
                print(f"Epoch {epoch:3d}: train_loss={tr_avg:.4f}, val_loss={va_avg:.4f}")

    def evaluate(self, task, **eval_kwargs) -> dict[str, float]:
        self.model.eval()
        return task.evaluate(self.model, **eval_kwargs)
