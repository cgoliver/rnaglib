import unittest

import networkx as nx
import torch

from rnaglib.dataset import RNADataset
from rnaglib.transforms import (
    ChainSplitTransform,
    FeaturesComputer,
    GVPGraphRepresentation,
    GraphRepresentation,
    PointCloudRepresentation,
    SequenceRepresentation,
    VoxelRepresentation,
)


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.default_dataset = RNADataset(debug=True)

    def test_add_representation(self):
        self.default_dataset.add_representation(GraphRepresentation())

    def test_sequence_representation(self):
        rep = SequenceRepresentation(framework="torch")
        splitter = ChainSplitTransform()
        feat = FeaturesComputer(nt_features="nt_code")
        g_chain = list(splitter(self.default_dataset[0]))[0]
        seq_g = rep(g_chain["rna"], feat(g_chain))
        self.assertEqual(len(seq_g), 2)
        self.assertEqual(seq_g[0].shape[0], g_chain["rna"].number_of_nodes())

    def test_point_cloud_representation(self):
        rep = PointCloudRepresentation()
        feat = FeaturesComputer(nt_features="nt_code")
        sample = self.default_dataset[0]
        pc = rep(sample["rna"], feat(sample))
        n_nodes = sample["rna"].number_of_nodes()
        self.assertEqual(pc["point_cloud_coords"].shape, (n_nodes, 3))
        self.assertEqual(len(pc["point_cloud_nodes"]), n_nodes)
        self.assertTrue(torch.isfinite(pc["point_cloud_coords"]).all())

        # Legacy C5prime_xyz graphs remain supported
        legacy_g = nx.DiGraph()
        legacy_g.add_node("1abc.A.1", nt_code="A", C5prime_xyz=[1.0, 2.0, 3.0])
        legacy_g.add_node("1abc.A.2", nt_code="U", C5prime_xyz=[4.0, 5.0, 6.0])
        legacy_pc = rep(legacy_g, {})
        self.assertEqual(legacy_pc["point_cloud_coords"].shape, (2, 3))

    def test_voxel_representation(self):
        rep = VoxelRepresentation(spacing=4.0, padding=2.0)
        feat = FeaturesComputer(nt_features="nt_code")
        sample = self.default_dataset[0]
        vox = rep(sample["rna"], feat(sample))
        self.assertIn("voxel_feats", vox)
        self.assertEqual(vox["voxel_feats"].ndim, 4)
        self.assertTrue(torch.isfinite(vox["voxel_feats"]).all())

    def test_gvp_graph_representation(self):
        feat = FeaturesComputer(nt_features="nt_code")
        knn_rep = GVPGraphRepresentation(graph_construction="knn", top_k=8)
        bp_rep = GVPGraphRepresentation(graph_construction="base_pair")

        # Verify on debug dataset graphs (including graphs with PDB insertion codes)
        checked = 0
        for item in self.default_dataset:
            g = item["rna"]
            has_icode = any(not n.split(".")[2].lstrip("-").isdigit() for n in g.nodes())
            if checked < 5 or has_icode:
                fdict = feat(item)
                d_knn = knn_rep(g, fdict)
                d_bp = bp_rep(g, fdict)
                self.assertEqual(d_knn.h_V[0].shape[0], d_knn.num_nodes)
                self.assertEqual(d_knn.edge_index.shape[0], 2)
                self.assertEqual(d_bp.edge_index.shape[0], 2)
                if d_knn.edge_index.numel() > 0:
                    self.assertLess(int(d_knn.edge_index.max()), d_knn.num_nodes)
                checked += 1

        # Verify synthetic graph with insertion codes, missing P coord, and no edges
        syn = nx.DiGraph(name="syn")
        syn.add_node("1syn.A.17", nt_code="A", chain_id="A", label_seq_id=1, xyz_P=None)
        syn.add_node("1syn.A.17A", nt_code="C", chain_id="A", label_seq_id=2, xyz_P=[1.0, 0.0, 0.0])
        syn.add_node("1syn.A.18", nt_code="G", chain_id="A", label_seq_id=3, xyz_P=[2.0, 1.0, 0.0])
        d_syn_knn = knn_rep(syn, {})
        d_syn_bp = bp_rep(syn, {})
        self.assertEqual(d_syn_knn.num_nodes, 2)
        self.assertEqual(d_syn_knn.edge_index.shape[0], 2)
        self.assertEqual(d_syn_bp.edge_index.shape, (2, 0))

        # Verify forward/backward unit vectors are zeroed across sequence discontinuities
        disc = nx.DiGraph(name="disc")
        disc.add_node("1dsc.A.1", nt_code="A", chain_id="A", label_seq_id=1, xyz_P=[0.0, 0.0, 0.0])
        disc.add_node("1dsc.A.2", nt_code="C", chain_id="A", label_seq_id=2, xyz_P=[1.0, 0.0, 0.0])
        disc.add_node("1dsc.A.5", nt_code="G", chain_id="A", label_seq_id=5, xyz_P=[0.0, 2.0, 0.0])
        disc.add_node("1dsc.A.6", nt_code="U", chain_id="A", label_seq_id=6, xyz_P=[0.0, 3.0, 0.0])
        d_disc = knn_rep(disc, {})
        # h_V[1] has shape (4, 2, 3): [:, 0, :] is forward vec, [:, 1, :] is backward vec
        vecs = d_disc.h_V[1]
        self.assertEqual(vecs.shape, (4, 2, 3))
        self.assertTrue(torch.allclose(vecs[0, 1], torch.zeros(3)))  # start of chunk 1: no backward
        self.assertTrue(torch.allclose(vecs[1, 0], torch.zeros(3)))  # end of chunk 1: no forward
        self.assertTrue(torch.allclose(vecs[2, 1], torch.zeros(3)))  # start of chunk 2: no backward
        self.assertTrue(torch.allclose(vecs[3, 0], torch.zeros(3)))  # end of chunk 2: no forward
        self.assertGreater(vecs[0, 0].norm().item(), 0.9)
        self.assertGreater(vecs[2, 0].norm().item(), 0.9)

    def test_remove_noncanonical_edges_and_multi_state_graph(self):
        from rnaglib.algorithms import remove_noncanonical_edges
        from rnaglib.transforms.represent.multi_state_graph import MultiStateGraphRepresentation

        g = nx.DiGraph(name="1syn")
        g.add_node("1syn.A.1", nt_code="A")
        g.add_node("1syn.A.2", nt_code="U")
        g.add_node("1syn.A.3", nt_code="G")
        g.add_edge("1syn.A.1", "1syn.A.2", LW="B53")
        g.add_edge("1syn.A.2", "1syn.A.1", LW="B35")
        g.add_edge("1syn.A.1", "1syn.A.3", LW="cWW")
        g.add_edge("1syn.A.2", "1syn.A.3", LW="tHS")

        g_canon = remove_noncanonical_edges(g)
        self.assertEqual(g.number_of_edges(), 4)  # original not mutated
        self.assertEqual(g_canon.number_of_edges(), 3)
        self.assertFalse(g_canon.has_edge("1syn.A.2", "1syn.A.3"))

        mg = nx.MultiDiGraph(name="1syn_mg")
        mg.add_edge("1syn.A.1", "1syn.A.2", LW="B53")
        mg.add_edge("1syn.A.1", "1syn.A.2", LW="tWH")
        mg_canon = remove_noncanonical_edges(mg)
        self.assertEqual(mg_canon.number_of_edges(), 1)

        rep = MultiStateGraphRepresentation(framework="pyg", canonical=True)
        feat = FeaturesComputer(nt_features="nt_code")
        fdict = feat({"rna": g})
        out = rep([g, g], [fdict, fdict])
        self.assertEqual(out.x.shape[0], 3)
        self.assertEqual(out.x.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
