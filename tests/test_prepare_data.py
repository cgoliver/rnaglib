import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

from rnaglib.prepare_data import build_graph_from_cif, fr3d_to_graph
from rnaglib.prepare_data.chopper import (
    block_pca,
    chop,
    chop_one_rna,
    graph_clean,
    graph_filter,
    pca_chop,
)
from rnaglib.prepare_data.khop_annotate import node_2_unordered_rings
from rnaglib.prepare_data.main import dir_setup, prepare_data_main
from rnaglib.prepare_data.retrieve_structures import load_csv
from rnaglib.utils import load_graph


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPrepareData(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        args = {
            "debug": True,
            "continu": False,
            "n_debug": 10,
            "num_workers": 4,
            "annotate": False,
            "chop": False,
            "one_mmcif": None,
            "tag": "test",
            "rna_source": "rcsb",
            "nr": True,
            "rnas": None,
            "atom_coords_to_store": ["P"],
            "include_stacking": False,
        }
        self.args = SimpleNamespace(**args)

    def test_fr3d_to_graph(self):
        cif_path = REPO_ROOT / "src" / "rnaglib" / "data" / "1evv.cif"
        graph = fr3d_to_graph(str(cif_path))
        self.assertIsInstance(graph, nx.Graph)
        self.assertGreater(graph.number_of_nodes(), 0)

    def test_database_build(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.args.structures_dir = Path(tmpdir) / "structures"
            self.args.output_dir = Path(tmpdir) / "build"
            prepare_data_main(self.args)

    def test_dir_setup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                output_dir=Path(tmpdir) / "output",
                tag="test_tag",
                annotate=False,
                chop=False,
            )
            build_dir = dir_setup(args)
            self.assertTrue(os.path.exists(build_dir))
            self.assertTrue(os.path.exists(os.path.join(build_dir, "graphs")))

    def test_dir_setup_with_annotate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                output_dir=Path(tmpdir) / "output",
                tag="test_tag",
                annotate=True,
                chop=False,
            )
            build_dir = dir_setup(args)
            self.assertTrue(os.path.exists(os.path.join(build_dir, "chops")))
            self.assertTrue(os.path.exists(os.path.join(build_dir, "annot")))

    def test_dir_setup_with_chop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                output_dir=Path(tmpdir) / "output",
                tag="test_tag",
                annotate=False,
                chop=True,
            )
            build_dir = dir_setup(args)
            self.assertTrue(os.path.exists(os.path.join(build_dir, "chops")))

    def test_build_graph_from_cif(self):
        cif_path = REPO_ROOT / "src" / "rnaglib" / "data" / "1evv.cif"
        with tempfile.TemporaryDirectory() as tmpdir:
            result = build_graph_from_cif(str(cif_path), dump_dir=Path(tmpdir))
            self.assertIsNotNone(result)
            self.assertTrue(os.path.exists(result))


class TestChopper(unittest.TestCase):
    def test_block_pca(self):
        residues = [
            ("node1", np.array([1.0, 2.0, 3.0])),
            ("node2", np.array([2.0, 3.0, 4.0])),
            ("node3", np.array([3.0, 4.0, 5.0])),
        ]
        pca_coords = block_pca(residues)
        self.assertEqual(pca_coords.shape, (3, 3))

    def test_pca_chop(self):
        residues = [
            ("node1", np.array([1.0, 2.0, 3.0])),
            ("node2", np.array([2.0, 3.0, 4.0])),
            ("node3", np.array([3.0, 4.0, 5.0])),
            ("node4", np.array([4.0, 5.0, 6.0])),
        ]
        s1, s2 = pca_chop(residues)
        self.assertEqual(len(s1) + len(s2), len(residues))
        self.assertGreater(len(s1), 0)
        self.assertGreater(len(s2), 0)

    def test_chop(self):
        residues = [
            (f"node{i}", np.array([float(i), float(i + 1), float(i + 2)]))
            for i in range(100)
        ]
        chops = list(chop(residues, max_size=50))
        self.assertGreater(len(chops), 0)
        for chop_residues in chops:
            self.assertLessEqual(len(chop_residues), 50)

    def test_graph_filter(self):
        G = nx.Graph()
        for i in range(15):
            G.add_node(i)
        G.add_edge(1, 2, LW="CWW")
        G.add_edge(2, 3, LW="B35")
        G.add_edge(3, 4, LW="TWW")
        self.assertTrue(graph_filter(G, max_nodes=10))

    def test_graph_filter_too_small(self):
        G = nx.Graph()
        G.add_edge(1, 2, LW="CWW")
        self.assertFalse(graph_filter(G, max_nodes=10))

    def test_graph_filter_only_canonical(self):
        G = nx.Graph()
        for i in range(15):
            G.add_node(i)
        G.add_edge(1, 2, LW="CWW")
        G.add_edge(2, 3, LW="B35")
        G.add_edge(3, 4, LW="B53")
        self.assertFalse(graph_filter(G, max_nodes=10))

    def test_graph_clean(self):
        G = nx.Graph(pdbid="test")
        G.add_edge(1, 2, LW="CWW")
        G.add_edge(2, 3, LW="B35")
        G.add_edge(3, 4, LW="TWW")
        G.add_node(5)
        subG = G.subgraph([1, 2, 3, 4]).copy()
        cleaned = graph_clean(G, subG, thresh=8)
        self.assertIsInstance(cleaned, nx.Graph)

    def test_chop_one_rna(self):
        G = nx.Graph(pdbid="test")
        for i in range(100):
            G.add_node(f"test.A.{i}", C5prime_xyz=np.array([float(i), float(i + 1), float(i + 2)]))
        for i in range(99):
            G.add_edge(f"test.A.{i}", f"test.A.{i + 1}", LW="CWW")
        subgraphs = chop_one_rna(G)
        self.assertIsInstance(subgraphs, list)

    def test_chop_one_rna_missing_coords(self):
        G = nx.Graph(pdbid="test")
        G.add_node("test.A.1")
        subgraphs = chop_one_rna(G)
        self.assertIsNotNone(subgraphs)


class TestKhopAnnotate(unittest.TestCase):
    def test_node_2_unordered_rings(self):
        test_data_path = REPO_ROOT / "tests" / "data" / "1fmn.json"
        G = load_graph(str(test_data_path))
        node = next(iter(G.nodes()))
        rings = node_2_unordered_rings(G, node, depth=2, hasher=None, hash_table=None)
        self.assertIn("node", rings)
        self.assertIn("edge", rings)
        self.assertIn("graphlet", rings)
        self.assertEqual(len(rings["node"]), 3)
        self.assertEqual(len(rings["edge"]), 3)
        self.assertEqual(len(rings["graphlet"]), 3)

    def test_node_2_unordered_rings_with_depth(self):
        test_data_path = REPO_ROOT / "tests" / "data" / "1fmn.json"
        G = load_graph(str(test_data_path))
        node = next(iter(G.nodes()))
        rings = node_2_unordered_rings(G, node, depth=3, hasher=None, hash_table=None)
        self.assertEqual(len(rings["node"]), 4)


class TestRetrieveStructures(unittest.TestCase):
    def test_load_csv(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("header1,header2\n")
            f.write("value1,1a9n\n")
            f.write("value2,1evv\n")
            csv_path = f.name
        try:
            repr_set = load_csv(csv_path, quiet=True)
            self.assertEqual(len(repr_set), 3)
            self.assertIn("1a9n", repr_set)
            self.assertIn("1evv", repr_set)
        finally:
            os.unlink(csv_path)

    def test_load_csv_empty(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("header1,header2\n")
            csv_path = f.name
        try:
            repr_set = load_csv(csv_path, quiet=True)
            self.assertIsInstance(repr_set, list)
        finally:
            os.unlink(csv_path)


if __name__ == "__main__":
    unittest.main()
