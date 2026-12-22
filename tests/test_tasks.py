import os
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile

import torch

from rnaglib.learning.task_models import PygModel
from rnaglib.transforms import GraphRepresentation
from rnaglib.dataset_transforms import RandomSplitter
from rnaglib.tasks import Task

from rnaglib.tasks import RNAGo
from rnaglib.tasks import ProteinBindingSite
from rnaglib.tasks import ChemicalModification
from rnaglib.tasks import InverseFolding
from rnaglib.tasks import gRNAde
from rnaglib.tasks import LigandIdentification
from rnaglib.tasks import BindingSite, BenchmarkBindingSite


class TaskTest(unittest.TestCase):
    default_dataset_params = {"debug": True, 
                              "in_memory": False, 
                              "precomputed": False,
                              "splitter": RandomSplitter()
                              }

    def check_task(self, task: Task):
        task.dataset.add_representation(GraphRepresentation(framework="pyg"))
        assert task.target_var is not None
        assert task.train_ind is not None
        assert task.test_ind is not None
        assert task.val_ind is not None

    def test_RNAGO(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = RNAGo(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_ProteinBindingSite(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = ProteinBindingSite(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_ChemicalModification(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = ChemicalModification(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_InverseFolding(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = InverseFolding(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_gRNAde(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = gRNAde(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    @unittest.skip("LigandIdentification is built from all-atom graphs (graph_path), which no debug download provides")
    def test_LigandIdentification(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = LigandIdentification(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_BindingSite(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = BindingSite(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_BenchmarkBindingSite(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = BenchmarkBindingSite(root=tmp, recompute=True, **self.default_dataset_params)
            self.check_task(ta)

    def test_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = ChemicalModification(root=tmp, **self.default_dataset_params)
            # prepare the data
            ta.add_representation(GraphRepresentation(framework="pyg"))
            ta.add_feature(feature="nt_code")
            # refresh loaders
            train_load, val_load, test_load = ta.get_split_loaders()
            loss, *outputs = ta.dummy_inference()
            ta.compute_metrics(*outputs)

    def test_pyg_model_binary_train_with_int_class_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            ta = ChemicalModification(root=tmp, recompute=True, **self.default_dataset_params)
            ta.add_representation(GraphRepresentation(framework="pyg"))
            ta.get_split_loaders(batch_size=4)
            model = PygModel.from_task(ta, hidden_channels=16, num_layers=1)
            model.train_model(ta, epochs=1)
            metrics = model.evaluate(ta, split="val")
            self.assertIn("loss", metrics)
            # Also verify compute_loss(weighted=True) and that reloading from metadata.json preserves int keys
            out = torch.zeros(4)
            target = torch.tensor([0.0, 1.0, 0.0, 1.0])
            loss_fresh = model.compute_loss(out, target, weighted=True, metadata=ta.metadata)
            reloaded = ChemicalModification(root=tmp, recompute=False, **self.default_dataset_params)
            self.assertTrue(all(isinstance(k, int) for k in reloaded.metadata["class_distribution"]))
            loss_reloaded = model.compute_loss(out, target, weighted=True, metadata=reloaded.metadata)
            self.assertAlmostEqual(loss_fresh.item(), loss_reloaded.item(), places=5)

    def test_import_rnaglib_does_not_import_forgi(self):
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
        res = subprocess.run(
            [sys.executable, "-c", "import sys, rnaglib; assert 'forgi' not in sys.modules"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_inverse_folding_two_tier_usalign_rule(self):
        import numpy as np
        from rnaglib.dataset_transforms import ClusterSplitter
        from rnaglib.tasks.RNA_IF.inverse_folding import _two_tier_usalign_similarity

        # 4 RNAs: [0]=16nt short helix, [1]=18nt short fold, [2]=20nt boundary fragment, [3]=120nt full fold
        lengths = np.array([16, 18, 20, 120])
        tm_long = np.array([
            [1.0, 0.50, 0.20, 0.15],  # (0,1): exact long_tm=0.50 -> MUST link even though min_len < 20
            [0.50, 1.0, 0.20, 0.25],
            [0.20, 0.20, 1.0, 0.25],
            [0.15, 0.25, 0.25, 1.0],
        ], dtype=np.float64)
        tm_short = np.array([
            [1.0, 0.60, 0.85, 0.85],  # (0,2), (0,3): 16nt < 20nt -> must NOT link even with short_tm=0.85
            [0.60, 1.0, 0.85, 0.85],  # (1,2), (1,3): 18nt < 20nt -> must NOT link
            [0.85, 0.85, 1.0, 0.70],  # (2,3): exact boundary min_len=20 and short_tm=0.70 -> MUST link
            [0.85, 0.85, 0.70, 1.0],
        ], dtype=np.float64)
        sim = _two_tier_usalign_similarity(
            tm_long, tm_short, lengths, molecule_tm=0.5, fragment_tm=0.7, fragment_min_len=20
        )
        # Matrix invariants
        np.testing.assert_allclose(np.diag(sim), 1.0)
        np.testing.assert_allclose(sim, sim.T)
        self.assertTrue(((sim >= 0.0) & (sim <= 1.0)).all())

        # Exact two-tier semantics
        self.assertGreaterEqual(sim[0, 1], 0.5)  # global fold tier (min_len < 20 still links when long_tm >= 0.5)
        self.assertLess(sim[0, 2], 0.5)          # short helix must not bridge
        self.assertLess(sim[0, 3], 0.5)          # short helix must not bridge
        self.assertLess(sim[1, 3], 0.5)          # <20nt fragment must not bridge
        self.assertGreaterEqual(sim[2, 3], 0.5)  # exact boundary (min_len=20, short_tm=0.70) must link

        # Verify ClusterSplitter clusters {0,1} and {2,3} cleanly from 1 - sim
        class _DummyDS:
            def __init__(self, dist):
                self.distances = {"USalign": dist}
        clusters = ClusterSplitter(distance_name="USalign", similarity_threshold=0.5).cluster_split(
            _DummyDS(1.0 - sim), frac=0, split=False
        )
        self.assertEqual(sorted(sorted(c) for c in clusters), [[0, 1], [2, 3]])

    def test_multiclass_logits_and_probabilities_pyg_and_gvp(self):
        import numpy as np
        from rnaglib.learning.gvp import GVPModel

        pyg_mc = PygModel(num_node_features=4, num_classes=4, hidden_channels=8, num_layers=1)
        gvp_mc = GVPModel(num_classes=4, num_layers=1)
        self.assertIsInstance(pyg_mc.final_activation, torch.nn.Identity)
        self.assertIsInstance(gvp_mc.final_activation, torch.nn.Identity)

        # Confident raw logits achieve near-0 CrossEntropyLoss (unlike sigmoid-squashed outputs floored at ~0.744)
        confident_logits = torch.tensor([[10.0, -10.0, -10.0, -10.0], [-10.0, 10.0, -10.0, -10.0]])
        targets_float = torch.tensor([0.0, 1.0])
        self.assertLess(pyg_mc.compute_loss(confident_logits, targets_float).item(), 1e-3)
        self.assertLess(gvp_mc.compute_loss(confident_logits, targets_float).item(), 1e-3)

        # End-to-end multiclass InverseFolding evaluation must produce normalized probabilities and valid AUC
        with tempfile.TemporaryDirectory() as tmp:
            ta = InverseFolding(root=tmp, recompute=True, **self.default_dataset_params)
            ta.add_representation(GraphRepresentation(framework="pyg"))
            ta.get_split_loaders(batch_size=4)
            model = PygModel.from_task(ta, hidden_channels=16, num_layers=1)
            self.assertIsInstance(model.final_activation, torch.nn.Identity)
            _, preds, probs, labels = model.inference(ta.val_dataloader)
            for p in probs:
                np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-5)
            metrics = model.evaluate(ta, split="val")
            self.assertIn("global_mean_auc", metrics)
            self.assertTrue(0.0 <= metrics["global_mean_auc"] <= 1.0)

            # Base ClassificationTask.compute_one_metric() requires row-normalized probs for multiclass roc_auc_score
            from rnaglib.tasks.task import ClassificationTask
            flat_preds = np.concatenate(preds)
            flat_probs = np.concatenate(probs)
            flat_labels = np.concatenate(labels)
            base_metrics = ClassificationTask.compute_one_metric(ta, flat_preds, flat_probs, flat_labels)
            self.assertIn("auc", base_metrics)
            self.assertTrue(0.0 <= base_metrics["auc"] <= 1.0)

    def test_natural_modifications_curation(self):
        import networkx as nx
        from rnaglib.config import NATURAL_RNA_MODIFICATIONS, is_biological_modification
        from rnaglib.transforms import BiologicalModificationAnnotator

        # Curated natural MODOMICS codes (including wybutosine alias YG, m3Y 3TD, s2C RSP, m3C JMH, etc.)
        for code in ("PSU", "H2U", "5MC", "YYG", "YG", "3TD", "RSP", "JMH", "U8U", "A1I9V", "3AU"):
            self.assertIn(code, NATURAL_RNA_MODIFICATIONS)
            self.assertTrue(is_biological_modification(code), msg=f"Expected {code} to be positive")

        # Canonical, synthetic/artefact, terminal, DNA, and conservatively excluded codes
        for code in ("A", "C", "G", "U", "GTP", "CCC", "5BU", "LCC", "UFT", "UNK", "DG", "I", "B8H"):
            self.assertFalse(is_biological_modification(code), msg=f"Expected {code} to be negative")

        g = nx.DiGraph()
        g.add_node("1evv.A.1", nt_full="G")
        g.add_node("1evv.A.37", nt_full="YG")
        g.add_node("1evv.A.55", nt_full="PSU")
        g.add_node("1evv.A.76", nt_full="5BU")
        annot = BiologicalModificationAnnotator()
        annot({"rna": g})
        self.assertFalse(g.nodes["1evv.A.1"]["is_biological_modification"])
        self.assertTrue(g.nodes["1evv.A.37"]["is_biological_modification"])
        self.assertTrue(g.nodes["1evv.A.55"]["is_biological_modification"])
        self.assertFalse(g.nodes["1evv.A.76"]["is_biological_modification"])
