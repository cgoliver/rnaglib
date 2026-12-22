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
