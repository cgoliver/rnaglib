"""Targeted unit tests for batched US-align computation in StructureDistanceComputer."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rnaglib.dataset import RNADataset
from rnaglib.dataset_transforms import StructureDistanceComputer
from rnaglib.dataset_transforms.structure_distance_computer import _run_usalign_block
from rnaglib.utils import US_align_wrapper
from rnaglib.utils.misc import filter_cif_with_res


class TestBatchStructureDistanceComputer(unittest.TestCase):
    @unittest.skipUnless(shutil.which("USalign") is not None, "USalign is not installed")
    def test_usalign_block_matches_pairwise_wrapper(self):
        ds = RNADataset(debug=True, in_memory=False)
        sub = ds.subset(list(range(min(6, len(ds)))))
        sdc = StructureDistanceComputer(
            name="USalign",
            structures_path=sub.structures_path,
            n_jobs=2,
            block_size=3,
        )
        sim_mat, kept = sdc.forward(sub)
        self.assertGreater(len(kept), 1)
        self.assertEqual(sim_mat.shape, (len(kept), len(kept)))
        np.testing.assert_allclose(np.diag(sim_mat), 1.0)
        np.testing.assert_allclose(sim_mat, sim_mat.T, equal_nan=True)

        # Verify block_size invariance (diagonal -dir vs multi-block -dir/-dir1/-dir2)
        sdc_single_block = StructureDistanceComputer(
            name="USalign",
            structures_path=sub.structures_path,
            n_jobs=1,
            block_size=64,
        )
        sim_mat_single, kept_single = sdc_single_block.forward(sub)
        self.assertEqual(kept, kept_single)
        np.testing.assert_allclose(sim_mat, sim_mat_single, atol=1e-6, equal_nan=True)

        # Cross-check against pairwise US_align_wrapper on the kept RNAs
        name_to_idx = {sub[i]["rna"].name: i for i in range(len(sub))}
        with tempfile.TemporaryDirectory() as td:
            cifs = []
            for name in kept:
                g = sub[name_to_idx[name]]["rna"]
                cif = Path(sub.structures_path) / f"{g.graph['pdbid'].lower()}.cif"
                reslist = []
                for n in g.nodes():
                    _, ch, pos = n.split(".")
                    ic = pos[-1] if not pos[-1].isdigit() else ""
                    reslist.append((ch, int(pos[:-1] if ic else pos), ic))
                out = os.path.join(td, f"{name}.cif")
                filter_cif_with_res(cif, reslist, out)
                cifs.append(out)
            for i in range(len(cifs)):
                for j in range(i + 1, len(cifs)):
                    w = US_align_wrapper(cifs[i], cifs[j])
                    self.assertEqual(w is None, bool(np.isnan(sim_mat[i, j])))
                    if w is not None:
                        self.assertAlmostEqual(sim_mat[i, j], w, delta=2e-4)

    def test_empty_and_single_rna_dataset(self):
        sdc = StructureDistanceComputer(name="USalign", n_jobs=-2)
        sim_empty, kept_empty = sdc.forward([])
        self.assertEqual(sim_empty.shape, (0, 0))
        self.assertEqual(kept_empty, [])

        ds = RNADataset(debug=True, in_memory=False)
        sub = ds.subset([0])
        sim_mat, kept = sdc.forward(sub)
        self.assertEqual(sim_mat.shape, (1, 1))
        self.assertEqual(sim_mat[0, 0], 1.0)
        self.assertEqual(len(kept), 1)

    def test_bisection_dotted_names_and_list_cleanup(self):
        """Mocked test verifying diagonal bisection on rc!=0, dotted/underscored names, NaN guard, and temp-file cleanup."""
        with tempfile.TemporaryDirectory() as td:
            names = ["1a9n_1", "1a9n.A", "bad_cif"]
            for n in names:
                (Path(td) / f"{n}.cif").write_text("dummy")

            def _fake_run(cmd, **kwargs):
                # Diagonal call uses -dir <tmpdir> <list>; off-diagonal uses -dir1 ... -dir2 ...
                if "-dir" in cmd:
                    lf = Path(cmd[cmd.index("-dir") + 2]).read_text().splitlines()
                    if "bad_cif.cif" in lf:
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="parse error")
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout="#PDBchain1\tPDBchain2\tTM1\tTM2\n1a9n_1.cif:A\t1a9n.A.cif:A\t0.7200\t0.8100\n",
                        stderr="",
                    )
                la = Path(cmd[cmd.index("-dir1") + 2]).read_text().splitlines()
                lb = Path(cmd[cmd.index("-dir2") + 2]).read_text().splitlines()
                if "bad_cif.cif" in la or "bad_cif.cif" in lb:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="parse error")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            def _fake_wrapper(p1, p2):
                if "bad_cif" in str(p1) or "bad_cif" in str(p2):
                    return None
                return 0.81

            with patch("rnaglib.dataset_transforms.structure_distance_computer.subprocess.run", side_effect=_fake_run), \
                 patch("rnaglib.dataset_transforms.structure_distance_computer.US_align_wrapper", side_effect=_fake_wrapper):
                pairs = _run_usalign_block(td, names, names, tag="diag0", is_diag=True)

            self.assertEqual(pairs, [("1a9n_1", "1a9n.A", 0.81)])
            # No temporary list_*.txt files should remain in tmpdir
            self.assertEqual(list(Path(td).glob("list_*.txt")), [])
