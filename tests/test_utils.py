import os
import shutil
import unittest

from rnaglib.utils import load_graph


class TestUtils(unittest.TestCase):
    def test_load_graph(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(current_dir, 'data', "1fmn.json")
        g = load_graph(data_path, multigraph=False)

    @unittest.skipUnless(shutil.which("locarna"), "locarna is not installed")
    def test_locarna_wrapper_no_crash(self):
        """Test locarna wrapper runs without crashing (returns None or completes correctly)"""
        from rnaglib.utils.wrappers import locarna_wrapper
        # Use two short RNA sequences
        locarna_wrapper('AAA', 'CCC')

    def test_cdhit_wrapper_no_crash(self):
        """Test cdhit wrapper runs without crashing (returns dicts correctly)"""
        from rnaglib.utils.wrappers import cdhit_wrapper
        # Dummy data
        res1, res2 = cdhit_wrapper(['seq1', 'seq2'], ['AA', 'CC'])
        assert isinstance(res1, dict)
        assert isinstance(res2, (dict, type(None), tuple, list))

    def test_clean_and_split_mmcif(self):
        import tempfile
        from pathlib import Path
        import gemmi
        from rnaglib.utils.misc import clean_mmcif, split_mmcif_by_chain

        cif_path = Path(__file__).resolve().parents[1] / "src" / "rnaglib" / "data" / "1evv.cif"
        with tempfile.TemporaryDirectory() as td:
            cleaned = Path(td) / "1evv_clean.cif"
            clean_mmcif(cif_path, cleaned)
            self.assertTrue(cleaned.exists())
            st = gemmi.read_structure(str(cleaned))
            self.assertGreater(len(st[0]), 0)

            split_paths = split_mmcif_by_chain(cif_path, output_dir=td)
            self.assertGreater(len(split_paths), 0)
            for p in split_paths:
                self.assertTrue(Path(p).exists())

        