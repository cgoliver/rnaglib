"""Unit and integration tests for RNA_VS (VirtualScreening) and shared pocket_utils."""

import copy
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import networkx as nx
import numpy as np
import torch
from rdkit.ML.Scoring import Scoring

from rnaglib.tasks import TASKS, VirtualScreening, get_task
from rnaglib.tasks.RNA_VS import (
    ATOM_FEATURE_DIM,
    InPocketRepresentation,
    LigandEncoder,
    MatchedDecoyBuilder,
    VSPygModel,
    bedroc_score,
    compute_vs_metrics,
    enrichment_factor,
    load_matched_decoy_pool,
    load_robin_hts,
)
from rnaglib.tasks.RNA_VS.build_data import build_vs_dataset, step4_split_by_rna_cluster
from rnaglib.transforms import GraphRepresentation
from rnaglib.utils.graph_io import dump_json
from rnaglib.utils.pocket_utils import jaccard


def _make_synthetic_entry(
    pdbid: str,
    chain: str,
    seq: str,
    ligand_code: str,
    resnum: int,
    core_indices: list[int],
    resolution: float = 2.0,
    fold_seed: int = 0,
    protein_binding_indices: set[int] | None = None,
) -> nx.DiGraph:
    """Create a synthetic DB v3.1.0 RNA entry graph with 4A/6A/8A ligand annotations and 3D coords."""
    g = nx.DiGraph()
    g.name = pdbid
    g.graph["pdbid"] = pdbid
    g.graph["name"] = pdbid
    g.graph["resolution_high"] = resolution
    g.graph["ligand_to_smiles"] = {}

    lig_entry = {"name": ligand_code, "id": [chain, f"H_{ligand_code}", resnum, " "]}
    core_set = set(core_indices)
    shell_set = {i for c in core_indices for i in range(max(0, c - 1), min(len(seq), c + 2))}

    rng = np.random.default_rng(fold_seed)
    pos = np.zeros(3, dtype=float)
    coords = []
    for _ in range(len(seq)):
        step = rng.normal(size=3)
        step = step / (np.linalg.norm(step) + 1e-8) * 6.0
        pos = pos + step
        coords.append(pos.tolist())

    nodes = []
    for idx, nt in enumerate(seq):
        nid = f"{pdbid}.{chain}.{idx + 1}"
        nodes.append(nid)
        xyz = coords[idx]
        g.add_node(
            nid,
            nt=nt,
            nt_code=nt,
            nt_full=nt,
            chain_id=chain,
            label_seq_id=idx + 1,
            xyz_P=xyz,
            xyz_centroid=xyz,
            is_modified=False,
            protein_binding=idx in (protein_binding_indices or set()),
            **{
                "binding_small-molecule-4.0A": lig_entry if idx in core_set else None,
                "binding_small-molecule-6.0A": lig_entry if idx in core_set else None,
                "binding_small-molecule-8.0A": lig_entry if idx in shell_set else None,
            },
        )
    for i in range(len(nodes) - 1):
        g.add_edge(nodes[i], nodes[i + 1], LW="B53")
        g.add_edge(nodes[i + 1], nodes[i], LW="B35")
    if len(nodes) >= 12:
        g.add_edge(nodes[0], nodes[-1], LW="cWW")
        g.add_edge(nodes[-1], nodes[0], LW="cWW")
    return g


class TestLigandEncodersAndDecoys(unittest.TestCase):
    def test_fingerprint_and_graph_encoders(self):
        smiles = [
            "c1ccccc1N(=O)=O",
            "CC(=O)O",
            "[Cl-]",
            "C[Si](C)(C)C",
        ]
        for enc_name, expected_dim in [("morgan", 1024), ("maccs", 166), ("graph", ATOM_FEATURE_DIM)]:
            enc = LigandEncoder(encoding=enc_name)
            self.assertEqual(enc.feature_dim, expected_dim)
            batch = enc.encode_list(smiles)
            if enc_name == "graph":
                self.assertEqual(batch.num_graphs, len(smiles))
                self.assertEqual(batch.x.shape[1], ATOM_FEATURE_DIM)
                self.assertTrue(torch.isfinite(batch.x).all())
                si_graph = enc.encode_one("C[Si](C)(C)C")
                self.assertEqual(int(si_graph.x[1, :10].argmax().item()), 9)  # "other", not Phosphorus
                arom = enc.encode_one("c1ccccc1")
                aliph = enc.encode_one("C1CCCCC1")
                self.assertTrue((arom.x[:, 27] == 1.0).all())
                self.assertTrue((aliph.x[:, 27] == 0.0).all())
                self.assertTrue((arom.x[:, 16 + 1] == 1.0).all())
                self.assertTrue((aliph.x[:, 16 + 2] == 1.0).all())
            else:
                self.assertEqual(batch.shape, (len(smiles), expected_dim))
                self.assertTrue(torch.isfinite(batch).all())

    def test_matched_decoy_builder_enforces_tanimoto_and_exclusions(self):
        pool = [
            "CCO", "CCCO", "CCCCO", "CCCCCO", "c1ccccc1", "c1ccc(O)cc1",
            "c1ccc(C)cc1", "CC(=O)Nc1ccccc1", "O=C(O)c1ccccc1", "CCN(CC)CC",
            "CC(C)CC(=O)O", "COc1ccccc1", "Fc1ccccc1", "Clc1ccccc1",
        ]
        builder = MatchedDecoyBuilder(background_smiles=pool, max_tanimoto=0.40)
        decoys = builder.select(["c1ccccc1"], n_per_active=5, min_decoys=5, max_decoys=10, excluded_smiles={"CCO"})
        self.assertNotIn("c1ccccc1", decoys)
        self.assertNotIn("CCO", decoys)
        self.assertGreaterEqual(len(decoys), 5)

    def test_ligand_encoder_picklable_and_deepcopyable(self):
        for enc_name in ("morgan", "maccs", "graph"):
            enc = LigandEncoder(encoding=enc_name)
            v1 = enc.encode_one("c1ccccc1")
            enc_p = pickle.loads(pickle.dumps(enc))
            enc_c = copy.deepcopy(enc)
            v2 = enc_p.encode_one("CC(=O)O")
            v3 = enc_c.encode_one("CC(=O)O")
            if enc_name == "graph":
                self.assertTrue(torch.equal(v2.x, v3.x))
            else:
                self.assertEqual(v1.shape[0], enc.feature_dim)
                self.assertTrue(torch.equal(v2, v3))


class TestMetricsAndAlignment(unittest.TestCase):
    def test_metrics_and_bedroc_match_rdkit(self):
        rng = np.random.default_rng(7)
        y = np.array([1] * 5 + [0] * 95, dtype=np.int64)
        scores = rng.normal(size=100)
        scores[:5] += 2.0

        m = compute_vs_metrics(scores, y)
        self.assertGreater(m["auroc"], 0.8)
        self.assertGreater(m["ef_5"], 1.0)

        order = np.argsort(-scores, kind="mergesort")
        rdkit_pairs = [[float(scores[i]), int(y[i])] for i in order]
        expected_bedroc = Scoring.CalcBEDROC(rdkit_pairs, col=1, alpha=20.0)
        self.assertAlmostEqual(bedroc_score(scores, y, alpha=20.0), expected_bedroc, places=5)

    def test_constant_scores_yield_random_ef_and_bedroc(self):
        y = np.array([1] * 5 + [0] * 95, dtype=np.int64)
        const = np.zeros(100, dtype=np.float64)
        self.assertAlmostEqual(enrichment_factor(const, y, frac=0.01), 1.0, places=6)
        self.assertAlmostEqual(enrichment_factor(const, y, frac=0.05), 1.0, places=6)
        self.assertAlmostEqual(enrichment_factor(const, y, frac=0.10), 1.0, places=6)
        # Random expected BEDROC(20) for 5% actives is ~0.05, never 1.0
        b = bedroc_score(const, y, alpha=20.0)
        self.assertTrue(np.isfinite(b))
        self.assertLess(b, 0.1)
        # Overflow-safe for very large alpha
        self.assertTrue(np.isfinite(bedroc_score(const, y, alpha=1000.0)))
        self.assertEqual(jaccard([], []), 0.0)

    def test_in_pocket_representation_matches_graph_residue_order(self):
        g = _make_synthetic_entry("9abc", "A", "ACGUACGUACGUAC", "PAR", 101, core_indices=[1, 2, 9, 10, 11])
        for n in g.nodes():
            idx = int(n.split(".")[-1]) - 1
            g.nodes[n]["in_pocket"] = idx in {1, 2, 9, 10, 11}
        rep_graph = GraphRepresentation(framework="pyg")
        rep_mask = InPocketRepresentation()

        feats = {"nt_features": {n: torch.tensor([float(g.nodes[n]["label_seq_id"])]) for n in g.nodes()}}
        data = rep_graph.to_pyg(g, feats)
        mask = rep_mask(g, feats)
        for label_seq_id, flag in zip(data.x.flatten().tolist(), mask):
            self.assertEqual(flag, (int(label_seq_id) - 1) in {1, 2, 9, 10, 11})


class TestVirtualScreeningEndToEnd(unittest.TestCase):
    def test_task_registered_in_tasks_and_get_task(self):
        self.assertIn("rna_vs", TASKS)
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            for i, (pid, code, seq) in enumerate(
                [
                    ("9t01", "PAR", "GGGGAAACCCCGGGGAAACCCCGGGGAA"),
                    ("9t02", "NMY", "AAACCCUUUGGGAAACCCUUUGGGAAAC"),
                    ("9t03", "FMN", "CGCGCGUUUAAACGCGCGUUUAAACGCG"),
                ]
            ):
                dump_json(str(gdir / f"{pid}.json"), _make_synthetic_entry(pid, "A", seq, code, 101, [3, 4, 5, 6, 7], fold_seed=i + 1))
            ta = get_task(
                root=Path(tmp) / "root",
                task_id="rna_vs",
                graph_path=gdir,
                recompute=True,
            )
            self.assertIsInstance(ta, VirtualScreening)
            self.assertEqual(len(ta.dataset), 3)

    def test_synthetic_build_robin_holdout_leak_checks_and_both_encodings(self):
        seqs = [
            ("9aa1", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, 1.8, 10),
            ("9aa2", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, 3.2, 10),  # duplicate (worse res)
            ("9bb1", "A", "AAACCCUUUGGGAAACCCUUUGGGAAAC", "NMY", 102, 2.0, 20),
            ("9cc1", "A", "CGCGCGUUUAAACGCGCGUUUAAACGCG", "FMN", 103, 2.1, 30),
            ("9dd1", "A", "UUUAAAGGGCCCUUUAAAGGGCCCUUUA", "ARG", 104, 1.9, 40),
            ("9ee1", "A", "GCGCAAACGCGCUUUGGGAAACCCGCGC", "TAC", 105, 2.2, 50),
            ("9ff1", "A", "AGAGAGCUUUCUCUAGAGAGCUUUAGAG", "MES", 106, 2.0, 60),  # excluded buffer
            ("2gdi", "A", "CUGAGAUUUAAAUCUCAGGGGCCCCUGA", "TPP", 201, 2.0, 70),  # ROBIN target
            ("3fu2", "A", "AGCUAGCUUUUUAGCUAGCUGGCCAGCU", "PRF", 202, 2.0, 80),  # ROBIN target
        ]
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            for pdbid, ch, seq, code, resnum, reso, fseed in seqs:
                g = _make_synthetic_entry(
                    pdbid, ch, seq, code, resnum, core_indices=[3, 4, 5, 6, 7], resolution=reso, fold_seed=fseed
                )
                dump_json(str(gdir / f"{pdbid}.json"), g)

            for encoding in ("morgan", "graph"):
                root = Path(tmp) / f"task_{encoding}"
                task = VirtualScreening(
                    root=root,
                    graph_path=gdir,
                    ligand_encoding=encoding,
                    recompute=True,
                )
                task.add_representation(GraphRepresentation(framework="pyg"))

                self.assertEqual(len(task.dataset), 7)
                self.assertNotIn("MES", {r["primary_ligand_code"] for r in task.pocket_records.values()})

                for item in task.dataset:
                    g = item["rna"]
                    self.assertNotIn("ligand_to_smiles", g.graph)
                    for _, nd in g.nodes(data=True):
                        self.assertFalse(any(k.startswith("binding_small-molecule") for k in nd))
                        self.assertIn("in_pocket", nd)

                train_clusters = {task.pocket_records[task._rna_name(i)]["molecule_cluster"] for i in task.train_ind}
                val_clusters = {task.pocket_records[task._rna_name(i)]["molecule_cluster"] for i in task.val_ind}
                test_clusters = {task.pocket_records[task._rna_name(i)]["molecule_cluster"] for i in task.test_ind}
                self.assertTrue(train_clusters.isdisjoint(val_clusters))
                self.assertTrue(train_clusters.isdisjoint(test_clusters))
                self.assertTrue(val_clusters.isdisjoint(test_clusters))
                test_pdbids = {task.pocket_records[task._rna_name(i)]["pdbid"] for i in task.test_ind}
                self.assertTrue({"2gdi", "3fu2"}.issubset(test_pdbids))

                # Zero train->test / val->test ligand leakage in pdb_decoys
                train_actives = {sm for i in task.train_ind for sm in task.pocket_records[task._rna_name(i)]["actives"]}
                val_actives = {sm for i in task.val_ind for sm in task.pocket_records[task._rna_name(i)]["actives"]}
                test_only_actives = {
                    sm for i in task.test_ind for sm in task.pocket_records[task._rna_name(i)]["actives"]
                } - train_actives - val_actives
                self.assertTrue(test_only_actives)
                for i in task.train_ind:
                    rec = task.pocket_records[task._rna_name(i)]
                    self.assertTrue(set(rec["pdb_decoys"]).isdisjoint(test_only_actives))
                    self.assertTrue(set(rec["pdb_decoys"]).issubset(train_actives))
                for i in task.val_ind:
                    rec = task.pocket_records[task._rna_name(i)]
                    self.assertTrue(set(rec["pdb_decoys"]).isdisjoint(test_only_actives))

                task.get_split_loaders(batch_size=2, shuffle=True, num_workers=0)
                model = VSPygModel.from_task(task, hidden_dim=16, num_layers=2, device="cpu")
                model.train_model(task, epochs=2, log_every=0)
                res = model.evaluate(task, split="test", include_rognan=True, robin_max_compounds=300)

                for key in (
                    "pdb_selectivity/auroc",
                    "pdb_selectivity/rognan_auroc",
                    "pdb_selectivity/delta_auroc",
                    "cross_pocket/auroc",
                    "matched_decoys/auroc",
                    "robin/auroc",
                    "robin/ef_5",
                    "robin/delta_auroc",
                ):
                    self.assertIn(key, res, msg=f"missing {key} for encoding={encoding}")
                    self.assertTrue(np.isfinite(res[key]), msg=f"non-finite {key}={res[key]}")
                self.assertEqual(res["robin/n_targets"], 2.0)

                other_enc = "graph" if encoding == "morgan" else "maccs"
                reloaded = VirtualScreening(root=root, ligand_encoding=other_enc, recompute=False)
                self.assertEqual(len(reloaded.dataset), len(task.dataset))
                self.assertEqual(reloaded.test_ind, task.test_ind)
                self.assertEqual(reloaded.metadata["ligand_encoding"], other_enc)
                self.assertEqual(reloaded.metadata["ligand_feature_dim"], reloaded.ligand_encoder.feature_dim)

                blinds = task.pocket_blind_baselines(split="test")
                for kind, vals in blinds.items():
                    self.assertAlmostEqual(vals["cross_pocket/auroc"], 0.5, places=6, msg=f"{kind} cheated cross_pocket")

    def test_protein_filter_molecule_length_and_rcsb_smiles_lookup(self):
        from rnaglib.transforms.annotate import small_molecule as sm_mod
        from rnaglib.utils.pocket_utils import pocket_protein_fraction

        fake_resp = mock.Mock()
        fake_resp.json.return_value = {"rcsb_chem_comp_descriptor": {"SMILES_stereo": "CCO"}}
        fake_resp.raise_for_status.return_value = None
        sm_mod.SMILES_CACHE.pop("_TEST_CCD", None)
        with mock.patch.object(sm_mod.requests, "get", return_value=fake_resp):
            self.assertEqual(sm_mod.get_smiles_from_rcsb("_TEST_CCD"), "CCO")
        sm_mod.SMILES_CACHE.pop("_TEST_CCD", None)

        g_rna = _make_synthetic_entry("9p01", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, [3, 4, 5, 6, 7], fold_seed=1)
        g_rnp = _make_synthetic_entry(
            "9p02", "A", "AAACCCUUUGGGAAACCCUUUGGGAAAC", "NMY", 102, [3, 4, 5, 6, 7], fold_seed=2,
            protein_binding_indices={3, 4, 5},
        )
        g_rna2 = _make_synthetic_entry("9p03", "A", "CGCGCGUUUAAACGCGCGUUUAAACGCG", "FMN", 103, [3, 4, 5, 6, 7], fold_seed=3)
        g_rna3 = _make_synthetic_entry("9p04", "A", "UUUAAAGGGCCCUUUAAAGGGCCCUUUA", "ARG", 104, [3, 4, 5, 6, 7], fold_seed=4)
        self.assertAlmostEqual(pocket_protein_fraction(g_rnp, [f"9p02.A.{i+1}" for i in [3, 4, 5, 6, 7]]), 0.6)

        bg = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "CC(=O)O"]
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            for g in (g_rna, g_rnp, g_rna2, g_rna3):
                dump_json(str(gdir / f"{g.name}.json"), g)

            g_strict, rec_strict, _, _ = build_vs_dataset(
                graph_dir=gdir,
                output_dataset_dir=Path(tmp) / "strict" / "dataset",
                molecule_dir=Path(tmp) / "strict" / "molecules",
                max_pocket_protein_frac=0.25,
                fetch_missing_smiles=False,
                background_smiles=bg,
            )
            self.assertEqual(len(g_strict), 3)
            self.assertNotIn("9p02", {r["pdbid"] for r in rec_strict.values()})

            g_all, rec_all, _, _ = build_vs_dataset(
                graph_dir=gdir,
                output_dataset_dir=Path(tmp) / "all" / "dataset",
                molecule_dir=Path(tmp) / "all" / "molecules",
                max_pocket_protein_frac=None,
                fetch_missing_smiles=False,
                background_smiles=bg,
            )
            self.assertEqual(len(g_all), 4)
            self.assertIn("9p02", {r["pdbid"] for r in rec_all.values()})

            g_big = _make_synthetic_entry("9p05", "A", "ACGU" * 15, "TAC", 105, [3, 4, 5, 6, 7], fold_seed=5)
            dump_json(str(gdir / "9p05.json"), g_big)
            g_len, rec_len, _, _ = build_vs_dataset(
                graph_dir=gdir,
                output_dataset_dir=Path(tmp) / "len_cap" / "dataset",
                molecule_dir=Path(tmp) / "len_cap" / "molecules",
                max_pocket_protein_frac=0.25,
                max_molecule_length=40,
                fetch_missing_smiles=False,
                background_smiles=bg,
            )
            self.assertEqual(len(g_len), 3)
            self.assertNotIn("9p05", {r["pdbid"] for r in rec_len.values()})

    def test_debug_db_v310_build_if_cached(self):
        debug_graphs = Path.home() / ".rnaglib/datasets/rnaglib-debug-3.1.0/graphs"
        if not debug_graphs.is_dir():
            self.skipTest("local DB v3.1.0 debug graphs not cached")
        with tempfile.TemporaryDirectory() as tmp:
            task = VirtualScreening(
                root=tmp,
                graph_path=debug_graphs,
                ligand_encoding="morgan",
                recompute=True,
            )
            task.add_representation(GraphRepresentation(framework="pyg"))
            self.assertGreaterEqual(len(task.dataset), 3)
            task.get_split_loaders(batch_size=2, shuffle=False, num_workers=0)
            model = VSPygModel.from_task(task, hidden_dim=16, num_layers=1, device="cpu")
            model.train_model(task, epochs=1, log_every=0)
            res = model.evaluate(task, split="test", regimes=("pdb_selectivity", "matched_decoys"), include_rognan=True)
            self.assertIn("pdb_selectivity/auroc", res)
            self.assertIn("matched_decoys/auroc", res)

    def test_robin_hts_and_chembl_decoy_bundles_integrity(self):
        robin = load_robin_hts()
        self.assertGreater(len(robin["smiles"]), 20000)
        self.assertGreater(len(robin["zero_hit_indices"]), 20000)
        self.assertEqual(set(robin["targets"].keys()), {"TPP", "ZTP", "SAM_ll", "PreQ1"})
        for t, spec in robin["targets"].items():
            self.assertGreater(len(spec["hit_indices"]), 100, msg=f"too few hits for {t}")

        chembl = load_matched_decoy_pool()
        self.assertGreater(len(chembl["smiles"]), 5000)
        self.assertTrue(set(chembl["smiles"]).isdisjoint(set(robin["smiles"])))

    def test_split_donor_with_dominant_locked_robin_clusters(self):
        # 10 locked ROBIN pockets in test, plus only 2 free clusters (size 1 each):
        # greedy allocation would put both free clusters in train leaving val empty unless
        # donor selection skips locked-only test and borrows from train.
        pocket_names = [f"rob_{i}" for i in range(10)] + ["free_a", "free_b"]
        pocket_records = {
            f"rob_{i}": {"molecule_cluster": "mol_rob", "pdbid": "2gdi", "robin_target": "TPP"}
            for i in range(10)
        }
        pocket_records["free_a"] = {"molecule_cluster": "mol_a", "pdbid": "9aa1", "robin_target": None}
        pocket_records["free_b"] = {"molecule_cluster": "mol_b", "pdbid": "9bb1", "robin_target": None}
        tr, va, te = step4_split_by_rna_cluster(pocket_names, pocket_records, robin_pdbids={"2gdi"}, seed=0)
        self.assertGreaterEqual(len(tr), 1)
        self.assertGreaterEqual(len(va), 1)
        self.assertEqual(len(te), 10)

    def test_none_ligand_name_does_not_crash_and_recompute_prunes_stale_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            g1 = _make_synthetic_entry("9n01", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, [3, 4, 5, 6, 7], fold_seed=1)
            # Inject an extra malformed ligand entry with name=None alongside valid PAR
            g1.nodes["9n01.A.1"]["binding_small-molecule-4.0A"] = {"name": None, "id": ["A", "H_UNK", 999, " "]}
            g2 = _make_synthetic_entry("9n02", "A", "AAACCCUUUGGGAAACCCUUUGGGAAAC", "NMY", 102, [3, 4, 5, 6, 7], fold_seed=2)
            g3 = _make_synthetic_entry("9n03", "A", "CGCGCGUUUAAACGCGCGUUUAAACGCG", "FMN", 103, [3, 4, 5, 6, 7], fold_seed=3)
            for g in (g1, g2, g3):
                dump_json(str(gdir / f"{g.name}.json"), g)

            root = Path(tmp) / "root"
            stale = root / "dataset" / "stale_pocket.json"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_text("{}")

            task = VirtualScreening(root=root, graph_path=gdir, recompute=True)
            self.assertEqual(len(task.dataset), 3)
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
