"""Fast, comprehensive unit and integration tests for RNA_VS (VirtualScreening) and pocket_utils."""

import copy
import pickle
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import networkx as nx
import numpy as np
import pandas as pd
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
from rnaglib.tasks.RNA_VS.build_data import (
    build_vs_dataset,
    step3_dedup_and_merge_sites,
    step4_split_by_rna_cluster,
)
from rnaglib.transforms import GraphRepresentation
from rnaglib.utils.graph_io import dump_json
from rnaglib.utils.pocket_utils import (
    RrnaMapper,
    bfs_expand_nodes,
    cluster_molecules_usalign_seq,
    jaccard,
    pocket_protein_fraction,
    strip_ligand_leakage,
    write_chain_pdb,
)

# 25 real canonical ChEMBL SMILES sliced once for fast synthetic task builds (avoids
# re-fingerprinting all 6,099 ChEMBL compounds across repeated synthetic unit tests).
_FAST_CHEMBL_POOL = {"smiles": load_matched_decoy_pool()["smiles"][:25]}


def _patch_fast_decoy_pool():
    return mock.patch("rnaglib.tasks.RNA_VS.ligands.load_matched_decoy_pool", return_value=_FAST_CHEMBL_POOL)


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


class TestPocketUtils(unittest.TestCase):
    def test_jaccard_bfs_and_leakage_stripping(self):
        self.assertEqual(jaccard([], []), 0.0)
        self.assertAlmostEqual(jaccard([1, 2], [2, 3]), 1.0 / 3.0)

        g = nx.DiGraph()
        g.add_edges_from([("a", "b"), ("c", "b"), ("c", "d")])
        # Undirected 1-hop expansion from "b" should include incoming predecessor "c"
        self.assertEqual(bfs_expand_nodes(g, ["b"], depth=1), {"a", "b", "c"})
        self.assertEqual(bfs_expand_nodes(g, ["b"], depth=2), {"a", "b", "c", "d"})

        g.graph["ligand_to_smiles"] = {"PAR": "CCO"}
        g.nodes["a"]["binding_small-molecule-4.0A"] = {"name": "PAR", "id": ["A", "H_PAR", 1, " "]}
        g.nodes["b"]["binding_small-molecule-8.0A"] = {"name": "PAR", "id": ["A", "H_PAR", 1, " "]}
        strip_ligand_leakage(g)
        self.assertNotIn("ligand_to_smiles", g.graph)
        for _, nd in g.nodes(data=True):
            self.assertFalse(any(k.startswith("binding_small-molecule") for k in nd))

    def test_rrna_mapper_score_guard_and_expansion_fallback(self):
        mapper = RrnaMapper(rrna_min_length=700, min_rrna_score=0.5)
        # An artificial homopolymer should fail the rRNA alignment score threshold
        self.assertIsNone(mapper.map_rrna("A" * 720))

        # Unmapped expansion-segment residues (empty E. coli mapping) fall back to seq_hash:pos
        g = _make_synthetic_entry("9exp", "A", "ACGUACGUACGU", "PAR", 1, [2, 3, 4, 5, 6])
        order = sorted(g.nodes(), key=lambda n: g.nodes[n]["label_seq_id"])
        chains = {"A": (order, "ACGUACGUACGU")}
        large_chains = {"A": ("LSU", {})}  # empty mapping simulates unaligned expansion segment
        mol, main_ch, site, _, _ = mapper.site_identity(g, chains, large_chains, order[2:7], order[1:8])
        self.assertEqual(mol, "rRNA_LSU")
        self.assertEqual(main_ch, "A")
        self.assertEqual(len(site), 5)
        self.assertTrue(all(isinstance(p, str) and ":" in p for p in site))

    def test_write_chain_pdb_and_seq_clustering_without_usalign(self):
        g1 = _make_synthetic_entry("9c01", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 1, [3, 4, 5, 6, 7], fold_seed=1)
        g2 = _make_synthetic_entry("9c02", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAC", "PAR", 1, [3, 4, 5, 6, 7], fold_seed=2)
        g3 = _make_synthetic_entry("9c03", "A", "UUUAAACCCGGGUUUAAACCCGGGUUUA", "NMY", 1, [3, 4, 5, 6, 7], fold_seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            n_atoms = write_chain_pdb(g1, list(g1.nodes()), mdir / "m1.pdb", allow_backbone_proxy=True)
            self.assertEqual(n_atoms, g1.number_of_nodes())
            self.assertIn(" C3' ", (mdir / "m1.pdb").read_text())

            mseqs = {
                "m1": "GGGGAAACCCCGGGGAAACCCCGGGGAA",
                "m2": "GGGGAAACCCCGGGGAAACCCCGGGGAC",  # 27/28 = 96.4% identical -> clusters with m1
                "m3": "UUUAAACCCGGGUUUAAACCCGGGUUUA",  # unrelated -> separate cluster
            }
            with mock.patch.object(shutil, "which", return_value=None):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    clusters = cluster_molecules_usalign_seq(mseqs.keys(), mseqs, mdir, molecule_seq_identity=0.9)
            self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))
            self.assertEqual(clusters["m1"], clusters["m2"])
            self.assertNotEqual(clusters["m1"], clusters["m3"])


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
                # Empty / unparseable SMILES returns a valid 0-atom Data object
                empty = enc.encode_one("not_a_smiles")
                self.assertEqual(tuple(empty.x.shape), (0, ATOM_FEATURE_DIM))
            else:
                self.assertEqual(batch.shape, (len(smiles), expected_dim))
                self.assertTrue(torch.isfinite(batch).all())

    def test_matched_decoy_builder_enforces_tanimoto_dedup_and_exclusions(self):
        # Include non-canonical duplicate "OCC" == "CCO" to verify canonical deduplication
        pool = [
            "CCO", "OCC", "CCCO", "CCCCO", "CCCCCO", "c1ccccc1", "c1ccc(O)cc1",
            "c1ccc(C)cc1", "CC(=O)Nc1ccccc1", "O=C(O)c1ccccc1", "CCN(CC)CC",
            "CC(C)CC(=O)O", "COc1ccccc1", "Fc1ccccc1", "Clc1ccccc1",
        ]
        builder = MatchedDecoyBuilder(background_smiles=pool, max_tanimoto=0.40)
        self.assertEqual(len(builder.pool_smiles), len(set(builder.pool_smiles)))
        decoys = builder.select(["c1ccccc1"], n_per_active=5, min_decoys=5, max_decoys=10, excluded_smiles={"OCC"})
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

    def test_bundled_robin_and_chembl_pools_integrity(self):
        robin = load_robin_hts()
        self.assertGreater(len(robin["smiles"]), 20000)
        self.assertGreater(len(robin["zero_hit_indices"]), 20000)
        self.assertEqual(set(robin["targets"].keys()), {"TPP", "ZTP", "SAM_ll", "PreQ1"})
        for t, spec in robin["targets"].items():
            self.assertGreater(len(spec["hit_indices"]), 100, msg=f"too few hits for {t}")

        chembl = load_matched_decoy_pool()
        self.assertGreater(len(chembl["smiles"]), 5000)
        self.assertTrue(set(chembl["smiles"]).isdisjoint(set(robin["smiles"])))


class TestMetricsAndModels(unittest.TestCase):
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
        b = bedroc_score(const, y, alpha=20.0)
        self.assertTrue(np.isfinite(b))
        self.assertLess(b, 0.1)
        self.assertTrue(np.isfinite(bedroc_score(const, y, alpha=1000.0)))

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

    def test_pocket_rgcn_all_false_mask_and_cached_pocket_equivalence(self):
        from torch_geometric.data import Batch, Data

        g1 = Data(x=torch.randn(5, 5), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), edge_attr=torch.tensor([0, 1, 0]))
        g2 = Data(x=torch.randn(4, 5), edge_index=torch.tensor([[0, 1], [1, 2]]), edge_attr=torch.tensor([0, 0]))
        batch2 = {
            "graph": Batch.from_data_list([g1, g2]),
            # First graph has valid in_pocket nodes; second graph has ALL False -> fallback path
            "in_pocket": torch.tensor([True, True, False, False, False, False, False, False, False]),
        }
        batch1 = {
            "graph": Batch.from_data_list([g1]),
            "in_pocket": torch.tensor([True, True, False, False, False]),
        }
        for enc_name in ("morgan", "graph"):
            lig_enc = LigandEncoder(encoding=enc_name)
            lig2 = lig_enc.encode_list(["CCO", "c1ccccc1"])
            lig3 = lig_enc.encode_list(["CCO", "c1ccccc1", "CC(=O)O"])
            wrapper = VSPygModel(num_node_features=5, ligand_encoding=enc_name, hidden_dim=16, num_layers=2, device="cpu")
            wrapper.model.train()
            out2 = wrapper.model(batch2, lig2)
            self.assertEqual(tuple(out2.shape), (2,))
            self.assertTrue(torch.isfinite(out2).all())
            out2.sum().backward()

            # Cached pocket embedding path must match predict_ligands exactly at batch_size=1
            wrapper.model.eval()
            direct = wrapper.model.predict_ligands(batch1, lig3)
            cached = wrapper.model.score_with_pocket_emb(wrapper.model.encode_pocket(batch1), lig3)
            self.assertTrue(torch.allclose(direct, cached, atol=1e-6))


class TestBuildPipelineStages(unittest.TestCase):
    def test_stage3_multi_ligand_merge_dedup_and_per_molecule_cap(self):
        def _pocket(name, mol, code, smiles, positions, reso=2.0, robin=None):
            g = nx.DiGraph()
            g.name = name
            g.graph.update(
                {
                    "name": name,
                    "pdbid": name[:4],
                    "molecule": mol,
                    "molecule_cluster": "mol_0",
                    "ligand_code": code,
                    "ligand_smiles": smiles,
                    "site_positions": positions,
                    "resolution_high": reso,
                    "robin_target": robin,
                }
            )
            return g

        pockets = [
            # Duplicate deposition of same (mol, ligand, site): better resolution 1.5 wins
            _pocket("9a01_PAR_0", "m1", "PAR", "CCO", [1, 2, 3, 4], reso=3.0),
            _pocket("9a02_PAR_0", "m1", "PAR", "CCO", [1, 2, 3, 4], reso=1.5),
            # Different ligand at overlapping site (Jaccard = 3/5 = 0.60 >= 0.25) -> merges into multi-active pocket
            _pocket("9a03_NMY_0", "m1", "NMY", "CCCO", [2, 3, 4, 5], reso=2.0),
            # Disjoint sites on same molecule (6 extra sites -> total 7 sites, capped at MAX_SITES_PER_MOLECULE=5)
            _pocket("9a04_FMN_0", "m1", "FMN", "CCCCO", [10, 11, 12, 13], reso=2.2),
            _pocket("9a05_ARG_0", "m1", "ARG", "CCCCCO", [20, 21, 22, 23], reso=2.3),
            _pocket("9a06_TAC_0", "m1", "TAC", "c1ccccc1", [30, 31, 32, 33], reso=2.4),
            _pocket("9a07_TPP_0", "m1", "TPP", "c1ccncc1", [40, 41, 42, 43], reso=2.5, robin="TPP"),
            _pocket("9a08_PRF_0", "m1", "PRF", "CC(=O)O", [50, 51, 52, 53], reso=3.5),
            _pocket("9a09_AMZ_0", "m1", "AMZ", "CCN", [60, 61, 62, 63], reso=3.9),
        ]
        merged, recs = step3_dedup_and_merge_sites(pockets)
        self.assertEqual(len(merged), 5)  # capped at MAX_SITES_PER_MOLECULE
        self.assertIn("9a07_TPP_0", recs)  # ROBIN target prioritized
        self.assertIn("9a02_PAR_0", recs)  # 1.5 A beat 3.0 A and absorbed NMY
        self.assertNotIn("9a01_PAR_0", recs)
        self.assertEqual(recs["9a02_PAR_0"]["actives"], ["CCCO", "CCO"])

    def test_stage4_split_donor_with_dominant_locked_robin_clusters(self):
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

    def test_protein_filter_molecule_length_and_rcsb_smiles_lookup(self):
        from rnaglib.transforms.annotate import small_molecule as sm_mod

        fake_resp = mock.Mock()
        fake_resp.json.return_value = {"rcsb_chem_comp_descriptor": {"SMILES_stereo": "CCO"}}
        fake_resp.raise_for_status.return_value = None
        sm_mod.SMILES_CACHE.pop("_TEST_CCD", None)
        with mock.patch.object(sm_mod.requests, "get", return_value=fake_resp):
            self.assertEqual(sm_mod.get_smiles_from_rcsb("_TEST_CCD"), "CCO")
        sm_mod.SMILES_CACHE.pop("_TEST_CCD", None)

        # Explicit JSON null descriptor must return None cleanly without AttributeError
        fake_null = mock.Mock()
        fake_null.json.return_value = {"rcsb_chem_comp_descriptor": None}
        fake_null.raise_for_status.return_value = None
        with mock.patch.object(sm_mod.requests, "get", return_value=fake_null):
            self.assertIsNone(sm_mod.get_smiles_from_rcsb("_TEST_NULL"))
        sm_mod.SMILES_CACHE.pop("_TEST_NULL", None)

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

    def test_none_ligand_name_and_stale_json_pruning(self):
        with _patch_fast_decoy_pool(), tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            g1 = _make_synthetic_entry("9n01", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, [3, 4, 5, 6, 7], fold_seed=1)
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


class TestVirtualScreeningEndToEnd(unittest.TestCase):
    def test_task_registered_in_tasks_and_get_task(self):
        self.assertIn("rna_vs", TASKS)
        with _patch_fast_decoy_pool(), tempfile.TemporaryDirectory() as tmp:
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
            ta = get_task(root=Path(tmp) / "root", task_id="rna_vs", graph_path=gdir, recompute=True)
            self.assertIsInstance(ta, VirtualScreening)
            self.assertEqual(len(ta.dataset), 3)

    def test_end_to_end_leak_checks_encodings_reload_csv_and_describe(self):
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
        with _patch_fast_decoy_pool(), tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            for pdbid, ch, seq, code, resnum, reso, fseed in seqs:
                g = _make_synthetic_entry(
                    pdbid, ch, seq, code, resnum, core_indices=[3, 4, 5, 6, 7], resolution=reso, fold_seed=fseed
                )
                dump_json(str(gdir / f"{pdbid}.json"), g)

            for encoding in ("morgan", "graph"):
                root = Path(tmp) / f"task_{encoding}"
                task = VirtualScreening(root=root, graph_path=gdir, ligand_encoding=encoding, recompute=True)
                task.add_representation(GraphRepresentation(framework="pyg"))

                self.assertEqual(len(task.dataset), 7)
                self.assertNotIn("MES", {r["primary_ligand_code"] for r in task.pocket_records.values()})

                # No ligand annotation leakage inside pocket graphs
                for item in task.dataset:
                    g = item["rna"]
                    self.assertNotIn("ligand_to_smiles", g.graph)
                    for _, nd in g.nodes(data=True):
                        self.assertFalse(any(k.startswith("binding_small-molecule") for k in nd))
                        self.assertIn("in_pocket", nd)

                # Strict cluster separation + ROBIN targets locked in test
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

                # Reloading with different ligand_encoding and include_in_pocket_feature updates metadata cleanly
                other_enc = "graph" if encoding == "morgan" else "maccs"
                reloaded = VirtualScreening(
                    root=root,
                    ligand_encoding=other_enc,
                    train_negative_mode="mixed",
                    include_in_pocket_feature=False,
                    recompute=False,
                )
                self.assertEqual(len(reloaded.dataset), len(task.dataset))
                self.assertEqual(reloaded.test_ind, task.test_ind)
                self.assertEqual(reloaded.metadata["ligand_encoding"], other_enc)
                self.assertEqual(reloaded.metadata["ligand_feature_dim"], reloaded.ligand_encoder.feature_dim)
                self.assertEqual(reloaded.metadata["num_node_features"], task.metadata["num_node_features"] - 1)
                self.assertEqual(set(reloaded.describe().keys()), set(task.describe().keys()))

                csv_path = Path(tmp) / f"summary_{encoding}.csv"
                reloaded.to_csv(csv_path)
                df = pd.read_csv(csv_path)
                self.assertEqual(len(df), 7)

                blinds = task.pocket_blind_baselines(split="test")
                for kind, vals in blinds.items():
                    self.assertAlmostEqual(vals["cross_pocket/auroc"], 0.5, places=6, msg=f"{kind} cheated cross_pocket")

    def test_rognan_cross_cluster_swaps_and_pocket_blind_custom_model(self):
        # 2 homolog pockets in cluster_A sharing the same active (PAR), plus 1 distinct pocket in cluster_B (FMN)
        with _patch_fast_decoy_pool(), tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            entries = [
                ("9aa1", "A", "GGGGAAACCCCGGGGAAACCCCGGGGAA", "PAR", 101, 10),
                ("9bb1", "A", "AAACCCUUUGGGAAACCCUUUGGGAAAC", "NMY", 102, 20),
                ("9cc1", "A", "CGCGCGUUUAAACGCGCGUUUAAACGCG", "FMN", 103, 30),
                ("2gdi", "A", "CUGAGAUUUAAAUCUCAGGGGCCCCUGA", "TPP", 201, 70),
                ("3fu2", "A", "AGCUAGCUUUUUAGCUAGCUGGCCAGCU", "PRF", 202, 80),
            ]
            for pdbid, ch, seq, code, resnum, fseed in entries:
                dump_json(str(gdir / f"{pdbid}.json"), _make_synthetic_entry(pdbid, ch, seq, code, resnum, [3, 4, 5, 6, 7], fold_seed=fseed))

            task = VirtualScreening(root=Path(tmp) / "root", graph_path=gdir, ligand_encoding="morgan", recompute=True)
            task.add_representation(GraphRepresentation(framework="pyg"))

            # 1) Minimal duck-typed pocket-blind model (predict_ligands ONLY, no encode_pocket):
            #    must get delta_auroc == 0.0 and cross_pocket/auroc == 0.5000.
            class _PocketBlindModel:
                def predict_ligands(self, pocket_batch, lig_batch):
                    return lig_batch.float().sum(dim=1)

            res = task.evaluate(
                _PocketBlindModel(),
                split="test",
                regimes=("pdb_selectivity", "cross_pocket", "matched_decoys"),
                include_rognan=True,
            )
            self.assertAlmostEqual(res["pdb_selectivity/delta_auroc"], 0.0, places=6)
            self.assertAlmostEqual(res["matched_decoys/delta_auroc"], 0.0, places=6)
            self.assertAlmostEqual(res["cross_pocket/auroc"], 0.5, places=6)

            # 2) Verify Rognan partner selection never swaps with same-cluster homologs when cross-cluster exists:
            #    inject two same-cluster pockets + one distinct-cluster pocket into _evaluate_regime directly.
            fake_records = {
                "p_hom1": {"molecule_cluster": "cl_A", "actives": ["CCO"], "pdb_decoys": ["CCC", "CCCC"], "all_unseen_actives": True},
                "p_hom2": {"molecule_cluster": "cl_A", "actives": ["CCO"], "pdb_decoys": ["CCC", "CCCC"], "all_unseen_actives": True},
                "p_diff": {"molecule_cluster": "cl_B", "actives": ["c1ccccc1"], "pdb_decoys": ["CCC", "CCCC"], "all_unseen_actives": True},
            }
            orig_records = task.pocket_records
            task.pocket_records = fake_records
            seen_pairs = []

            class _PairRecorder:
                def predict_ligands(self, pocket_batch, lig_batch):
                    seen_pairs.append(pocket_batch["tag"])
                    return np.linspace(1.0, 0.0, lig_batch.shape[0])

            try:
                pocket_batches = [(k, {"tag": k}) for k in ("p_hom1", "p_hom2", "p_diff")]
                task._evaluate_regime(_PairRecorder(), pocket_batches, decoy_mode="pdb_selectivity", include_rognan=True)
            finally:
                task.pocket_records = orig_records

            # First 3 calls are native (p_hom1, p_hom2, p_diff); swaps for p_hom1 & p_hom2 MUST pick p_diff only!
            swap_tags = seen_pairs[3:]
            self.assertEqual(swap_tags[:2], ["p_diff", "p_diff"])

    def test_robin_homodimer_dedup_and_full_library_score_reuse(self):
        # Verify two symmetric chains of the same ROBIN target deduplicate to 1 canonical pocket,
        # and full-library ROBIN Rognan reuses precomputed score vectors with zero redundant forward passes.
        with _patch_fast_decoy_pool(), tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "graphs"
            gdir.mkdir()
            for pid, code, seq, fseed in [
                ("9aa1", "PAR", "GGGGAAACCCCGGGGAAACCCCGGGGAA", 1),
                ("2gdi", "TPP", "CUGAGAUUUAAAUCUCAGGGGCCCCUGA", 2),
                ("3fu2", "PRF", "AGCUAGCUUUUUAGCUAGCUGGCCAGCU", 3),
            ]:
                dump_json(str(gdir / f"{pid}.json"), _make_synthetic_entry(pid, "A", seq, code, 101, [3, 4, 5, 6, 7], fold_seed=fseed))

            task = VirtualScreening(root=Path(tmp) / "root", graph_path=gdir, ligand_encoding="morgan", recompute=True)
            fake_robin = {
                "smiles": _FAST_CHEMBL_POOL["smiles"][:12],
                "targets": {
                    "TPP": {"hit_indices": [0, 1]},
                    "PreQ1": {"hit_indices": [2, 3]},
                },
            }
            fake_records = {
                "2gdi_TPP_0": {"robin_target": "TPP", "actives": ["CCO"], "resolution_high": 2.0},
                "3fu2_PRF_0": {"robin_target": "PreQ1", "actives": ["CCCO"], "resolution_high": 2.8},
                "3fu2_PRF_1": {"robin_target": "PreQ1", "actives": ["CCCO"], "resolution_high": 1.9},  # better res
            }
            task.pocket_records = fake_records
            calls = []

            class _CountingModel:
                def predict_ligands(self, pocket_batch, lig_batch):
                    calls.append(pocket_batch["tag"])
                    # Target-specific signal so TPP and PreQ1 score differently
                    out = np.zeros(lig_batch.shape[0], dtype=np.float64)
                    if pocket_batch["tag"] == "2gdi_TPP_0":
                        out[:2] = 1.0
                    else:
                        out[2:4] = 1.0
                    return out

            pocket_batches = [(k, {"tag": k}) for k in ("2gdi_TPP_0", "3fu2_PRF_0", "3fu2_PRF_1")]
            with mock.patch("rnaglib.tasks.RNA_VS.task.load_robin_hts", return_value=fake_robin):
                res = task._evaluate_robin(_CountingModel(), pocket_batches, include_rognan=True, max_compounds=None)

            self.assertEqual(res["n_targets"], 2.0)
            # Only 2 forward passes total (1 per canonical target; 3fu2_PRF_1 beats 3fu2_PRF_0; Rognan reuses scores!)
            self.assertEqual(calls, ["3fu2_PRF_1", "2gdi_TPP_0"])
            self.assertAlmostEqual(res["auroc"], 1.0, places=6)
            self.assertGreater(res["delta_auroc"], 0.5)

    def test_stochastic_train_ligand_representation_blocks_dataset_caching(self):
        from rnaglib.dataset import RNADataset
        from rnaglib.tasks.RNA_VS.ligands import LigandEncoder, TrainLigandRepresentation

        g = _make_synthetic_entry("9aa1", "A", "GGGGAAACCCCGGGGAA", "PAR", 101, [2, 3, 4], fold_seed=1)
        g.name = "9aa1_PAR_0"
        records = {
            "9aa1_PAR_0": {
                "actives": ["CCO", "CCCO"],
                "pdb_decoys": ["CCCCO", "CCCCCO"],
                "matched_decoys": [],
            }
        }
        enc = LigandEncoder(encoding="morgan", radius=2, n_bits=64)
        stochastic_rep = TrainLigandRepresentation(records, enc, deterministic=False)
        deterministic_rep = TrainLigandRepresentation(records, enc, deterministic=True, seed=0)

        self.assertTrue(stochastic_rep.is_stochastic)
        self.assertFalse(deterministic_rep.is_stochastic)

        with self.assertRaises(ValueError):
            RNADataset(rnas=[g], representations=[stochastic_rep], cache_representations=True)

        ds = RNADataset(rnas=[g], cache_representations=True)
        with self.assertRaises(ValueError):
            ds.add_representation(stochastic_rep)
        self.assertEqual(ds.representations, [])

        ds.add_representation(deterministic_rep)
        item1 = ds[0]
        item2 = ds[0]
        self.assertEqual(item1["ligand"]["smiles"], item2["ligand"]["smiles"])

    def test_debug_db_v310_build_if_cached(self):
        debug_graphs = Path.home() / ".rnaglib/datasets/rnaglib-debug-3.1.0/graphs"
        if not debug_graphs.is_dir():
            self.skipTest("local DB v3.1.0 debug graphs not cached")
        with tempfile.TemporaryDirectory() as tmp:
            task = VirtualScreening(root=tmp, graph_path=debug_graphs, ligand_encoding="morgan", recompute=True)
            task.add_representation(GraphRepresentation(framework="pyg"))
            self.assertGreaterEqual(len(task.dataset), 3)
            task.get_split_loaders(batch_size=2, shuffle=False, num_workers=0)
            model = VSPygModel.from_task(task, hidden_dim=16, num_layers=1, device="cpu")
            model.train_model(task, epochs=1, log_every=0)
            res = model.evaluate(task, split="test", regimes=("pdb_selectivity", "matched_decoys"), include_rognan=True)
            self.assertIn("pdb_selectivity/auroc", res)
            self.assertIn("matched_decoys/auroc", res)


if __name__ == "__main__":
    unittest.main()
