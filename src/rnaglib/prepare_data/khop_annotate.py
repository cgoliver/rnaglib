"""
Functions to take a nx object and return (nx, dict_tree, dict_rings)
"""
import sys
import os
import argparse

import pickle
from collections import defaultdict, Counter, OrderedDict
import multiprocessing as mlt

import networkx as nx
from tqdm import tqdm

from rnaglib.algorithms import build_hash_table, Hasher
from rnaglib.algorithms import extract_graphlet
from rnaglib.utils import load_json
from rnaglib.config import GRAPH_KEYS, TOOL


_WORKER_VALID_HASHES = None


def _init_annotate_worker(valid_hashes):
    global _WORKER_VALID_HASHES
    _WORKER_VALID_HASHES = valid_hashes


def node_2_unordered_rings(G, node, depth=5, hasher=None, hash_table=None, precomputed_hashes=None):
    """
    Return rings centered at `node` up to depth `depth`.

    Return dict of dicts. One dict for each type of ring.
    Each inner dict is keyed by node id and its value is a list of lists.
    A ring is a list of lists with one list per depth ring.

    :param G: Networkx graph
    :param node: A node from G
    :param depth: The depth or number of hops starting from node to include in the ring annotation
    :param hasher: A hasher object to use for encoding the graphlets
    :param hash_table: A hash table to validate annotations
    :param precomputed_hashes: Optional dict mapping node -> 1-hop graphlet hash

    :return: {'node': list, 'edge': list, 'graphlet': list} each of length depth + 1
    containing the entries at each hop.

    >>> import networkx as nx
    >>> G = nx.Graph()
    >>> G.add_edges_from([(1,2, {'LW': 'A'}),\
                          (1, 3, {'LW': 'B'}),\
                          (2, 3, {'LW': 'C'}),\
                          (3, 4, {'LW': 'A'})])
    >>> rings = node_2_unordered_rings(G, 1, depth=2)
    >>> rings['edge']
    [[None], ['A', 'B'], ['C', 'A']]
    """
    do_hash = hasher is not None
    bp_key = GRAPH_KEYS['bp_type'][TOOL]

    if do_hash:
        g_hash = precomputed_hashes[node] if precomputed_hashes is not None else hasher.hash(extract_graphlet(G, node))
        if hash_table is not None:
            assert g_hash in hash_table
        graphlet_rings = [[g_hash]]
    else:
        graphlet_rings = [[extract_graphlet(G, node)]]

    node_rings = [[node]]
    edge_rings = [[None]]
    visited = {node}
    visited_edges = set()
    for k in range(depth):
        ring_k = []
        edge_ring_k = []
        ring_k_graphlet = []
        for cur in node_rings[k]:
            for nei in G.neighbors(cur):
                if nei not in visited:
                    visited.add(nei)
                    ring_k.append(nei)
                e_set = frozenset((cur, nei))
                if e_set not in visited_edges:
                    if do_hash:
                        nei_h = (
                            precomputed_hashes[nei]
                            if precomputed_hashes is not None
                            else hasher.hash(extract_graphlet(G, nei))
                        )
                        if hash_table is not None:
                            assert nei_h in hash_table
                        ring_k_graphlet.append(nei_h)
                    edge_ring_k.append(G[cur][nei][bp_key])
                    visited_edges.add(e_set)
        node_rings.append(ring_k)
        edge_rings.append(edge_ring_k)
        graphlet_rings.append(ring_k_graphlet)
    return {'node': node_rings, 'edge': edge_rings, 'graphlet': graphlet_rings}


def build_ring_tree_from_graph(graph, depth=5, hasher=None, hash_table=None):
    """
    This function mostly loops over nodes and calls the annotation function.
    Precomputes each node's 1-hop graphlet hash ONCE per graph instead of 20-100x.

    :param graph: nx graph
    :param depth: The depth or number of hops starting from node to include in the ring annotation
    :param hasher: A hasher object to use for encoding the graphlets
    :param hash_table: A hash table (or set of valid hashes) to validate annotations
    :return: dict (ring_level: node: ring)
    """
    precomputed_hashes = None
    if hasher is not None:
        precomputed_hashes = {n: hasher.hash(extract_graphlet(graph, n)) for n in graph.nodes()}
        if hash_table is not None:
            for h in precomputed_hashes.values():
                assert h in hash_table

    dict_ring = defaultdict(dict)
    for node in sorted(graph.nodes()):
        rings = node_2_unordered_rings(
            graph,
            node,
            depth=depth,
            hasher=hasher,
            hash_table=None,  # already validated once above when precomputed_hashes is set
            precomputed_hashes=precomputed_hashes,
        )
        dict_ring['node'][node] = rings['node']
        dict_ring['edge'][node] = rings['edge']
        dict_ring['graphlet'][node] = rings['graphlet']
    return dict_ring


def annotate_one(args):
    """To be called by map."""
    g, graph_path, dump_path, hasher, re_annotate, hash_table = args
    if hash_table is None and _WORKER_VALID_HASHES is not None:
        hash_table = _WORKER_VALID_HASHES
    try:
        dump_name = os.path.basename(g).split('.')[0] + "_annot.p"
        dump_full = os.path.join(dump_path, dump_name)
        if os.path.exists(dump_full):
            return 0, 0
        if re_annotate:
            with open(os.path.join(graph_path, g), 'rb') as f:
                graph = pickle.load(f)['graph']
        else:
            graph = load_json(os.path.join(graph_path, g))
        rings = build_ring_tree_from_graph(graph,
                                           depth=5,
                                           hasher=hasher,
                                           hash_table=hash_table)

        if dump_path:
            with open(dump_full, 'wb') as f:
                pickle.dump({'graph': graph, 'rings': rings}, f)
        return 0, g
    except Exception as e:
        print(e)
        return 1, g


def annotate_all(dump_path='../data/annotated/sample_v2',
                 graph_path='../data/chunks_nx',
                 parallel=True,
                 do_hash=True,
                 wl_hops=3,
                 graphlet_size=1,
                 re_annotate=False,
                 num_workers=None):
    """
    Routine for all files in a folder
    """
    os.makedirs(dump_path, exist_ok=True)

    if do_hash:
        print(">>> hashing graphlets.")
        hasher = Hasher(wl_hops=wl_hops)
        hash_table = build_hash_table(graph_path,
                                      hasher,
                                      graphlet_size=graphlet_size
                                      )
        print(f">>> found {len(hash_table)} graphlets.")
        with open(os.path.join(dump_path + "_hash.p"), 'wb') as f:
            pickle.dump((hasher.__dict__, hash_table), f)
        valid_hashes = frozenset(hash_table.keys())
    else:
        hasher = None
        valid_hashes = None

    # Pre-filter already processed files in O(N) once instead of O(N^2) os.listdir per worker
    existing_out = set(os.listdir(dump_path))
    graphs = [
        g for g in os.listdir(graph_path)
        if (os.path.basename(g).split('.')[0] + "_annot.p") not in existing_out
    ]
    failed = 0
    print(">>> annotating all.")
    if parallel:
        print(">>> going parallel")
        # Broadcast only valid_hashes (frozenset of strings) ONCE via Pool initializer instead of
        # pickling the entire NetworkX hash_table into every task tuple.
        arguments = [(g, graph_path, dump_path, hasher, re_annotate, None) for g in graphs]
        with mlt.Pool(processes=num_workers, initializer=_init_annotate_worker, initargs=(valid_hashes,)) as pool:
            for res in tqdm(pool.imap_unordered(annotate_one, arguments), total=len(graphs)):
                if res[0]:
                    failed += 1
                    print(f'failed on {res[1]}, this is the {failed}-th one on {len(graphs)}')
        print(f'failed on {(failed)} on {len(graphs)}')
        return failed
    for graph in tqdm(graphs, total=len(graphs)):
        res = annotate_one((graph, graph_path, dump_path, hasher, re_annotate, valid_hashes))
        if res[0]:
            failed += 1
            print(f'failed on {graph}, this is the {failed}-th one on {len(graphs)}')
    return failed


if __name__ == '__main__':
    # import doctest
    # doctest.testmod()
    script_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--graph_path", default=os.path.join(script_dir, '../data/samples_v2_chunks')
                        , type=str, help="The path of the graphs directory you want to annotate.")
    parser.add_argument("-a", "--annot_path", default=os.path.join(script_dir, '../data/annotated/samples'),
                        type=str, help="The path where we want our annotated graphs to be created.")
    parser.add_argument("-ha", "--do_hash", default=False, action='store_true', help="Hash graphlets.")
    parser.add_argument("-p", "--parallel", default=False, action='store_true', help='Multiprocess annotations.')
    parser.add_argument("-re", "--re_annotate", default=False, action='store_true',
                        help='Read already annotated graphs.')
    args, _ = parser.parse_known_args()
    annotate_all(graph_path=args.graph_path, dump_path=args.annot_path, do_hash=args.do_hash,
                 parallel=args.parallel, re_annotate=args.re_annotate)
