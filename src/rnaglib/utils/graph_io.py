import csv
import json
import os
import pickle
import sys
import tarfile
import traceback
import urllib
import warnings
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd
import requests
from Bio.PDB.PDBList import PDBList

from rnaglib.config.data_release import DATA_VERSION, ZENODO_RECORD, zenodo_file_url

_BACKBONE_TYPES = frozenset(("B53", "B35"))


def _parse_nx_version(ver: str) -> tuple[int, ...]:
    parts = []
    for p in ver.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


_NX_VERSION = _parse_nx_version(nx.__version__)


def multigraph_to_simple(g: nx.MultiDiGraph) -> nx.DiGraph:
    """Convert directed multi graph to simple directed graph.

    When multiple edges are found between two nodes, we keep backbone.
    """
    simple_g = nx.DiGraph()
    simple_g.graph = g.graph.copy()
    simple_g.add_nodes_from(g.nodes(data=True))

    backbone_edges = []
    other_edges = []
    backbone_pairs = set()
    for u, v, data in g.edges(data=True):
        if data["LW"] in _BACKBONE_TYPES:
            backbone_edges.append((u, v, data))
            backbone_pairs.add((u, v))
        else:
            other_edges.append((u, v, data))

    simple_g.add_edges_from(backbone_edges)
    if other_edges:
        simple_g.add_edges_from(
            (u, v, data) for u, v, data in other_edges if (u, v) not in backbone_pairs
        )

    return simple_g


def _node_link_json_to_simple_digraph(js_graph: dict) -> nx.DiGraph:
    """Construct a simple nx.DiGraph directly from node-link JSON data in one pass,
    bypassing intermediate nx.MultiDiGraph construction and **kwargs unpacking."""
    simple_g = nx.DiGraph()
    g_attrs = js_graph.get("graph")
    if isinstance(g_attrs, dict):
        simple_g.graph.update(g_attrs)

    nodes_raw = js_graph["nodes"]
    # Build node attribute dicts directly (each node entry has 'id' plus attributes)
    node_tuples = []
    for d in nodes_raw:
        nid = d.pop("id")
        node_tuples.append((nid, d))
    simple_g.add_nodes_from(node_tuples)

    links_raw = js_graph.get("links")
    if links_raw is None:
        links_raw = js_graph.get("edges", [])

    backbone_edges = []
    other_edges = []
    backbone_pairs = set()
    for d in links_raw:
        u = d.pop("source")
        v = d.pop("target")
        d.pop("key", None)
        if d.get("LW") in _BACKBONE_TYPES:
            backbone_edges.append((u, v, d))
            backbone_pairs.add((u, v))
        else:
            other_edges.append((u, v, d))

    simple_g.add_edges_from(backbone_edges)
    if other_edges:
        simple_g.add_edges_from(
            (u, v, d) for u, v, d in other_edges if (u, v) not in backbone_pairs
        )
    return simple_g


def dump_json(filename, graph):
    """Just a shortcut to dump a json graph more compactly.

    :param filename: The dump name
    :param graph: The graph to dump
    """
    if _NX_VERSION <= (2, 8):
        from networkx.readwrite import json_graph

        g_json = json_graph.node_link_data(graph)
    elif _NX_VERSION <= (3, 3):
        g_json = nx.node_link_data(graph, link="links")
    else:
        g_json = nx.node_link_data(graph, edges="links")

    with open(filename, "w") as f:
        json.dump(g_json, f, indent=2)


def dump_graph(filename, graph):
    """Dump a graph to either dict JSON or Networkx pickled dict/object.

    :param filename: The dump name
    :param graph: The graph to dump
    """
    if str(filename).endswith("json"):
        dump_json(filename, graph)
    elif str(filename).endswith("p"):
        with open(filename, "wb") as f:
            pickle.dump(graph, f)
    else:
        raise ValueError(f"Unknown extension for dump_graph: {filename}")


def load_json(filename):
    """Just a shortcut to load a json graph more compactly.

    :param filename: The dump name

    :return: The loaded graph
    """
    with open(filename) as f:
        js_graph = json.load(f)

    if _NX_VERSION <= (2, 8):
        from networkx.readwrite import json_graph

        out_graph = json_graph.node_link_graph(js_graph)
    elif _NX_VERSION <= (3, 3):
        out_graph = nx.node_link_graph(js_graph, link="links")
    else:
        out_graph = nx.node_link_graph(js_graph, edges="links")
    return out_graph


def load_graph(filename, multigraph=False):
    """This is a utility function that supports loading from json or pickle.
    Sometimes, the pickle also contains rings in the form of a node dict,
    in which case the rings are added into the graph

    :param filename: json or pickle filename

    :return: networkx DiGraph object
    """
    fname_str = str(filename)
    if fname_str.endswith("json"):
        if not multigraph:
            with open(filename) as f:
                js_graph = json.load(f)
            if js_graph.get("directed", True):
                graph = _node_link_json_to_simple_digraph(js_graph)
            else:
                if _NX_VERSION <= (2, 8):
                    from networkx.readwrite import json_graph

                    graph = json_graph.node_link_graph(js_graph)
                elif _NX_VERSION <= (3, 3):
                    graph = nx.node_link_graph(js_graph, link="links")
                else:
                    graph = nx.node_link_graph(js_graph, edges="links")
        else:
            graph = load_json(filename)
    elif fname_str.endswith("p"):
        with open(filename, "rb") as f:
            pickled = pickle.load(f)
        # Depending on the data versionning, the object contained in the pickles is
        # - a graph with noderings in the nodes
        # - a dict {graph: , rings: }
        if isinstance(pickled, dict):
            graph = pickled["graph"]
            # rings is a dict of dict {ring_type : {node : ring}}
            rings = pickled["rings"]
            for ring_type, noderings in rings.items():
                nx.set_node_attributes(G=graph, name=f"{ring_type}_annots", values=noderings)
        else:
            graph = pickled
        if not multigraph and isinstance(graph, nx.MultiDiGraph):
            graph = multigraph_to_simple(graph)
    else:
        raise NotImplementedError("We have not implemented this data format yet")

    # 1.0.0 compatibility patch
    if isinstance(graph.graph.get("pdbid"), list):
        graph.graph["pdbid"] = graph.graph["pdbid"][0]
    return graph


def get_name_extension(filename, permissive=False):
    if filename.endswith(".json"):
        fname, extension = filename[:-5], filename[-5:]
    elif filename.endswith(".p"):
        fname, extension = filename[:-2], filename[-2:]
    elif permissive:
        fname, extension = filename, None
    else:
        raise NotImplementedError(f"We have not implemented this data format yet: {filename}")
    return fname, extension


def get_all_existing(dataset_path: os.PathLike, all_rnas: list[str] | None = None) -> tuple[list[str], str]:
    """Return list of graph IDs in a given dataset directory in sorted() order. If you pass ``all_rnas``
    as a list of, returns the graph IDs in ``all_rnas`` that have a matching file in the dataset folder.

    :param dataset_path: where all the RNA JSONs are stored.
    :param all_rnas: list of RNA names to search for (e.g. ``'1aju'`` will match ``'1aju.json'`` in ``dataset_path``.
    :return: List of filenames in ``dataset_path``
    """
    special_names = {"metadata.json", "bidict.json", "distances.npz"}
    potential_rnas = [file_name for file_name in sorted(os.listdir(dataset_path)) if file_name not in special_names]
    _, extension = get_name_extension(potential_rnas[0])

    # By default, return a sorted listdir
    ext_len = len(extension)
    if all_rnas is None:
        return [g[:-ext_len] if g.endswith(extension) else Path(g).stem for g in potential_rnas], extension

    # Filter out existing ones in O(1) using the already-listed directory entries
    potential_set = set(potential_rnas)
    existing_all_rnas = [g_name for g_name in all_rnas if f"{g_name}{extension}" in potential_set]
    missing = set(all_rnas) - set(existing_all_rnas)
    size_diff = len(all_rnas) - len(existing_all_rnas)
    if size_diff > 0:
        print(f"{size_diff} graphs were missing from {dataset_path} compared to asked graphs")
        print(f"missing {missing}")
    return existing_all_rnas, extension


def get_default_download_dir():
    """Get the absolute path to the download directory."""
    if "RNAGLIB_PATH" in os.environ:
        dirname = os.path.join(os.environ["RNAGLIB_PATH"], ".rnaglib/")
    else:
        dirname = os.path.join(os.path.expanduser("~"), ".rnaglib/")
    if not os.path.exists(dirname):
        os.makedirs(dirname)
        os.makedirs(os.path.join(dirname, "downloads"))
        os.makedirs(os.path.join(dirname, "datasets"))
    return dirname


def download(url, path=None, overwrite=True, retries=5, verify_ssl=True, log=True):
    """Download a given URL.

    Codes borrowed from mxnet/gluon/utils.py

    :param url: URL to download.
    :param path:  Destination path to store downloaded file. By default stores to the current directory
     with the same name as in url.
    :param overwrite: Whether to overwrite the destination file if it already exists.
        By default always overwrites the downloaded file.
    :param retries: The number of times to attempt downloading in case of failure or non 200 return codes.
    :param verify_ssl: bool, default True. Verify SSL certificates.
    :param log:  bool, default True Whether to print the progress for download

    :return: The file path of the downloaded file.

    """
    if path is None:
        fname = url.split("/")[-1]
        # Empty filenames are invalid
        assert fname, "Can't construct file-name from this URL. Please set the `path` option manually."
    else:
        path = os.path.expanduser(path)
        if os.path.isdir(path):
            fname = os.path.join(path, url.split("/")[-1])
        else:
            fname = path
    assert retries >= 0, "Number of retries should be at least 0"

    if not verify_ssl:
        warnings.warn(
            "Unverified HTTPS request is being made (verify_ssl=False). "
            "Adding certificate verification is strongly advised.",
        )

    if overwrite or not os.path.exists(fname):
        dirname = os.path.dirname(os.path.abspath(os.path.expanduser(fname)))
        if not os.path.exists(dirname):
            os.makedirs(dirname)
        while retries + 1 > 0:
            # Disable pyling too broad Exception
            # pylint: disable=W0703
            try:
                if log:
                    print("Downloading %s from %s..." % (fname, url))
                r = requests.get(url, stream=True, verify=verify_ssl)
                if r.status_code != 200:
                    raise RuntimeError("Failed downloading url %s" % url)
                total_length = int(r.headers.get("content-length"))
                with open(fname, "wb") as f:
                    dl = 0
                    last_done = -1
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:  # filter out keep-alive new chunks
                            dl += len(chunk)
                            f.write(chunk)
                            done = int(50 * dl / total_length)
                            if done != last_done:
                                last_done = done
                                sys.stdout.write(
                                    "\r[%s%s] %.2f %%"
                                    % (
                                        "=" * done,
                                        " " * (50 - done),
                                        dl / total_length * 100,
                                    ),
                                )
                                sys.stdout.flush()
                break
            except Exception as e:
                print(e)
                print(traceback.print_exc())
                retries -= 1
                if retries <= 0:
                    raise e
                if log:
                    print("download failed, retrying, {} attempt{} left".format(retries, "s" if retries > 1 else ""))

    return fname


def download_name_generator(version=DATA_VERSION, redundancy="nr", annotated=False, record=ZENODO_RECORD, debug=False):
    """This returns the zenodo URL given dataset choices.

    :param version: Which data version to use.
    :param redundancy: Whether we want all RNA structures or just a filtered set
    :param annotated: Whether to include pre-computed annotation for each node with information
        to be used by kernel functions

    """
    # Find remote url and get download link
    # full = https://zenodo.org/records/7624873/files/rnaglib-all-1.0.0.tar.gz?download=1
    if debug:
        redundancy = "debug"
    if annotated:
        if version == "1.0.0":
            print("Annotated version for v 1.0.0 not available. Try a higher version")
            return None
        return zenodo_file_url(f"rnaglib-{redundancy}-{version}-annotated.tar.gz", record=record)
    return zenodo_file_url(f"rnaglib-{redundancy}-{version}.tar.gz", record=record)


def download_graphs(
    redundancy="nr",
    version=DATA_VERSION,
    annotated=False,
    chop=False,
    overwrite=False,
    data_root=None,
    verbose=False,
    get_pdbs=False,
    debug=False,
):
    """Based on the options, get the right data from the latest release and put it in download_dir.

    :param redundancy: Whether to include all RNAs or just a non-redundant set as defined by BGSU
    :param annotated: Whether to include graphlet annotations in the graphs. This will also create a hashing directory and table
    :param overwrite: To overwrite existing data
    :param download_dir: Where to save this data. Defaults to ~/.rnaglib/
    :param store_pdbs: Whether to store assocaited PDBs in ~/.rnaglib/structures

    :return: the path of the data along with its hashing.

    """
    if debug:
        redundancy = "debug"
    # Get the correct names for the download option and download the correct files
    hashing_path = None
    if data_root is None:
        data_root = get_default_download_dir()

    if debug:
        tag = f"rnaglib-debug-{version}"
    else:
        tag = f"rnaglib-{redundancy}-{version}{'-chop' if chop else ''}{'-' + 'annotated' if annotated else ''}"
    url = download_name_generator(
        redundancy=redundancy,
        version=version,
        annotated=annotated,
        debug=debug,
        record=ZENODO_RECORD,
    )
    dl_path = Path(data_root) / "downloads" / Path(tag + ".tar.gz")
    data_path = Path(data_root) / "datasets"
    pdb_path = Path(data_root) / "structures"

    if not os.path.exists(data_path / tag) or not os.path.exists(pdb_path) or overwrite:
        print("Required database not found, launching a download. This should take about a minute")
        print(f"Fetching {url}")
        print(f"Downloading to : {dl_path}")
        print(f"Saving to : {data_path}")
        download(path=dl_path, url=url)
        # Expand the compressed files at the right location
        with tarfile.open(dl_path) as tar_file:
            tar_file.extractall(path=data_path)

        if get_pdbs:
            print("Fetching PDB structures")
            pdb_path.mkdir(parents=True, exist_ok=True)
            rna_list = [Path(p).stem for p in os.listdir(data_path / tag / "graphs")]
            update_RNApdb(pdb_path, rna_list=rna_list, nr_only=redundancy == "nr")

    else:
        if get_pdbs:
            print("Fetching missing PDB structures")
            rna_list = [Path(p).stem for p in os.listdir(data_path / tag / "graphs")]
            update_RNApdb(pdb_path, rna_list=rna_list, nr_only=redundancy == "nr")
        print("Database was found and not overwritten")

    if get_pdbs:
        return os.path.join(data_root, "datasets", tag, "graphs"), os.path.join(data_root, "structures")
    return os.path.join(data_root, "datasets", tag, "graphs"), None


def available_pdbids(
    graph_dir=None,
    version=DATA_VERSION,
    chop=False,
    annotated=False,
    redundancy="nr",
    debug=False,
):
    if debug:
        tag = f"rnaglib-debug-{version}"
    else:
        tag = f"rnaglib-{redundancy}-{version}{'-chop' if chop else ''}{'-' + 'annotated' if annotated else ''}"
    if graph_dir is None:
        dl_dir = get_default_download_dir()
        graph_path = os.path.join(dl_dir, "datasets", tag, "graphs")
        if not os.path.exists(graph_path):
            print(f"Data build {graph_path} download not found. Use rnaglib_download to fetch")
            return None
    else:
        graph_path = graph_dir

    return [os.path.splitext(g)[0] for g in os.listdir(graph_path)]


def get_rna_list(nr_only=False):
    """Fetch a list of PDBs containing RNA from RCSB API."""
    payload = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_RNA",
                "operator": "greater",
                "value": 0,
            },
        },
        "request_options": {"results_verbosity": "compact", "return_all_hits": True},
        "return_type": "entry",
    }

    payload = json.dumps(payload)
    encoded_query = urllib.parse.quote(payload)
    url = f"https://search.rcsb.org/rcsbsearch/v2/query?json={encoded_query}"
    r = requests.get(url)
    try:
        response_dict = json.loads(r.text)
        ids = [p.lower() for p in response_dict["result_set"]]
        if nr_only:
            nr_chains = {c.lower() for c in get_NRchains("4.0A")}
            ids = [pdbid for pdbid in ids if pdbid in nr_chains]
    except Exception as e:
        print("An error occured when querying RCSB or BGSU Atlas")
        print(r.text)
        print(e)
        exit()
    return ids


def get_NRlist(resolution):
    """Get non-redudant RNA list from the BGSU website

    :param resolution: minimum rseolution to apply
    """
    base_url = "http://rna.bgsu.edu/rna3dhub/nrlist/download/rna"
    release = "current"  # can be replaced with a specific release id, e.g. 0.70
    # release = '3.186'
    url = "/".join([base_url, release, resolution])
    print(url)

    df = pd.read_csv(url, header=None)

    repr_set = []
    for ife in df[1]:
        repr_set.append(ife)

    return repr_set


def load_csv(input_file, quiet=False):
    """Load a csv of from rna.bgsu.edu of representative set

    :param input_file: path to csv file
    :param quiet: set to true to turn off warnings
    :return repr_set: list of equivalence class RNAs
    """
    NRlist = []
    with open(input_file) as f:
        reader = csv.reader(f)
        for row in reader:
            try:
                NRlist.append(row[1])
            except csv.Error as e:
                if not quiet:
                    print(f"Warning error {e} found when trying to parse row: \n {row}")

    return NRlist


def parse_NRlist(NRlist):
    """Parse NR BGSU csv file for a list of non-redundant RNA chains
    list can be downloaded from:
        http://rna.bgsu.edu/rna3dhub/nrlist

    :param NRlist: Set of representative RNAs output (see load_csv())

    :return: set of non-redundant RNA chains (tuples of (structure, model, chain))
    """
    NRchains = defaultdict(set)

    # split into each IFE (Integrated Functional Element)
    for representative in NRlist:
        items = representative.split("+")
        for entry in items:
            pbid, model, chain = entry.split("|")
            NRchains[pbid.lower()].add(chain)

    return NRchains


def get_NRchains(resolution):
    """Get a map of non redundant IFEs (integrated functional elements) from
    rna.bgsu.edu/rna3dhub/nrlist

    :param resolution: (string) one of
    [1.0A, 1.5A, 2.0A, 2.5A, 3.0A, 3.5A, 4.0A, 20.0A]
    :return: Dictionary, keys=PDB IDs, Values=(set) Chain IDs
    """
    NR_list = get_NRlist(resolution)
    return parse_NRlist(NR_list)


def update_RNApdb(pdir, nr_only=True, rna_list=None, debug=False):
    """Download a list of RNA containing structures from the PDB
    overwrite exising files

    :param pdbdir: path containing downloaded PDBs
    :param rna_list: list of PDBIDs to download
    :param debug: only download a few structures if True.

    :returns rna: list of PDBIDs that were fetched.
    """
    print(f"Updating PDB mirror in {pdir}")
    # Get a list of PDBs containing RNA
    if rna_list is not None:
        rna = set(rna_list)
    else:
        rna = set(get_rna_list(nr_only=nr_only))

    if debug:
        rna = set(list(rna)[:10])
    pl = PDBList()

    # If not fully downloaded before, download all structures
    # download non obsolete structures
    pl.download_pdb_files(rna, pdir=pdir, overwrite=False)
    # download obsolete structures
    pl.download_pdb_files(rna, pdir=pdir, overwrite=False, obsolete=True)
    added, mod, obsolete = pl.get_recent_changes()
    # Download new and modded entries
    new_rna = rna.intersection(set(added).union(set(mod)))
    pl.download_pdb_files(new_rna, pdir=pdir, overwrite=True)

    # Remove Obsolete entries
    obsolete_dir = os.path.join(pdir, "obsolete")
    obsolete_set = set(obsolete)
    for cif in os.listdir(pdir):
        if cif[-8:-4].upper() in obsolete_set:
            os.rename(os.path.join(pdir, cif), os.path.join(obsolete_dir, cif))

    return rna


def get_Ribochains():
    """Get a list of all PDB structures containing RNA and have the text 'ribosome'

    :return: dictionary, keys=pbid, value='all'
    """
    try:
        from rcsbsearchapi.search import AttributeQuery as Attr, TextQuery
    except ImportError:
        raise ImportError("Fetching from RCSB requires 'rcsbsearchapi'. Run `pip install rcsbsearchapi`.")

    q1 = Attr("rcsb_entry_info.polymer_entity_count_RNA") >= 1
    q2 = TextQuery("ribosome")

    query = q1 & q2

    results = set(query())

    # print("textquery len: ", len(set(q2())))
    # print("RNA query len: ", len(set(q1())))
    # print("intersection len: ", len(results))
    return set(query())


def get_NonRibochains():
    """Get a list of all PDB structures containing RNA and do not have the text 'ribosome'

    :return: dictionary, keys=pbid, value='all'
    """
    try:
        from rcsbsearchapi.search import AttributeQuery as Attr, TextQuery
    except ImportError:
        raise ImportError("Fetching from RCSB requires 'rcsbsearchapi'. Run `pip install rcsbsearchapi`.")

    q1 = Attr("rcsb_entry_info.polymer_entity_count_RNA") >= 1
    q2 = TextQuery("ribosome")

    return set(q1()).difference(set(q2()))


def get_Custom(text):
    """Get a list of all PDB structures containing RNA
    and do not have the text 'ribosome'

    :return: dictionary, keys=pbid, value='all'
    """
    try:
        from rcsbsearchapi.search import AttributeQuery as Attr, TextQuery
    except ImportError:
        raise ImportError("Fetching from RCSB requires 'rcsbsearchapi'. Run `pip install rcsbsearchapi`.")

    q1 = Attr("rcsb_entry_info.polymer_entity_count_RNA") >= 1
    q2 = TextQuery(text)

    query = q1 & q2

    return set(query())


if __name__ == "__main__":
    # tmp_path = '../../examples/2du5.json'
    # g = load_json(tmp_path)
    # print(g.nodes())
    default = get_default_download_dir()
    print(default)
    # graph_from_pdbid("4nlf")
