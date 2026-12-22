"""Standalone helper invoked by ``fr3d_2_graphs._forgi_annotate_sse``.

Usage::

    python _forgi_helper.py <rna_cif_path> <pdbid>

Prints a JSON object mapping RNAglib node IDs (``<pdbid>.<chain>.<resnum><icode>``)
to secondary-structure element names (``stem``, ``hairpin``, ``internal``,
``junction``, ``five_prime_end``, ``three_prime_end``).
"""

import contextlib
import json
import sys
import warnings

ELEM_TYPE_MAP = {
    "s": "stem",
    "h": "hairpin",
    "i": "internal",
    "m": "junction",
    "f": "five_prime_end",
    "t": "three_prime_end",
}


def annotate_sse(rna_path: str, pdbid: str) -> dict:
    # Keep stdout clean for JSON output even if forgi/Bio.PDB prints anything.
    with contextlib.redirect_stdout(sys.stderr):
        import forgi

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            cgs = forgi.load_rna(rna_path, allow_many=True, pdb_allow_www_query=False)

        pdbid_lower = pdbid.lower()
        node_types = {}
        for cg in cgs:
            for elem_id in cg.defines:
                elem_type = ELEM_TYPE_MAP.get(elem_id[0])
                if elem_type is None:
                    continue
                for resi in cg.define_residue_num_iterator(elem_id, adjacent=False):
                    resid = cg.seq.to_resid(resi)
                    chain = resid.chain
                    if chain is None:
                        continue
                    resnum = resid.resid[1]
                    icode = (resid.resid[2] or "").strip()
                    node_id = f"{pdbid_lower}.{chain}.{resnum}{icode}"
                    node_types[node_id] = elem_type
    return node_types


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: _forgi_helper.py <rna_path> <pdbid>")
    result = annotate_sse(sys.argv[1], sys.argv[2])
    print(json.dumps(result))
