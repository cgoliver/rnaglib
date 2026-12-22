"""Compare base-pair geometries and secondary structure elements in small-molecule binding pockets."""

import random

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from rnaglib.dataset import RNADataset

sns.set_theme(style="whitegrid")

# 1. Load RNA 2.5D graphs (use debug=False for the full non-redundant dataset)
dataset = RNADataset(debug=True)

# 2. Extract small-molecule binding pockets and match each with random background residues
pockets = []
for item in dataset:
    G = item["rna"]
    # Select residues within 6.0 A of a small-molecule ligand
    pocket = [
        n
        for n, data in G.nodes(data=True)
        if data.get("binding_small-molecule-6.0A") is not None
    ]
    if pocket:
        # Sample the same number of random residues from the same RNA as a control
        non_pocket = random.sample(list(G.nodes()), k=len(pocket))
        pockets.append((pocket, non_pocket, G))

# 3. Collect Leontis-Westhof base-pair types and secondary structure elements for pocket vs. control
bps, sses = [], []

for pocket, non_pocket, G in pockets:
    for is_pocket, residues in ((True, pocket), (False, non_pocket)):
        for nt in residues:
            # Record the LW interaction geometry for every incident edge
            bps.extend(
                [
                    {"bp_type": data["LW"], "is_pocket": is_pocket}
                    for _, data in G[nt].items()
                    if "LW" in data
                ]
            )
            # Record the secondary structure element type (e.g. 'stem', 'hairpin', 'internal')
            sse_val = G.nodes[nt].get("secondary_element")
            if sse_val is not None:
                sses.append(
                    {
                        "sse_type": str(sse_val).split("_")[0],
                        "is_pocket": is_pocket,
                    }
                )

# 4. Convert collected records to DataFrames for plotting
bp_df = pd.DataFrame(bps)
sse_df = pd.DataFrame(sses)

if not bp_df.empty:
    # Exclude covalent backbone edges so only base-pairing geometries are plotted
    bp_df = bp_df.loc[~bp_df["bp_type"].isin(["B35", "B53"])]
    sns.histplot(y="bp_type", hue="is_pocket", multiple="dodge", stat="proportion", data=bp_df)
    sns.despine(left=True, bottom=True)
    plt.savefig("bp.png")
    plt.clf()

if not sse_df.empty:
    sns.histplot(y="sse_type", hue="is_pocket", multiple="dodge", stat="proportion", data=sse_df)
    sns.despine(left=True, bottom=True)
    plt.savefig("sse.png")
    plt.clf()
