Working with RNA 3D graphs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now that we know :doc:`what is an RNA 2.5D graph<../data_reference/what_is>` we can inspect the graph using `rnaglib`.

You can obtain the data in several ways.

Loading from a rnaglib database
---------------------------------

The library ships with some pre-built datasets which you can download with the following command line::

    >>> from rnaglib.dataset import RNADataset
    >>> dataset = RNADataset()

This will download the default data distribution to `~/.rnaglib`

.. code-block:: python

   >>> rna = dataset[0]


We will get a dictionary with a three keys (``'rna'``, ``'graph_path'``,
``'cif_path'``) holding a networkx
graph, path to the graph data, and path to the original mmCIF structure. This graph stores the raw information we extracted from the full 3D
structure. As you will learn in the Tasks section, additional keys will hold other useful information about the RNA
such as tensor representations.

Annotating a local structure 
------------------------------

If you have PDB or mmCIF on your device and you would like to annotate it and
work with it using rnaglib you need this one-liner::

    >>> from rnaglib.prepare_data import fr3d_to_graph
    >>> rna = fr3d_to_graph("path/to/file.cif")


Fetching from a pdbid
-------------------------

Finally, we can fetch an RNA from its pdbid by querying RCSB DataBank, running
the annotation and generating the RNA object.::

    >>> from rnaglib.dataset import rna_from_pdbid
    >>> rna = rna_from_pdbid("1fmn")



Overview of the RNA Graphs
-----------------------------

We use networkx to store the RNA information in a `nx.DiGraph` directed graph object.
Once the graphs are downloaded, they can be fetched directly using their PDBID.

Since nodes represent nucleotides, the node data dictionary will include features such as nucleotide type,
position, 3D coordinates, etc...
Nodes are assigned an ID in the form ``<pdbid.chain.position>``.
Using node IDs we can access node and edge attributes as dictionary keys.

.. code-block:: python

   >>> from rnaglib.dataset import rna_from_pdbid
   >>> rna = rna_from_pdbid("1fmn")
   >>> rna['rna'].nodes['1fmn.A.2']
   {'nt': 'G',
    'nt_code': 'G',
    'nt_full': 'G',
    'chain_id': 'A',
    'is_modified': False,
    'xyz_P': [-11.413, 5.64, 10.08],
    ...
    }

The RNA 2.5D graph contains a rich set of annotations.
For a complete list of these annotations see :doc:`this page<../data_reference/rna_ref>`.

Edges are formed between residues when they form base pairs or backbone
connections.

Each edge stores the type of interaction in the ``LW`` key.::

    >>> rna['rna']['1a9n.R.22']['1a9n.R.0']
    {'LW': 'cWW'}


Visualization
-------------

To visualize the 2.5D graphs in the format described above, we have implemented a drawing toolbox with several
functions. The easiest way to use it in your application is to call ``rnaglib.drawing.rna_draw(graph, show=True)``.
A functioning installation of Latex is needed for correct plotting of the graphs. If no installation is detected,
the graphs will be plotted using the LaTex reduced features that ships with matplotlib.

.. code-block:: python

    >>> from rnaglib.drawing import rna_draw
    >>> rna_draw(G, show=True, layout="spring")


.. image:: ../images/g.png



In the next two examples we will show how you can make use of these annotations to study chemical modifications and RNA-protein binding sites.


Analyzing RNA-small molecule binding sites
-------------------------------------------------------

In this short example we will compute some statistics to describe the kinds of structural features around RNA-small molecule binding pockets using RNAGlib.


Let's get our graphs. We are using the default data build which contains whole non-redundant RNA structures.
We will iterate over all available non-redundant RNAs and extract residues near small molecules.

.. code-block:: python

        import random
        import pandas as pd
        import seaborn as sns
        import matplotlib.pyplot as plt
        from rnaglib.dataset import RNADataset

        dataset = RNADataset(debug=True)
        pockets = []
        for item in dataset:
            G = item['rna']
            # select residues within 6.0 A of a small-molecule ligand
            pocket = [
                n for n, data in G.nodes(data=True)
                if data.get('binding_small-molecule-6.0A') is not None
            ]
            if pocket:
                # sample the same number of random nucleotides as a control
                non_pocket = random.sample(list(G.nodes()), k=len(pocket))
                pockets.append((pocket, non_pocket, G))

Now we have a list of pockets where each is a tuple of a list of pocket nodes, a list of non-pocket nodes, and the parent graph.
Let's collect some stats about these residues.
Namely, what base pair types and secondary structure elements they are involved in.

.. code-block:: python

        bps, sses = [], []

        for pocket, non_pocket, G in pockets:
            for is_pocket, residues in ((True, pocket), (False, non_pocket)):
                for nt in residues:
                    # add LW edge type of all base pairs incident to this residue
                    bps.extend([
                        {'bp_type': data['LW'], 'is_pocket': is_pocket}
                        for _, data in G[nt].items() if 'LW' in data
                    ])
                    # extract secondary structure element type (e.g. 'stem', 'hairpin')
                    sse_val = G.nodes[nt].get('secondary_element')
                    if sse_val is not None:
                        sses.append({
                            'sse_type': str(sse_val).split("_")[0],
                            'is_pocket': is_pocket,
                        })

        # for convenience convert to dataframe
        bp_df = pd.DataFrame(bps)
        sse_df = pd.DataFrame(sses)



Finally we can draw some plots of the base pair type and secondary structure element distribution around small molecule binding sites.



.. code-block:: python

        # remove backbones
        bp_df = bp_df.loc[~bp_df['bp_type'].isin(['B35', 'B53'])]

        sns.histplot(y='bp_type', hue='is_pocket', multiple='dodge', stat='proportion', data=bp_df)
        sns.despine(left=True, bottom=True)
        plt.savefig("bp.png")
        plt.clf()

        if not sse_df.empty:
            sns.histplot(y='sse_type', hue='is_pocket', multiple='dodge', stat='proportion', data=sse_df)
            sns.despine(left=True, bottom=True)
            plt.savefig("sse.png")
            plt.clf()


This is the distribution of secondary structures in binding pockets and in a random sample of residues:

.. image:: ../images/sse.png


And the same but for the different LW base pair geometries:

.. image:: ../images/bp.png


From this small experiment we confirm a `property <https://academic.oup.com/nar/article/38/18/5982/1065889>`_ of RNA binding sites which is that they tend to occur in looping regions with a slight tendency towards non-canonical (non-CWW) base pair geometries. 



:download:`Download source code for this example. <../code/cb.py>`


Aligning two RNA graphs: Graph Edit Distance (GED)
-------------------------------------------------------

GED is the gold standard of graph comparisons. We have put our GED implementation as a part of networkx, and offer
in :doc:`../code_index/rnaglib.algorithms` the weighting scheme we propose to compare 2.5D graphs. One can call ``rnaglib.algorithms.graph_edit_distance()`` on two
graphs to compare them. However, due to the exponential complexity of the comparison, the maximum size of the graphs
should be around ten nodes, making it more suited for comparing graphlets or subgraphs.

.. code-block:: python

    >>> from rnaglib.algorithms import graph_edit_distance
    >>> from rnaglib.dataset import rna_from_pdbid
    >>> G = rna_from_pdbid("4nlf")["rna"]
    >>> graph_edit_distance(G, G)
    0.0


