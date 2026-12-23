Available Benchmarking Tasks
============================

The tasks module allows the use and creation of a variety of machine learning tasks on RNA structure. The list and description of the tasks is found below, followed by tutorials on using existing tasks, as well as on developing new tasks.

You can load any task using its Task ID as such::

    >>> from rnaglib.tasks import get_task
    >>> task = get_task(root="myroot", task_id="rna_cm")

To get a list of all available task IDs::

    >>> from rnaglib.tasks import TASKS
    >>> TASKS
    ['rna_cm', 'rna_go', 'rna_if', 'rna_if_bench', 'rna_ligand', 'rna_prot', 'rna_site', 'rna_site_bench', 'rna_vs']


.. list-table::
   :header-rows: 1
   :widths: 15 34 18 17 16

   * - Task ID
     - Description
     - Class
     - Size (DB v3.1.0, tr/va/te)
     - Source
   * - ``rna_cm``
     - Prediction of natural chemical modifications at the residue level.
     - ``ChemicalModification``
     - 132 (92/20/20)
     - RNAglib
   * - ``rna_go``
     - Multi-label Gene Ontology (GO) function prediction at the RNA level (BP / MF / CC aspects).
     - ``RNAGo``
     - BP: 652; MF: 1,135; CC: 129
     - RNAglib / Rfam
   * - ``rna_if``
     - Prediction of nucleotide identity (sequence) at each residue.
     - ``InverseFolding``
     - 3,367 (2,357/505/505)
     - RNAglib
   * - ``rna_if_bench``
     - Prediction of nucleotide identity at each residue using data and splits from ``gRNAde``.
     - ``gRNAde``
     - 11,946 (11,183/528/235)
     - [Joshi_et_al_2025]_
   * - ``rna_vs``
     - Multi-regime RNA virtual screening with PDB selectivity, property-matched decoys, Rognan pocket-swap controls, and zero-shot ROBIN HTS evaluation.
     - ``VirtualScreening``
     - 352 (239/54/59)
     - RNAglib / ROBIN / [Carvajal-Patino_2023]_
   * - ``rna_site``
     - Prediction of whether a residue is part of a small-molecule binding site.
     - ``BindingSite``
     - 152 (106/23/23)
     - RNAglib
   * - ``rna_site_bench``
     - Prediction of whether a residue is part of a small-molecule binding site using data and splits from ``RNASite``.
     - ``BenchmarkBindingSite``
     - 76 (53/6/17)
     - [Su_et_al_2021]_
   * - ``rna_ligand``
     - Prediction of ligand class given a binding pocket (RNA structure subgraph).
     - ``LigandIdentification``
     - 140 (97/26/17)
     - [Pellizzoni_et_al_2024]_
   * - ``rna_prot``
     - Prediction of whether a residue is part of a protein binding site.
     - ``ProteinBindingSite``
     - 1,084 (758/163/163)
     - [Wang_et_al_2018]_


.. [Carvajal-Patino_2023] Semi-supervised learning and large-scale docking data accelerate rna virtual screening. bioRxiv, pages 2023–11, 2023.

.. [Joshi_et_al_2025] Chaitanya K Joshi, Arian R Jamasb, Ramon Viñas, Charles Harris, Simon V Mathis, Alex Morehead, and Pietro Liò. gRNAde: Geometric deep learning for 3d rna inverse design. ICLR, 2025.

.. [Pellizzoni_et_al_2024] Paolo Pellizzoni, Carlos Oliver, and Karsten Borgwardt. Structure- and function-aware substitution matrices via learnable graph matching. In Research in Computational Molecular Biology, 2024.

.. [Su_et_al_2021] Hong Su, Zhenling Peng, and Jianyi Yang. Recognition of small molecule–rna binding sites using RNA sequence and structure. Bioinformatics, 37(1):36–42, 2021.

.. [Wang_et_al_2018] Kaili Wang, Yiren Jian, Huiwen Wang, Chen Zeng, and Yunjie Zhao. Rbind: computational network method to predict rna binding sites. Bioinformatics, 34(18):3131–3136, 2018.
