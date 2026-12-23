# `rnaglib`'s Task module

The new tasks module allows the use and creation of a variety of machine learning tasks on RNA structure. 
Those tasks include:

* One line to fetch annotated dataset and splits loading
* Compute custom features and encode structures as graphs, voxels or point clouds
* Principled way to compute metrics

Each task definition is found in its named directory: 
* [RNA_CM](./RNA_CM) — natural chemical modification detection (`rna_cm`)
* [RNA_GO](./RNA_GO) — Gene Ontology function tagging (`rna_go`, defaults to `ontology="biological_process"`; `"molecular_function"` and `"cellular_component"` are also available as optional aspects)
* [RNA_IF](./RNA_IF) — inverse folding (`rna_if`, plus `rna_if_bench` for `gRNAde`)
* [RNA_Ligand](./RNA_Ligand) — binding pocket ligand recognition-mode classification (`rna_ligand`)
* [RNA_Prot](./RNA_Prot) — protein-binding interface prediction (`rna_prot`)
* [RNA_Site](./RNA_Site) — small-molecule binding-site detection (`rna_site`, plus `rna_site_bench` for `RNASite`)
* [RNA_VS](./RNA_VS) — small-molecule virtual screening (`rna_vs`)

Each contains a brief description as well as a `demo.py` script which trains a simple model on the task and outputs 
relevant metrics. More tutorials can be found in the online documentation ([**rnaglib.org**](https://rnaglib.org)).

Below, we provide two small tutorials :

1. [Using an existing task for model evaluation](#using-an-existing-task-for-model-evaluation)
2. [Creating a new task](#creating-a-new-task) 

## Using an existing task for model evaluation

### What is the fastest way to get training?

Everything you need to train and evaluate a model is built on 3 basic
ingredients:

1. A ``rnaglib.tasks.Task`` object which holds all the relevant data, splits and
   functionality.
2. A ``rnaglib.transforms.Representation`` object which converts raw RNAs to tensor
   formats.
3. A model of your choosing, though we provide a basic one to get started:
   ``rnaglib.learning.task_models.PygModel``.

```python
from rnaglib.tasks import ChemicalModification
from rnaglib.transforms import GraphRepresentation
from rnaglib.learning.task_models import PygModel

# Load task, representation, and get loaders
task = ChemicalModification(root="my_root")
model = PygModel.from_task(task)
pyg_rep = GraphRepresentation(framework="pyg")

task.add_representation(pyg_rep)
train_loader, val_loader, test_loader = task.get_split_loaders(batch_size=8)

for batch in train_loader:
    batch = batch['graph'].to(model.device)
    output = model(batch)

test_metrics = model.evaluate(task, split='test')
```

By default, most tasks use the residue type as the only residue-level feature
and if you choose a graph representation, the graph is computed using the
[Leontis Westhof nomenclature](https://nakb.org/basics/basepairs.html).

### How do I use custom features for training?

Features are handled through the ``rnaglib.Transforms`` class. Each
``Transform`` is a callable which receives an RNA, applies any operation to it
(e.g. adding a piece of data) and returns it.
We provide some Transforms which you can use to add more features to datasets
by simply passing it to the `Task.add_feature()` method.

This is an example of adding [RNAFM](https://arxiv.org/abs/2204.00300) embeddings as features to a dataset.

```python
from rnaglib.tasks import RNAGo
from rnaglib.transforms import GraphRepresentation, RNAFMTransform
from rnaglib.learning.task_models import PygModel

# Take out the ingredients
task = RNAGo(root="go")
tr = RNAFMTransform()
pyg_rep = GraphRepresentation(framework="pyg")
task.add_feature(tr)
task.add_representation(pyg_rep)
train_loader, val_loader, test_loader = task.get_split_loaders(batch_size=8)

model = PygModel.from_task(task, num_node_features=644)

for batch in train_loader:
    batch = batch['graph'].to(model.device)
    output = model(batch)

test_metrics = model.evaluate(task, split='test')
```

Since the RNAFM embeddings have 640 dimensions, and the nucleotide tensor is 4
dimensional, we initialize the model with 644 dimensions.


## Creating a new task
The task module provides the logic to develop new tasks from scratch with little effort. 

1.) Start with the task type you would like to implement. In this case, we will build a residue classification task and can inherit from that class type. You can inherit directly from the `Task` class if preferred.

```python
class TutorialTask(ResidueClassificationTask):
```
2.) Specify your input and target variables, which in the case of a residue classification task should be node attributes.

```python
input_var = "nt_code" # if sequence information should be used. 
target_var = 'binding_ion'  # for example
```
3.) Next, you can define a splitter you want to use for your task. This can always be overwritten at instantiation. You can choose any available splitter object, write your own splitter object and call it here, or simply have `default_splitter` return a `Splitter` instance.

```python
    @property
    def default_splitter(self):
        return RandomSplitter()
```


4.) In the simplest case, you just need to implement `process()` to create the task's `RNADataset` and `get_task_vars()` to define its `FeaturesComputer`.

```python
    def process(self):
        return RNADataset(debug=self.debug)

    def get_task_vars(self):
        return FeaturesComputer(nt_features=self.input_var, nt_targets=self.target_var)
```

5.) You can also filter or annotate RNAs inside `process()` using transforms from `rnaglib.transforms` (such as `ResidueAttributeFilter`, `SizeFilter`, `PDBIDNameTransform`, or a custom `AnnotationTransform`):

```python
from networkx import set_node_attributes
from rnaglib.transforms import AnnotationTransform


class DummyNodeAnnotator(AnnotationTransform):
    def forward(self, rna_dict):
        g = rna_dict["rna"]
        set_node_attributes(g, {node: 1 for node in g.nodes()}, "dummy")
        return rna_dict
```

6.) Here is an example of a complete custom task definition:

```python
from rnaglib.dataset import RNADataset
from rnaglib.dataset_transforms import RandomSplitter
from rnaglib.tasks import ResidueClassificationTask
from rnaglib.transforms import FeaturesComputer, PDBIDNameTransform, ResidueAttributeFilter


class TutorialTask(ResidueClassificationTask):
    input_var = "nt_code"
    target_var = "binding_ion_6.0A"
    name = "tutorial_ion"

    def __init__(self, **kwargs):
        super().__init__(additional_metadata={"multi_label": False}, **kwargs)

    @property
    def default_splitter(self):
        return RandomSplitter()

    def get_task_vars(self):
        return FeaturesComputer(nt_features=self.input_var, nt_targets=self.target_var)

    def process(self):
        rnas = RNADataset(debug=self.debug)
        rnas = ResidueAttributeFilter(
            attribute=self.target_var,
            value_checker=lambda val: val is not None,
        )(rnas)
        rnas = PDBIDNameTransform()(rnas)
        return RNADataset(rnas=[r["rna"] for r in rnas])
```

7.) Don't forget to add your task name to the `__init__.py` file. (And if you feel like it, submit a pull request ;) )
