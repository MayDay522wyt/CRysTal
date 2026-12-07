# CRysTal

CRysTal provides hierarchical concept explanations at two complementary levels:

- `src/explain_neuron_hier.py`: fits group-aware concept explanations for individual neurons.
- `src/CRysTal_profiling.py`: aggregates neuron explanations into concept-level profiles for a complete model.

## Repository layout

```text
configs/                 Concept-group and mutually exclusive concept definitions
src/explain_neuron_hier.py
src/CRysTal_profiling.py
src/hier_utils.py        Hierarchical grouping utilities
External adapters         See “Project integration” below
```

Generated data, checkpoints, activations, profiles, and experiment logs are intentionally excluded from version control. Dataset locations and model checkpoint locations are environment-specific and should be configured in `src/data_utils.py` before running an experiment.

## Installation

Create an isolated Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The two entry points intentionally do not publish private datasets, checkpoints, or environment-specific adapters.

## Project integration

Before running, place compatible project adapters on `PYTHONPATH`:

- `data_utils.py`, `linear_explanation.py`, and `utils.py` for neuron-level explanations;
- `data_utils.py` and `stat_collect_util.py` for model-level profiling.

These adapters contain dataset and checkpoint locations specific to each installation and are deliberately excluded from this public repository. `src/hier_utils.py` is included because it is method-specific and portable.

## Neuron-level explanations

Run from the repository root so local modules resolve consistently:

```bash
PYTHONPATH=src python src/explain_neuron_hier.py \
  --dataset-name breast_9_all \
  --target-model breast_vit_base_9 \
  --target-layer 'blocks[11].mlp.act' \
  --device cuda \
  --seed 0 \
  --global_seed 2025 \
  --result_dir results/neuron_explanations
```

The default breast concept-group and exclusive-pair files are repository-relative. Other datasets can provide their own JSON files with `--group_mapping` and `--exclusive_pairs`.

## Model-level profiles

Use the neuron-level CSV or hierarchical JSON as `--label-path`:

```bash
PYTHONPATH=src python src/CRysTal_profiling.py \
  --label-path results/neuron_explanations/group_reports_all.json \
  --dataset-name imagenet_val \
  --target-model resnet50 \
  --target-layer fc \
  --mode activation \
  --device cuda \
  --out_dir results/model_profile
```

The profiling output records the command-line parameters, inferred run context, sample and concept counts, timestamp, and Git revision in `args.json`. For formal experiments, archive the dataset version/checksum and random seed alongside this metadata.

## Reproducibility and data policy

- Raw datasets and model checkpoints are not included and should remain read-only.
- Use explicit random seeds for neuron explanation runs.
- Keep generated outputs outside Git; the supplied `.gitignore` covers the default output paths.
- Report both supporting and non-supporting experimental results; explanatory correlations are not causal effects.

## Derm7pt current-result reproduction

See [the Derm7pt reproduction package](reproducibility/derm7pt/README.md) for archived fitting/evaluation code, exact current-figure run definitions, artifact requirements, and interpretation limits. Recompute the current figure means and sample standard deviations without additional dependencies:

```bash
python reproducibility/derm7pt/reproduce_summary.py
```

This check reproduces summaries from saved run observations; full fitting requires separately supplied frozen features, weights and annotations. The current figure uses the clinical auxiliary CRysTal variant and mixed historical/corrected evaluation batches, as documented in the package.
