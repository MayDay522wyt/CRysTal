# CRysTal

CRysTal provides hierarchical concept explanations at two complementary levels:

- `src/explain_neuron_hier.py`: fits group-aware concept explanations for individual neurons.
- `src/CRysTal_profiling.py`: aggregates neuron explanations into concept-level profiles for a complete model.

## Quick start on CPU

Try the [self-contained demo](demo/README.md) from the repository root with
synthetic inputs. Install its dependencies once, then run the script.

```bash
python -m pip install -r demo/requirements.txt
python demo/run_demo.py
```

The demo fits three neuron mappings and scores 11 concepts for four held-out
cases. See `demo/results/` for the JSON mapping, CSV scores and
[example plot](demo/expected_results/explanation.png). Run
`python demo/run_demo.py --check` to compare with the bundled numeric results.
No private adapters, patient data or model downloads are needed for the demo.

## Repository layout

```text
demo/                    CPU demo, synthetic inputs and reference outputs
configs/                 Concept-group and mutually exclusive concept definitions
src/explain_neuron_hier.py
src/CRysTal_profiling.py
src/hier_utils.py        Hierarchical grouping utilities
External adapters         See “Project integration” below
```

Private datasets, model checkpoints and real-data activation caches are excluded from version control. Dataset locations and model checkpoint locations are environment-specific and should be configured in `src/data_utils.py` before running an experiment.

## Installation for real-data experiments

Create an isolated Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The two entry points intentionally do not publish private datasets, checkpoints, or environment-specific adapters.

## Project integration

For real-data experiments, place compatible project adapters on `PYTHONPATH`:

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

The reference fitter learns a separate mapping for each neuron in two stages.

1. **Within-group regression.** Fit each group on the training split by minimizing mean squared error (MSE) plus an L1 penalty on the concept weights. The `--l1` coefficient defaults to 0.001 and applies only to this stage.
2. **Group fusion.** Use the fitted group predictions on a separate split as inputs. Minimize MSE with non-negative fusion coefficients and a free intercept. Fusion has no regularization term or sum-to-one constraint.

Both stages use Adam and leave intercepts unpenalized. Non-negative weights use Softplus. The `--allow_negative` option permits signed within-group coefficients only. The `--disable_meta` ablation skips fusion fitting and sets all group coefficients to one.

Earlier versions applied L1 in both stages. To use the new objective, refit the mapping in a new output directory. Profiling an existing mapping keeps its original coefficients.

## Model-level profiles

Use the same classifier checkpoint, layer and preprocessing as in neuron fitting. The default case-level signal is signed relevance for the predicted class. Pass `--mode activation` to use activations instead. Neuron fitting still targets the frozen model's responses.

For case-level reconstruction, pass `group_reports_all.json` to `--label-path`. Each neuron stores `concept_names` and `concept_vector` in matching design-matrix order. The vector contains every fitted coefficient (group coefficient times within-group weight), including zeros, signed values and any configured derived features. It excludes intercepts and features removed before fitting. Profiling uses all entries without normalization and sums their products with the neuron signals.

The `per_group_top` field (up to five entries per group) and the group CSV (`--max_length` entries) are display summaries. Changing their length does not truncate the full vector. Legacy JSON still loads with a warning. Regenerate the mapping if weights were omitted, since a summary cannot restore them. LE CSV inputs remain supported.

```bash
PYTHONPATH=src python src/CRysTal_profiling.py \
  --label-path results/neuron_explanations/group_reports_all.json \
  --dataset-name breast_9_all \
  --target-model breast_vit_base_9 \
  --target-layer 'blocks[11].mlp.act' \
  --mode relevance \
  --device cuda \
  --out_dir results/model_profile
```

The profiling output records the command-line parameters, inferred run context, sample and concept counts, timestamp, and Git revision in `args.json`. For formal experiments, archive the dataset version/checksum and random seed alongside this metadata.

## Data and outputs

- Raw datasets and model checkpoints are not included and should remain read-only.
- Use explicit random seeds for neuron explanation runs.
- Keep generated outputs outside Git; the supplied `.gitignore` covers the default output paths.
- Report both supporting and non-supporting experimental results; explanatory correlations are not causal effects.

## Derm7pt

The [Derm7pt experiment](experiments/derm7pt/) contains the fitting and evaluation code for the first CRysTal run included in Figure 7.
