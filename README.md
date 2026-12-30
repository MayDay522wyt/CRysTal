# CRysTal

CRysTal fits a concept profile for each neuron of a frozen classifier. For each
case it propagates relevance from the predicted logit to the selected layer,
then sums signed neuron contributions into a clinical evidence vector.
[Reasoning Conflict (RCF)](src/rcf.py) measures the share of dominant evidence
opposing a binary prediction.

## Run the CPU demo

Use an isolated Python 3.9 environment for the pinned reference versions.
From the repository root run the following commands.

```bash
python -m pip install -r demo/requirements.txt
python demo/run_demo.py --check
```

The [offline demo](demo/README.md) fits 3 neurons on 72 synthetic training
rows and 36 fusion rows. It scores 11 concepts on 4 held-out cases, checks
linear-head LRP against the supplied arrays, runs optional forward selection
and computes neuron Diversity, case-level agreement and RCF. Silencing one neuron in a copy of
`example-03` leaves the prediction unchanged and raises RCF from 0% to 38.25%.

[Concept scores](demo/expected_results/explanation.png) ·
[RCF example](demo/expected_results/rcf.png) ·
[Greedy readout](demo/expected_results/greedy.csv) ·
[Evaluation](demo/expected_results/metrics.csv)

The examples illustrate the computations. They contain no patient data or
trained clinical checkpoints and do not establish clinical performance.

## Run each stage, including network LRP

The full [requirements](requirements.txt) include the demo dependencies,
torchvision and Zennit. The commands below use the bundled classifier and
arrays. They need no external dataset adapters or downloaded weights.
Start with a fresh fit directory to avoid mixing repeated fits.

```bash
python -m pip install -r requirements.txt
python src/explain_neuron_hier.py --device cpu --run_both \
  --concepts-csv demo/example_data/concepts.csv \
  --activations-npy demo/example_data/activations.npy \
  --target-model toy --target-layer neurons --save-dir results/fit

PYTHONPATH=demo python src/CRysTal_profiling.py --device cpu \
  --provider generate_example:toy_provider --target-model toy --target-layer neurons \
  --mode relevance --save-signals --label-path results/fit/group_reports_all.json \
  --out_dir results/profile

python src/evaluation.py --scores results/profile/profile.csv \
  --labels demo/example_data/concepts.csv --predictions results/profile/predictions.csv \
  --output results/evaluation

python -m unittest discover -s tests -v
```

The full test suite includes signed LRP on linear and convolutional models.
Only tests requiring Zennit are skipped in the lightweight demo environment.
The commands use the POSIX shell. On other systems add the provider directory
to the Python module search path before running the profiling command.

## Clinical vocabulary

The [clinical table](configs/tendencies/breast.csv) is the reference for
27 descriptors. Its category assignments are checked against the
[group map](configs/concept2group/breast.json). A tendency of −1 means
benign-associated, +1 malignant-associated and 0 neutral or unspecified.
These annotations describe clinical associations, not diagnostic decisions.

| Category | Group key | Descriptors | −1 | 0 | +1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Margin | margin | 8 | 2 | 0 | 6 |
| Orientation | orientation | 2 | 1 | 0 | 1 |
| Shape | shape | 4 | 3 | 0 | 1 |
| Echogenicity | echo | 6 | 1 | 4 | 1 |
| Calcification | calcification | 4 | 1 | 1 | 2 |
| Posterior Features | posterior | 3 | 2 | 0 | 1 |

[Clinical name handling](src/clinical.py) normalizes case and whitespace.
Each descriptor belongs to one group. The default fit uses the original
descriptors without pairwise transformations.

## Fitting and ranked readouts

[Neuron fitting](src/explain_neuron_hier.py) accepts a CSV with unique
`case_id`, `split` and binary concept columns, and a floating-point NumPy
array of frozen activations shaped **cases × neurons** in exactly the same
row order. Use `train` and `fusion` for the disjoint alignment splits. Any
`test` rows are removed before fitting. Prepare subject-disjoint splits upstream.

Only `train` rows determine which binary descriptors can be fitted. Before
grouping or constructing optional pairs, the fitter requires at least 10
positive training rows and a sample standard deviation of at least `1e-5`
per descriptor. This excludes all-zero and all-one columns. Rows in `fusion`
or `test` cannot qualify a descriptor. Fitting stops if none qualify.
The exported `concept_names` give the column order of both weight vectors.
Excluded descriptors cannot enter the greedy readout, case ranking or RCF.
Keep their labels in the evaluation reference so that eligible cases still
count.

1. Each group is fitted to neuron responses on training rows with MSE and
   an L1 penalty on the within-group coefficients (default 0.001).
2. Predictions from the fitted groups on fusion rows are combined by
   minimizing MSE with nonnegative coefficients. Fusion has no penalty or
   sum-to-one constraint. Intercepts in both stages are free.

The fitter uses Adam for 400 within-group steps and 200 fusion steps.
Softplus constrains the coefficients to be nonnegative.

The JSON stores all first-stage coefficients `w[j,g,c]` in `within_group_vector`.
For concept c in group g, `concept_vector` stores the fused coefficient
`W[j,c] = alpha[j,g] * w[j,g,c]`. The response intercept includes
both group and fusion biases. It is excluded from evidence aggregation.
The group CSV shows the largest absolute fused coefficients. The
`per_group_top` field is a display summary of up to five terms per group.

`--run_both` also runs [greedy forward selection](src/greedy.py). Candidate
selection uses the absolute **unscaled within-group weight** `|w[j,c]|` for
the per-group ranking, threshold and ordering across groups. By default,
each group contributes up to two candidates, the threshold is zero and the
compact readout contains at most ten concepts. Fusion coefficients affect
the full mapping only. Equal strengths across groups follow column order.
At each step signed least squares with an intercept is fitted on training
rows for each possible addition. The candidate with the best positive
validation Pearson correlation is selected. Subsequent steps require an
improvement of at least 0.02. Adjust `--preselect_topk`, `--preselect_threshold`,
`--max_length` and `--tolerance` as needed. The greedy CSV and nested
`forward_selection` record are optional readouts. Since validation guides
selection, its correlation is a selection statistic. Case profiling always
uses the full vector.

## Models and case profiles

A trusted `--provider module:factory` returns a PyTorch model, an ordered dataset
and either a batch preprocessing callable or `None`. See
[toy_provider](demo/generate_example.py). The dataset may expose `case_ids`
and return inputs alone or (input, label) pairs. Labels never choose the
LRP target. Keep checkpoint, preprocessing, layer and unit ordering consistent
between fitting and profiling. To extract responses before fitting, supply a provider, layer and
`--mode activation --save-signals --out_dir results/alignment`, omitting
`--label-path`. Check the exported `cases.csv` order against the labels
before supplying `activation.npy` to the fitting command.

[LRP](src/lrp.py) initializes relevance with the predicted logit. A scalar
binary logit z represents scores −z and z. Network LRP uses Zennit's
EpsilonPlusFlat for convolutional networks and EpsilonPlus for dense models.
The implementation applies a torchvision ResNet canonizer when appropriate.
It sums signed relevance over spatial positions or tokens. Activation
extraction averages those axes. The selected module must run exactly once
and return one tensor. Check propagation rules for custom operations or
attention layers. The Python API accepts an explicit compatible composite.
The lightweight demo uses the closed-form LRP-z rule for a bias-free linear head.

[Profiling](src/CRysTal_profiling.py) computes `scores = relevance @ W`
without taking absolute values or truncating the mapping. Outputs include
`profile.csv`, `predictions.csv`, `concept_unit_counts.csv` and `args.json`.

## Evaluation

[Case-level evaluation](src/evaluation.py) aligns rows by case ID and
retains the reference vocabulary even if a scored column was filtered out.
At least one candidate score must exist per reference group. An optional
`split` column selects test references. Ties select the first concept in
reference order. Use finite scores and explicit zero/one annotations.

- Feature agreement counts whether the highest signed score belongs to the
  reference positive set. Groups with no positive labels are excluded.
- Tendency agreement uses references containing exactly one direction.
  Neutral-only and mixed-direction references are excluded. The binary
  prediction is one only for a malignant-associated winner.
- `metrics.csv` includes pooled (micro), category-mean (macro) and per-group
  results, eligible counts, MCC, F1, balanced accuracy and tendency AUROC.
  AUROC uses the maximum malignant score minus the maximum benign score,
  with absent directions contributing zero. Undefined metrics are blank and
  excluded from macro means. `decisions.csv` records each case and group.
- For RCF, supply `case_id,y_pred` with binary predictions. Select the highest
  signed score per group, then take its magnitude. The sum of all selected
  magnitudes, including neutral evidence, is `total_weight`. Only opposing
  evidence enters `conflict_weight`. The [scorer](src/rcf.py) computes
  `RCF = conflict_weight / (total_weight + ε)`. The demo uses ε = `1e-6`
  once per case. Zero total evidence returns zero.
  An optional binary diagnosis column `y_true` additionally produces
  `risk.csv` with AUROC for detecting classification errors.
- [Neuron metrics](src/neuron_metrics.py) expose `neuron_quality` for ability,
  alignment, coverage, diversity and Hoyer sparsity, and `topk_reliability`
  for consistency, redundancy and conflict across repeated runs. Pass
  explicit evaluation pairs for conflict.

### Neuron Diversity

Each neuron report includes `diversity`, calculated from the complete
`within_group_vector` before multiplication by the group fusion coefficients.
It is independent of the optional compact readout and the five-term display limit.

- `D_top` is the fraction of groups represented among up to 10 nonzero
  coefficients ranked by absolute magnitude. Input order breaks ties.
- For each group, `q[g]` is the sum of its positive coefficients over **all**
  retained concepts, including the top-ranked ones. `D_tail` is the fraction
  of groups with `q[g] / (max(q) + 1e-12) >= 0.05`.
- `Diversity = 0.7 * D_top + 0.3 * D_tail`. Both fractions use the number
  of groups in the fitted design.

For `neuron_quality`, pass fused vectors as `weights` and the first-stage
vectors as `within_group_weights`. Both are neuron-by-concept DataFrames
with matching IDs. Omitting the first-stage matrix yields `NaN` for
Diversity. The other four metrics use the fused weights.

## Use and permissions

See [LICENSE](LICENSE) for the current rights notice. Third-party dependencies
retain their own licenses. No external datasets or clinical checkpoints are
distributed here. This software is intended for research evaluation.
