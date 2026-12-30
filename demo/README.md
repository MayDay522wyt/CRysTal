# CRysTal CPU demo

Run the public CRysTal implementation on 112 synthetic samples. The demo fits
three neuron explanations, scores 11 concepts for each of four held-out cases
and computes Reasoning Conflict (RCF). It needs no patient data, model
checkpoint, GPU, account or project-specific adapters. After dependency
installation it runs offline.

## Run from the repository root

Install the four demo dependencies once in an isolated Python environment.

```bash
python -m pip install -r demo/requirements.txt
```

Run the demo with one command.

```bash
python demo/run_demo.py
```

The script writes to `demo/results/`. Use `--output PATH` to select another
directory. Rerunning replaces the eight generated files in that directory.
The bundled reference files stay in [expected_results](expected_results/).

| File | Contents |
| --- | --- |
| [neuron_concept_mapping.json](expected_results/neuron_concept_mapping.json) | Complete within-group and fused vectors, Diversity, fusion coefficients, group correlations and a short display summary for each neuron |
| [concept_scores.csv](expected_results/concept_scores.csv) | One row per held-out case, with 11 signed scores in input column order |
| [explanation.png](expected_results/explanation.png) | All 11 scores for `example-04`, sorted from highest to lowest |
| [greedy.csv](expected_results/greedy.csv) | Optional forward-selection order, final coefficients and validation correlation at each step |
| [metrics.csv](expected_results/metrics.csv) | Pooled, macro and per-group results on four held-out cases |
| [rcf_scores.csv](expected_results/rcf_scores.csv) | Prediction, opposing and total evidence magnitudes, and RCF for the four cases and one paired intervention |
| [rcf_evidence.csv](expected_results/rcf_evidence.csv) | Dominant concept, signed score, tendency, conflict flag, weight and RCF contribution for each group |
| [rcf.png](expected_results/rcf.png) | Comparison of `example-03` before and after silencing neuron 0 |

## Reasoning Conflict

RCF measures how much of the dominant evidence opposes a binary prediction.
All four original cases have RCF = 0. To illustrate a conflict, the demo sets
the first activation of a **copy** of `example-03` to zero after fitting. It
recomputes the toy prediction, signed relevance and concept scores with the
same classifier and mapping. The extra row, `example-03-n0-off`, is a paired
intervention on one synthetic case. The original inputs and 44 scores are unchanged.

![RCF before and after silencing neuron 0 in synthetic example-03](expected_results/rcf.png)

The toy classifier predicts malignant in both scenarios. After the intervention,
the dominant shape changes from irregular to round. Only the round shape opposes
the prediction. With rounded scores, its share is
**0.69512 / (0.84746 + 0.69512 + 0.27450 + 0.000001) ≈ 38.25%**.
The CSV stores RCF on a 0–1 scale. A larger score means more conflict. It does
not estimate the probability of an error. These examples have no diagnostic
ground truth for evaluating error detection or computing RCF-AUC.

[The scorer](../src/rcf.py) uses the following steps.

1. For each of margin, shape and echo, select the highest **signed** concept
   score. A tie selects the first concept in the supplied group order.
2. Look up the selected concept in the [fixed demo mapping](example_data/tendencies.json).
   Its tendency is −1 for benign, +1 for malignant or 0 for neutral. The toy
   prediction is coded as 0 for benign and 1 for malignant. A group conflicts
   when its tendency equals `-(2 * y_pred - 1)`. The sign of the concept score
   alone does not determine conflict.
3. Sum the selected magnitudes into `total_weight`, including neutral evidence.
   Sum only the opposing magnitudes into `conflict_weight`. Both fields retain
   their raw values. The demo uses `RCF_EPSILON = 1e-6` as a numerical example.
   Add it once per case to form the shared denominator `total_weight + ε`.
4. Divide each selected magnitude by that denominator. Sum the contributions
   from conflicting groups to obtain `RCF = conflict_weight / (total_weight + ε)`.
   There is no second normalization. Zero evidence gives zero RCF. If all
   evidence conflicts and the total equals ε, RCF is 0.5.

## Check the results

```bash
python demo/run_demo.py --check
```

This reruns the fit, reloads the saved JSON and checks the fusion coefficients,
both full vectors, Diversity, forward selection, evaluation, case scores, predictions, RCF and group evidence
against the bundled reference (absolute and relative tolerances `1e-4`).
It separately verifies the RCF weights, contributions and ratios within both
sets of CSVs (absolute tolerance `1e-15`, relative tolerance `1e-13`).
It prints `PASS` on success and exits with an error on a mismatch. Plot rendering
can vary across systems, so the check compares the data behind both plots.
The reference environment uses Python 3.9.17,
PyTorch 1.13.0, NumPy 1.25.1, pandas 2.0.3 and Matplotlib 3.9.4.
The RCF reference values are calculated from the stored signed scores.

| Case | Highest scoring concept | Score |
| --- | --- | ---: |
| example-01 | spiculated margin | +3.289 |
| example-02 | well-defined margin | +3.145 |
| example-03 | irregular shape | +1.975 |
| example-04 | spiculated margin | +2.120 |

![Signed concept scores for synthetic example-04](expected_results/explanation.png)

## How the demo works

1. [concepts.csv](example_data/concepts.csv) contains a case ID, a split label
   and one-hot indicators for margin, shape and echo. Row order matches both
   `.npy` files, each with shape `(112, 3)`. The demo uses the same default grouping and
   pair settings as the neuron-level command. Its 11 original concepts cover
   three of the six [breast groups](../configs/concept2group/breast.json).
   The fitter requires at least 10 positives and a sample standard deviation
   of at least `1e-5` on training rows alone. Each margin, shape and echo
   descriptor has 12, 24 and 36 positives, respectively. All 11 qualify.
   No pair features are added.
2. [explain_group_only](../src/explain_neuron_hier.py) fits each neuron using
   `activations.npy`. On 72 training rows it fits nonnegative within-group
   weights using MSE plus L1 (coefficient 0.001, 400 steps). On 36 separate
   fusion rows it fits nonnegative group coefficients using MSE alone
   (200 steps). Intercepts are unconstrained. The four test rows are excluded
   from both fits. Concept combinations repeat across splits with independent
   activation noise.
3. For neuron `j` and concept `c` in group `g`, the full mapping stores
   `w[j,g,c]` in `within_group_vector` and `W[j,c] = alpha[j,g] * w[j,g,c]`
   in `concept_vector`. The `per_group_top` summary displays only five of
   the six margin concepts. Both full vectors retain all six.
4. [CRysTal_profiling.py](../src/CRysTal_profiling.py) reads the mapping and
   aggregates signed neuron relevance computed by linear-head LRP-z.
   It checks this calculation against `relevance.npy`. The score for case
   `i` and concept `c` is `sum_j R[i,j] * W[j,c]`. Each run independently
   checks all 44 scores against the matrix product `R_test @ W`. A negative
   score means that negative neuron contributions outweigh positive ones for
   that concept. Scores are unnormalized and can differ from the input labels.

## Interpreting evaluation results

For each neuron, [Diversity](../README.md#neuron-diversity) uses all 11
first-stage weights before fusion. All three groups appear in the top 10
and all three meet the 5% positive-weight threshold. Each neuron therefore
has Diversity `0.7 × 3/3 + 0.3 × 3/3 = 1.000`. The demo prints these values
and records them in `neuron_concept_mapping.json`.

The four original cases give 12 evaluable case-category pairs. The highest
signed concept matches the reference in 9 of 12 pairs. The direction matches
in 10 of 12. Pooled MCC is 0.6831 and F1 is 0.8750. The additional intervention
is used only for RCF. There is no independent diagnostic ground truth.
The compact readout ranks candidates by absolute unscaled within-group
weight, applies a threshold of zero and keeps at most two per group. Three
groups yield at most six candidates, below the default limit of ten terms.
Forward selection retains 4, 4 and 3 terms for the three neurons. All 11
concepts remain in each full fused vector used for case scoring.

## Synthetic data provenance

[generate_example.py](generate_example.py) creates activations from a fixed
linear combination of the indicators plus Gaussian noise (seed 2025). For a toy
classifier with logits `s` and `-s`, `s = a[0] - a[1] + 0.4 * a[2]`. For the RCF
demonstration we call `s >= 0` malignant and `s < 0` benign. The signed
contributions `[a[0], -a[1], 0.4 * a[2]]` are negated when `s < 0`, so their sum
equals the winning logit. The demo computes these contributions
from the synthetic activations and a bias-free classifier. The
[full network example](../README.md#run-each-stage-including-network-lrp)
also exercises Zennit. The synthetic example starts from stored activations.
Its scores cannot be interpreted as clinical performance estimates.

To regenerate the concept table and neuron arrays separately, run the following
command from the repository root. The tendency mapping is a fixed configuration.

```bash
python demo/generate_example.py --output demo/results/regenerated
```
