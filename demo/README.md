# CRysTal CPU demo

Run the public CRysTal implementation on 112 synthetic samples. The demo fits
three neuron explanations and uses them to score 11 concepts for each of four
held-out cases. It needs no patient data, model checkpoint, GPU, account or
project-specific adapters. After dependency installation it runs offline.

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
directory. Rerunning replaces the three generated files in that directory.
The bundled reference files stay in [expected_results](expected_results/).

| File | Contents |
| --- | --- |
| [neuron_concept_mapping.json](expected_results/neuron_concept_mapping.json) | Group fusion coefficients, group correlations, full fused weights and a short display summary for each neuron |
| [concept_scores.csv](expected_results/concept_scores.csv) | One row per held-out case, with 11 signed scores in input column order |
| [explanation.png](expected_results/explanation.png) | All 11 scores for `example-04`, sorted from highest to lowest |

## Check the results

```bash
python demo/run_demo.py --check
```

This reruns the fit, reloads the saved JSON and checks the fusion coefficients,
complete concept vectors and case scores against the bundled reference
(absolute and relative tolerances `1e-4`). It prints `PASS` on success and exits
with an error on a mismatch. Plot rendering can vary across systems, so the
check uses numeric values. Reference results were generated on CPU with Python
3.9.17, PyTorch 1.13.0, NumPy 1.25.1, pandas 2.0.3 and Matplotlib 3.9.4.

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
   `.npy` files, each with shape `(112, 3)`. The demo uses the supplied design
   matrix directly and looks up groups in [breast.json](../configs/concept2group/breast.json).
2. [explain_group_only](../src/explain_neuron_hier.py) fits each neuron using
   `activations.npy`. On 72 training rows it fits nonnegative within-group
   weights using MSE plus L1 (coefficient 0.001, 400 steps). On 36 separate
   fusion rows it fits nonnegative group coefficients using MSE alone
   (200 steps). Intercepts are unconstrained. The four test rows are excluded
   from both fits. Concept combinations repeat across splits with independent
   activation noise.
3. For neuron `j` and concept `c` in group `g`, the full mapping stores
   `W[j,c] = alpha[j,g] * w[j,g,c]` in `concept_vector`. The six margin
   concepts illustrate why `per_group_top`, which displays at most five
   entries per group, is unsuitable for scoring.
4. [CRysTal_profiling.py](../src/CRysTal_profiling.py) reads the mapping and
   aggregates signed neuron relevance from `relevance.npy`. The score for case
   `i` and concept `c` is `sum_j R[i,j] * W[j,c]`. Each run independently
   checks all 44 scores against the matrix product `R_test @ W`. A negative
   score means that negative neuron contributions outweigh positive ones for
   that concept. Scores are unnormalized and can differ from the input labels.

## Synthetic data provenance

[generate_example.py](generate_example.py) creates activations from a fixed
linear combination of the indicators plus Gaussian noise (seed 2025). For a toy
classifier with logits `s` and `-s`, `s = a[0] - a[1] + 0.4 * a[2]`. The signed
contributions `[a[0], -a[1], 0.4 * a[2]]` are negated when `s < 0`, so their sum
equals the winning logit. These synthetic contributions stand in for cached
relevance. The demo starts with precomputed arrays and skips image inference
and attribution extraction. It demonstrates the calculation only and provides
no evidence of clinical performance or reproduction of paper metrics.

To regenerate the inputs separately, run the following command from the repository root.

```bash
python demo/generate_example.py --output demo/results/regenerated
```
