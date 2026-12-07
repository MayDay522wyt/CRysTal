# Derm7pt current-result reproduction

This package preserves the research code behind the current Derm7pt quantitative panels (Figure 7, November 10, 2026) and a portable, dependency-free check of their numerical summaries.

## Immediately reproducible summary

```bash
python reproduce_summary.py
```

This recalculates all 20 method/metric means and sample SDs from the 20 published run observations, checks them against the reference table, and writes `outputs/mean_sd.csv`. This is summary reproduction, not retraining or independent validation of predictions.

## Exact current result definition

- CRysTal: `CR_aux_tendency_first`, repeats 0–5 from `Derm7pt_Official_Refit_20261109`. RN50 layer4; all 2048 neurons; fixed lambda 0.001; corrected official vascular labels; auxiliary ranking objective.
- LE: historical seeds 0–5, `activation_prod`, `idx_111013`.
- CoT: actual runs 1–6 at temperature 1.2, corrected labels.
- CLIP-dissect and BiomedCLIP-dissect: one historical run each.

Feature/tendency agreement and F1/MCC in these panels are pooled across concept-category decisions. They are not the macro-category metrics in the original refit summary. `revision_audit_20261110/derm_method_choice` contains the pooled recomputation.

The current figure mixes historical LE/CLIP references/readouts with corrected CRysTal/CoT batches. It is an exploratory comparison, not a harmonized controlled comparison. The auxiliary variant must not be described as the original response-only CRysTal objective. Runs share test cases. See `reference/README.txt` for the precise statistical procedure.

## Research fitting and evaluation code

`research_code/` retains the original relative directory hierarchy and unchanged research scripts. Main entries under `Interpretability/CRysTal_v1/`:

1. `revision_experiment/Derm7pt_Official_Refit_20261109/run.py`: frozen-feature fitting and tuning.
2. `revision_experiment/Derm7pt_Official_Refit_20261109/resume_refined.py`: convergence refinement.
3. `revision_experiment/Derm7pt_Official_Refit_20261109/verify.py`: independent reconstruction from saved weights and inputs.
4. `revision_audit_20261110/derm_method_choice/`: pooled metrics used by the current figure.
5. `revision_exports/Derm7pt_four_metrics_six_runs_20261110/draw_four_metrics.py`: current plotting source.

These are archival research entry points, not portable one-command training scripts. They retain absolute paths and require the original frozen activations, signed LRP, weights, annotations, manifests, training draws, bootstrap draws and external modules/resources. Plotting also uses a local figure-audit utility. Use a restored working copy and map paths before execution; do not run in the original frozen archive. CoT regeneration is stochastic and cannot guarantee identical outputs.

The local complete refit snapshot contains 404 files, approximately 749 MB unpacked, including frozen inputs and weights. `provenance/file_inventory.json` records required artifact paths and hashes; `provenance/environment.json` records the source environment. Large artifacts, raw clinical images, per-case annotations/predictions and credentials are not included in this code package. From-image end-to-end retraining has not been verified by this packaging task. The preserved historical verification reports PASS for weight-to-prediction reconstruction; that is distinct from a fresh retraining check.

The original environment includes a locally modified timm `vision_transformer.py`; its inventory hash is preserved, but the third-party source is not vendored here. Restore the compatible environment for full research execution.
