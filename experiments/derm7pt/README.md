# Derm7pt

Fit and evaluate the six CRysTal runs reported in Figure 7. The script fits the concept mappings from frozen ResNet-50 layer4 activations and signed layerwise relevance propagation (LRP) scores, selects the ranking parameters on the tuning split, and reports the four test metrics for each run, their mean, and sample standard deviation.

From the repository root, install the experiment dependencies in a Python 3.9 environment and run:

```bash
python -m pip install -r experiments/derm7pt/requirements.txt
python experiments/derm7pt/run.py \
  --features frozen_resnet50_features.npz \
  --manifest manifest.csv \
  --annotations annotations.csv \
  --output results/derm7pt
```

Provide the frozen NPZ with arrays `image_id`, `activations`, and `relevance`, the split manifest with `image_id`, `patient_id`, and `split` columns, and the corrected one-hot annotations with `image_id` and the concept columns listed in `concepts.csv`. Use `--device cpu` to run without CUDA.
