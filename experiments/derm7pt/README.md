# Derm7pt

Fit and evaluate the first CRysTal run included in the Derm7pt analysis in Fig. 7. The script fits concept mappings from frozen ResNet-50 layer4 activations and signed layerwise relevance propagation (LRP) scores. Test metrics are written to `metrics.csv`.

From the repository root, install the experiment dependencies in a Python 3.9 environment and run:

```bash
python -m pip install -r experiments/derm7pt/requirements.txt
python experiments/derm7pt/run.py \
  --features frozen_resnet50_features.npz \
  --manifest manifest.csv \
  --annotations annotations.csv \
  --output results/derm7pt
```

Provide the frozen NPZ with arrays `image_id`, `activations`, and `relevance`, the training and test manifest with `image_id`, `patient_id`, and `split` columns, and the corrected one-hot annotations with `image_id` and the concept columns listed in `concepts.csv`. Use `--device cpu` to run without CUDA.
