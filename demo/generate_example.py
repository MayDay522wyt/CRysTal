"""Recreate the public demo inputs using only synthetic, seeded data."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


GROUPS = [
    ["well-defined margin", "indistinct margin", "angular margin",
     "lobulated margin", "spiculated margin", "smooth margin"],
    ["oval shape", "round shape", "irregular shape"],
    ["heterogeneous echo pattern", "homogeneous echo pattern"],
]
# Contributions of each concept (row) to each simulated neuron (column).
WEIGHTS = np.array([
    [0.05, 1.20, 0.10], [0.40, 0.20, 0.35], [0.65, 0.10, 1.10],
    [0.30, 0.30, 0.40], [1.25, 0.05, 0.15], [0.10, 0.85, 0.05],
    [0.05, 0.95, 0.10], [0.15, 0.40, 0.95], [1.00, 0.10, 0.20],
    [0.85, 0.10, 0.60], [0.10, 0.85, 0.15],
])


def toy_classifier(activations):
    """Use logits s (malignant) and -s (benign), with ties assigned to s."""
    terms = activations * np.array([1, -1, 0.4], dtype=np.float32)
    malignant = terms.sum(axis=1) >= 0
    return malignant.astype(int), np.where(malignant[:, None], terms, -terms)


def generate(output):
    sizes = [len(group) for group in GROUPS]
    grid = list(product(*(range(size) for size in sizes)))
    examples = [(4, 2, 0), (0, 0, 1), (2, 1, 0), (4, 0, 0)]
    indices = np.array(grid * 3 + examples)
    x = np.concatenate([np.eye(size, dtype=int)[indices[:, j]]
                        for j, size in enumerate(sizes)], axis=1)
    metadata = pd.DataFrame(x, columns=[name for group in GROUPS for name in group])
    splits = ["train"] * (2 * len(grid)) + ["fusion"] * len(grid) + ["test"] * len(examples)
    ids = [f"fit-{i+1:03d}" for i in range(3 * len(grid))]
    ids += [f"example-{i+1:02d}" for i in range(len(examples))]
    metadata.insert(0, "split", splits)
    metadata.insert(0, "case_id", ids)

    rng = np.random.default_rng(2025)
    a = (0.2 + x @ WEIGHTS + rng.normal(0, 0.02, (len(x), 3))).astype(np.float32)
    _, relevance = toy_classifier(a)
    output.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output / "concepts.csv", index=False)
    np.save(output / "activations.npy", a, allow_pickle=False)
    np.save(output / "relevance.npy", relevance, allow_pickle=False)


def toy_provider():
    """A trusted --provider example for the network LRP command."""
    import torch
    from collections import OrderedDict

    path = Path(__file__).resolve().parent / "example_data"
    table = pd.read_csv(path / "concepts.csv")
    keep = table.split.eq("test").to_numpy()
    inputs = torch.from_numpy(np.load(path / "activations.npy", allow_pickle=False)[keep])
    dataset = torch.utils.data.TensorDataset(inputs, torch.zeros(len(inputs), dtype=torch.long))
    dataset.case_ids = table.loc[keep, "case_id"].tolist()
    head = toy_head()
    model = torch.nn.Sequential(OrderedDict(neurons=torch.nn.Identity(), head=head))
    return model, dataset, None



def toy_head():
    import torch
    head = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1., -1., .4]]))
    return head


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "example_data")
    generate(parser.parse_args().output)
