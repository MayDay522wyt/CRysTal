"""Apply an exported, frozen readout. Requires only Python and NumPy; no fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def apply(relevance, mapping, metadata):
    relevance = np.asarray(relevance, dtype=float)
    fine_weights = mapping['fine_weights']
    if relevance.ndim != 2 or relevance.shape[1] != fine_weights.shape[1]:
        raise ValueError('Relevance must have shape [images, frozen target-layer neurons]')
    if not np.isfinite(relevance).all():
        raise ValueError('Nonfinite relevance')
    score = relevance @ fine_weights.T + mapping['fine_bias']
    mode = str(mapping['mode'])
    groups = metadata['evaluation_groups']
    tendency = np.asarray(metadata['tendencies'])
    if mode == 'direct':
        return score
    if mode == 'neuron_mass':
        if not bool(mapping['restrict_coverage']):
            return score
        for members in groups.values():
            ix = np.asarray(members, dtype=int)
            allowed = mapping['coverage'][ix]
            if not allowed.any():
                continue
            block = score[:, ix]
            floor = block.min(1) - np.maximum(np.ptp(block, axis=1), 1.)
            score[:, ix] = np.where(allowed[None, :], block, floor[:, None])
        return score
    if mode not in ['preserve', 'partial']:
        raise ValueError('Unknown frozen mode: ' + mode)
    raw = relevance @ mapping['coarse_weights'].T
    for j, members in enumerate(groups.values()):
        ix = np.asarray(members, dtype=int)
        positive = tendency[ix[raw[:, ix].argmax(1)]] == 1
        if mode == 'partial':
            pos = ix[tendency[ix] == 1]
            neg = ix[tendency[ix] != 1]
            margin = raw[:, pos].max(1) - raw[:, neg].max(1)
            plain = margin / mapping['class_sd'][j]
            calibrated = ((margin - mapping['class_mean'][j]) / mapping['class_sd'][j]
                          * mapping['class_a'][j] + mapping['class_b'][j])
            k = float(mapping['shrink'])
            mixed = (1 - k) * plain + k * calibrated
            positive = np.where(mixed > 0, True, np.where(mixed < 0, False, positive))
        allowed = (tendency[ix][None, :] == 1) == positive[:, None]
        block = score[:, ix]
        floor = block.min(1) - np.maximum(np.ptp(block, axis=1), 1.)
        score[:, ix] = np.where(allowed, block, floor[:, None])
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True,
                        help='NPZ: relevance [n, neurons], image_id [n] in original frozen units')
    parser.add_argument('--model-sha256', required=True)
    parser.add_argument('--layer', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    if args.model_sha256 != metadata['diagnostic_model']['sha256']:
        raise ValueError('Diagnostic model checksum differs from frozen experiment')
    if args.layer != metadata['diagnostic_model']['layer']:
        raise ValueError('Target layer differs from frozen experiment')
    weights = args.metadata.parent / metadata['readout_file']
    if sha(weights) != metadata['readout_sha256']:
        raise ValueError('Readout checksum mismatch')
    inputs = np.load(args.input, allow_pickle=False)
    identifiers = inputs['image_id'].astype(str)
    if len(identifiers) != len(inputs['relevance']):
        raise ValueError('Image ID count differs from relevance rows')
    scores = apply(inputs['relevance'], np.load(weights, allow_pickle=False), metadata)
    top = np.column_stack([np.asarray(ix)[scores[:, ix].argmax(1)]
                           for ix in metadata['evaluation_groups'].values()])
    np.savez_compressed(args.output, image_id=identifiers, ranking_scores=scores,
                        concepts=np.asarray(metadata['concepts']),
                        categories=np.asarray(list(metadata['evaluation_groups'])),
                        top_concept_index=top)


if __name__ == '__main__':
    main()
