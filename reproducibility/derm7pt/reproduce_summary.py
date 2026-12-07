"""Recalculate the current figure means/sample SDs using Python's standard library."""
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METRICS = ['Feature agreement', 'Tendency agreement', 'MCC', 'F1']

def main():
    with (ROOT/'reference/plotted_runs.csv').open() as f:
        runs = list(csv.DictReader(f))
    with (ROOT/'reference/mean_sd.csv').open() as f:
        expected = list(csv.DictReader(f))
    actual = []
    for row in expected:
        values = [float(r[row['metric']]) for r in runs if r['short'] == row['method']]
        assert len(values) == int(row['n'])
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else None
        assert math.isclose(mean, float(row['mean']), abs_tol=1e-12)
        assert (sd is None and not row['sd']) or math.isclose(sd, float(row['sd']), abs_tol=1e-12)
        actual.append(dict(method=row['method'], metric=row['metric'], mean=mean, sd='' if sd is None else sd, n=len(values)))
    output = ROOT/'outputs'; output.mkdir(exist_ok=True)
    with (output/'mean_sd.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['method','metric','mean','sd','n'])
        writer.writeheader(); writer.writerows(actual)
    print(f'PASS: {len(runs)} runs, {len(actual)} mean/SD entries match current figure (tolerance 1e-12).')

if __name__ == '__main__':
    main()
