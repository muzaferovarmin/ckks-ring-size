"""Density experiment: mean of the two runs per point from results.json (density_experiment.py summary), written to points.json.

Usage: python scripts/density_aggregate.py results.json points.json"""
import json, statistics, sys
from collections import defaultdict
rows = json.load(open(sys.argv[1]))
groups = defaultdict(list)
for r in rows:
    groups[(r['series'], r['point'])].append(r)
keys = ('epoch_seconds', 'step_seconds', 'e2e_seconds', 'input_encryption_seconds', 'feature_cipher_bytes', 'feature_ciphertexts',
        'weight_upload_bytes_per_step', 'gradient_download_bytes_per_step', 'to_owner_bytes', 'to_gpu_bytes', 'sampled_gpu_peak_mib',
        'sampled_gpu_util_mean', 'max_parameter_error')
points = []
for (series, point), runs in groups.items():
    p = {k: runs[0][k] for k in ('series', 'point', 'rows', 'rings', 'batch', 'features', 'hidden', 'parameters', 'steps_per_epoch',
                                  'feature_plain_bytes', 'weight_plain_bytes', 'trusted_resets')}
    for k in keys:
        values = [r[k] for r in runs if r[k] is not None]
        p[k] = statistics.mean(values) if values else None
        if k == 'epoch_seconds' and len(values) > 1:
            p['epoch_spread'] = abs(values[0] - values[1]) / statistics.mean(values)
    p['runs'] = len(runs)
    points.append(p)
json.dump(points, open(sys.argv[2], 'w'), indent=1)
for series in 'ABCD':
    print(f'== {series}')
    for p in [p for p in points if p['series'] == series]:
        if series == 'B' and p['rows'] % 8192 and p['rows'] % 16384 != 1:
            continue  # B: print every half ring and the n + 1 points
        print(f"{p['point']:18} steps {p['steps_per_epoch']:4.0f} epoch {p['epoch_seconds']:7.2f} s (spread {100 * p.get('epoch_spread', 0):4.1f} %) "
              f"step {p['step_seconds']:5.2f} s  feat plain {p['feature_plain_bytes'] / 1e6:6.1f} MB enc {p['feature_cipher_bytes'] / 1e6:7.1f} MB "
              f"({p['feature_ciphertexts']:.0f} cts)  w plain {p['weight_plain_bytes'] / 1e3:6.1f} KB up/step {p['weight_upload_bytes_per_step'] / 1e6:6.1f} MB "
              f"grad/step {p['gradient_download_bytes_per_step'] / 1e6:5.1f} MB  gpu {p['sampled_gpu_peak_mib']:.0f} MiB  err {p['max_parameter_error']:.1e}")
