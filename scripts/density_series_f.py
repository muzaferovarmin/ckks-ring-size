"""Density series F (1 to 4 rings per step on 65,536 rows): fit epoch = a * steps + c * ciphertexts (per feature column), print time per row.

Usage: python scripts/density_series_f.py experiments/density/points.json experiments/density/series-f-fit.json"""
import json, math, sys
import numpy as np
R, N = 16384, 65536
pts = json.load(open(sys.argv[1]))
F = sorted([p for p in pts if p['series'] == 'F'], key=lambda p: p['batch'])
A = sorted([p for p in pts if p['series'] == 'A'], key=lambda p: p['batch'])
def layout(b, n=N):
    sizes = [min(b, n - i) for i in range(0, n, b)]
    return len(sizes), sum(math.ceil(s / R) for s in sizes)
X = np.array([layout(p['batch']) for p in F], float)
y = np.array([p['epoch_seconds'] for p in F])
(a, c), *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ [a, c]
print(f'a (per step) {a:.3f} s  c (per ciphertext) {c:.3f} s  max |resid| {max(abs(y - pred)):.2f} s  ({100 * max(abs(y - pred) / y):.1f} %)')
assert all(p['steps_per_epoch'] == s for p, (s, _) in zip(F, X))
out = []
for p, (s, k), e in zip(F, X, pred):
    stair = s * math.ceil(p['batch'] / R) * 1.70  # every step costs ceil(b/R) full one-ring steps
    print(f"b {p['batch']:6} ({p['batch'] / R:5.3f} R) steps {s:.0f} cts {k:.0f}  epoch {p['epoch_seconds']:5.2f} fit {e:5.2f}  "
          f"us/row {1e6 * p['epoch_seconds'] / N:6.1f}  gpu {p['sampled_gpu_peak_mib']:.0f}  err {p['max_parameter_error']:.1e} resets {p['trusted_resets']}")
    out.append(dict(batch=p['batch'], steps=s, cts=k, epoch=p['epoch_seconds'], fit=e, us_row=1e6 * p['epoch_seconds'] / N))
for p in A:
    print(f"A b {p['batch']:6} epoch {p['epoch_seconds']:6.2f} us/row {1e6 * p['epoch_seconds'] / p['rows']:6.1f}")
json.dump(dict(a=a, c=c, F=out, A=[dict(batch=p['batch'], epoch=p['epoch_seconds'], us_row=1e6 * p['epoch_seconds'] / p['rows']) for p in A]),
          open(sys.argv[2], 'w'), indent=1)
