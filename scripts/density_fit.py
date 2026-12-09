"""Fit cost formulas to the density experiment (points.json) and report the error of each against every point."""
import json, math, sys
import numpy as np

P = json.load(open(sys.argv[1]))
R = 16384


def layers(p):
    sizes = [p['features']] + p['hidden'] + [1]
    return list(zip(sizes[:-1], sizes[1:]))


def weights(p):
    return sum(i * o + o for i, o in layers(p))


def units(p):
    return sum(p['hidden']) + 1


def ring_steps(p):
    return math.ceil(p['rows'] / p['batch']) * math.ceil(p['batch'] / R)


def report(name, pred, meas, label):
    err = [(a - b) / b for a, b in zip(pred, meas)]
    worst = max(range(len(err)), key=lambda i: abs(err[i]))
    print(f'{name:44} median |error| {100 * np.median(np.abs(err)):5.1f} %  worst {100 * err[worst]:+6.1f} % at {label[worst]}')


# 1. ciphertext size and encrypted features
s_ct = np.median([p['feature_cipher_bytes'] / (p['features'] * ring_steps(p)) for p in P])
print(f'ciphertext bytes s_ct = {s_ct:,.0f}  (2 x 6 limbs x 16,384 x 8 B = {2 * 6 * R * 8:,})')
report('encrypted features = f * ring_steps * s_ct', [p['features'] * ring_steps(p) * s_ct for p in P], [p['feature_cipher_bytes'] for p in P], [p['point'] for p in P])

# 2. step time t = a + b * W + c * U on series C and D (series A/B share one network)
cd = [p for p in P if p['series'] in 'CD']
X = np.array([[1, weights(p), units(p)] for p in cd], float)
y = np.array([p['step_seconds'] for p in cd])
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
print(f'step time t = {coef[0]:.3f} s + {1000 * coef[1]:.3f} ms * W + {1000 * coef[2]:.2f} ms * U   (W weights incl. biases, U units incl. output)')
report('step time (fit on C, D)', list(X @ coef), list(y), [p['point'] for p in cd])
ab = [p for p in P if p['series'] in 'AB']
t_ab = coef[0] + coef[1] * weights(ab[0]) + coef[2] * units(ab[0])
report('step time (predicted for A, B)', [t_ab] * len(ab), [p['step_seconds'] for p in ab], [p['point'] for p in ab])
# per-weight alone, for comparison
c1, *_ = np.linalg.lstsq(X[:, :2], y, rcond=None)
report(f'step time a + b W only ({c1[0]:.2f} s + {1000 * c1[1]:.2f} ms W)', list(X[:, :2] @ c1), list(y), [p['point'] for p in cd])

# 3. epoch time = ring_steps * t_step (measured step time of the same point)
report('epoch = ring_steps * step', [ring_steps(p) * p['step_seconds'] for p in P], [p['epoch_seconds'] for p in P], [p['point'] for p in P])
t_ring = np.median([p['epoch_seconds'] / ring_steps(p) for p in ab])
report(f'epoch (A, B) = ring_steps * {t_ring:.3f} s', [ring_steps(p) * t_ring for p in ab], [p['epoch_seconds'] for p in ab], [p['point'] for p in ab])
full = [p for p in P]
pred = [ring_steps(p) * (coef[0] + coef[1] * weights(p) + coef[2] * units(p)) for p in full]
report('epoch, fully predicted (fit step model)', pred, [p['epoch_seconds'] for p in full], [p['point'] for p in full])

# 4. weights uploaded per step: packed ciphertexts
for per in (128, 256):
    glob = [math.ceil(weights(p) / per) * s_ct for p in P]
    lay = [sum(math.ceil((i * o + o) / per) for i, o in layers(p)) * s_ct for p in P]
    report(f'weights up = ceil(W / {per}) * s_ct', glob, [p['weight_upload_bytes_per_step'] for p in P], [p['point'] for p in P])
    report(f'weights up = sum_layers ceil(W_l / {per}) * s_ct', lay, [p['weight_upload_bytes_per_step'] for p in P], [p['point'] for p in P])

# 5. gradients downloaded per step: bytes per packed ciphertext from the data
for per in (128, 256):
    cts = [sum(math.ceil((i * o + o) / per) for i, o in layers(p)) for p in P]
    g = np.median([p['gradient_download_bytes_per_step'] / c for p, c in zip(P, cts)])
    report(f'gradients = sum_l ceil(W_l / {per}) * {g / 1e6:.3f} MB', [c * g for c in cts], [p['gradient_download_bytes_per_step'] for p in P], [p['point'] for p in P])
