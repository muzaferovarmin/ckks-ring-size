"""Candidate step-time models on series C and D, least squares, leave-one-out error (honest for 20 points)."""
import json, sys
import numpy as np

P = [p for p in json.load(open(sys.argv[1])) if p['series'] in 'CD']


def lay(p):
    s = [p['features']] + p['hidden'] + [1]
    return [(i * o + o, o) for i, o in zip(s[:-1], s[1:])]  # (weights incl. bias, outputs) per layer


MODELS = {
    'a + b W': lambda p: [1, sum(w for w, _ in lay(p))],
    'a + b1 W_first + b2 W_rest': lambda p: [1, lay(p)[0][0], sum(w for w, _ in lay(p)[1:])],
    'a + b (2 W_first + 3 W_rest)': lambda p: [1, 2 * lay(p)[0][0] + 3 * sum(w for w, _ in lay(p)[1:])],
    'a + b (2 W_first + 3 W_rest) + c L': lambda p: [1, 2 * lay(p)[0][0] + 3 * sum(w for w, _ in lay(p)[1:]), len(lay(p))],
    'a + b1 W_first + b2 W_rest + c L': lambda p: [1, lay(p)[0][0], sum(w for w, _ in lay(p)[1:]), len(lay(p))],
}
y = np.array([p['step_seconds'] for p in P])
for name, f in MODELS.items():
    X = np.array([f(p) for p in P], float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    loo = []
    for i in range(len(P)):
        keep = [j for j in range(len(P)) if j != i]
        c, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        loo.append((X[i] @ c - y[i]) / y[i])
    fit = (X @ coef - y) / y
    worst = int(np.argmax(np.abs(loo)))
    print(f'{name:38} coef {np.array2string(coef, precision=5)}  fit median {100 * np.median(np.abs(fit)):4.1f} %  '
          f'leave-one-out median {100 * np.median(np.abs(loo)):4.1f} % worst {100 * loo[worst]:+6.1f} % ({P[worst]["point"]})')
