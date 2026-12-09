#!/usr/bin/env python3
"""Steps to a target accuracy against batch size, for the density experiment's optimum (docs/DENSITY_EXPERIMENT.md).

The encrypted run follows the plaintext trajectory to about 1e-7 (series A-D), so the number of optimizer steps K(b) to reach a
validation target is measured in plaintext: same data (YearPrediction, seed-7 split, first 20 features, all training rows in
order), network 20 -> 32 -> 1 tanh, Nesterov 0.9, one step per b consecutive rows. Each batch size gets every learning rate of
the grid (the large-batch model assumes a tuned rate); validation RMSE is recorded after every step.

  python scripts/density_time_to_target.py run OUT.json      needs data/YearPredictionMSD.txt, CPU only
  python scripts/density_time_to_target.py fit OUT.json      K(b) per target, fit K(b) = K_min (1 + B_noise / b), optimum
"""
import json, math, os, sys

R = 16384
BATCHES = (R // 8, R // 4, R // 2, R, 2 * R, 4 * R)
# 19 rates, 8 per decade (x 1.33) from 0.01 to 1.78: a x 3 grid made K(b) jump with the luck of the grid (first run 2026-11-16).
RATES = tuple(round(0.01 * 10 ** (k / 8), 5) for k in range(19))
MAX_STEPS = 1500
T_STEP = 1.743  # measured s per ring-step, 20 -> 32 -> 1 (series A, B)
CONFIG = dict(dataset=dict(kind='yearprediction', path='data/YearPredictionMSD.txt', validation_fraction=0.2, feature_clip=4.0,
                           degree=1, max_features=20, seed=7),
              hidden_layers=[32], initialization_scale=0.125, optimizer='nesterov', momentum=0.9, quality_rmse=10.0)


def curve(job):
    b, lr = job
    import numpy as np
    sys.path.insert(0, 'src')
    from heferl.experiment_data import prepare_data
    from heferl.neural_network import NeuralNetwork
    from heferl.nn_benchmark import make_state, metrics, model_for, targets
    data = prepare_data(CONFIG['dataset'])
    config = dict(CONFIG, learning_rate=lr)
    model = NeuralNetwork(model_for(config, data, 'tanh'), seed=7)
    optimizer = make_state(config, model.parameter_vector().size)
    X, y = data.X_train, targets(data, 'train', model.spec.loss)
    n, rmse = len(X), []
    for step in range(MAX_STEPS):
        start = (step * b) % n
        rows = np.arange(start, start + b) % n  # consecutive rows, wrapping into the next epoch
        try:
            with np.errstate(over='raise', invalid='raise'):
                model.train(X[rows], y[rows], epochs=1, optimizer=optimizer, update_rows=b)
                rmse.append(float(metrics(data, 'validation', model)['rmse']))
        except (FloatingPointError, ValueError):
            break  # diverged
        if not math.isfinite(rmse[-1]):
            rmse.pop()
            break
    return dict(batch=b, lr=lr, rmse=rmse, train_rows=n)


def run(out):
    from multiprocessing import Pool
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    jobs = [(b, lr) for b in BATCHES for lr in RATES]
    with Pool(min(len(jobs), 48)) as pool:
        results = pool.map(curve, jobs)
    json.dump(results, open(out, 'w'))
    print(len(results), 'curves written to', out)


def steps_to(curve_rmse, target):
    return next((i + 1 for i, v in enumerate(curve_rmse) if v <= target), None)


def fit(path):
    import numpy as np
    curves = json.load(open(path))
    best = {b: min(c['rmse']) for b in BATCHES for c in curves if c['batch'] == b and c['rmse']}
    for b in BATCHES:
        best[b] = min(min(c['rmse']) for c in curves if c['batch'] == b and c['rmse'])
        print(f'b = {b:6d}: best validation RMSE within {MAX_STEPS} steps {best[b]:.3f}')
    reachable = max(best.values())  # every batch size reaches this
    targets = [round(reachable + d, 3) for d in (0.4, 0.2, 0.05)]
    report = []
    for target in targets:
        K = {}
        for b in BATCHES:
            options = [(steps_to(c['rmse'], target), c['lr']) for c in curves if c['batch'] == b]
            options = [o for o in options if o[0] is not None]
            K[b] = min(options) if options else (None, None)
        bs = [b for b in BATCHES if K[b][0]]
        x, yk = np.array([1 / b for b in bs]), np.array([K[b][0] for b in bs], float)
        slope, icpt = np.polyfit(x, yk, 1)  # K = K_min + K_min * B_noise / b
        k_min, b_noise = icpt, slope / icpt if icpt > 0 else float('nan')
        time = {b: K[b][0] * math.ceil(b / R) * T_STEP for b in bs}
        opt = min(time, key=time.get)
        print(f'\ntarget RMSE {target}: K_min {k_min:.1f}, B_noise {b_noise:,.0f} rows ({b_noise / R:.2f} R); optimum b = {opt:,} '
              f'({time[opt]:.0f} s)')
        for b in bs:
            model_k = k_min * (1 + b_noise / b)
            print(f'  b {b:6d}: K {K[b][0]:5d} (lr {K[b][1]}), model {model_k:7.1f}, ring-steps {math.ceil(b / R)}, '
                  f'encrypted time {time[b]:8.0f} s, rows seen {K[b][0] * b:,}')
        report.append(dict(target=target, K={b: K[b][0] for b in bs}, lr={b: K[b][1] for b in bs}, k_min=k_min, b_noise=b_noise,
                           time=time, optimum=opt))
    json.dump(dict(best=best, report=report), open(path.replace('.json', '-fit.json'), 'w'), indent=1)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('run', 'fit'):
        sys.exit(__doc__)
    (run if sys.argv[1] == 'run' else fit)(sys.argv[2])
