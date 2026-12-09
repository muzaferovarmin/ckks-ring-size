"""Reproducible plaintext/CKKS NN regression and classification benchmarks.

Regression uses three UCI datasets; classification uses MNIST.

python -m heferl.nn_benchmark download --data-dir data
python -m heferl.nn_benchmark plaintext --config experiments/nn-concrete.json --output artifacts/uci-nn
python -m heferl.nn_benchmark fhe --config experiments/nn-concrete.json --output artifacts/uci-nn
python -m heferl.nn_benchmark fhe-matrix --config experiments/tier0/nn-concrete.json --output artifacts/tier0
python -m heferl.nn_benchmark plaintext --config experiments/nn-mnist.json --output artifacts/mnist-nn
"""
import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile

import numpy as np

from .experiment_data import dataset_task, prepare_data, file_hash
from .metrics import (classification_metrics, improves, meets, quality_rule, regression_metrics,
                      worst)
from .neural_network import (ACTIVATIONS, POLYNOMIAL_COEFFICIENTS, LOSSES, NetworkSpec, NeuralNetwork,
                             LayerSpec, FHENeuralNetwork, encode_targets, output_scores)
from .optimizers import AdamState


SOURCES = {
    'concrete': ('https://archive.ics.uci.edu/static/public/165/data.csv', 'concrete.csv', None),
    'appliances': ('https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip',
                   'energydata_complete.csv', 'energydata_complete.csv'),
    'yearprediction': ('https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip',
                       'YearPredictionMSD.txt', 'YearPredictionMSD.txt'),
    # The four official IDX files go to data/mnist via the MNIST paper benchmark.
    'mnist': (None, 'mnist', None),
}


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def download(data_dir, names):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        url, filename, member = SOURCES[name]
        target = data_dir / filename
        if name == 'mnist':
            from .mnist_paper_benchmark import _download
            _download(target)
            print(f'Using MNIST in {target}', flush=True)
            continue
        if target.exists():
            print(f'Using existing {target}', flush=True)
            continue
        print(f'Downloading {url}', flush=True)
        with tempfile.TemporaryDirectory(dir=data_dir, prefix='uci-download-') as temporary:
            archive = Path(temporary) / 'download'
            request = urllib.request.Request(url, headers={'User-Agent': 'HEFERL-UCI-benchmark/1'})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open('wb') as output:
                shutil.copyfileobj(response, output)
            extracted = Path(temporary) / filename
            if member:
                with zipfile.ZipFile(archive) as bundle:
                    match = [key for key in bundle.namelist() if Path(key).name == member]
                    if len(match) != 1:
                        raise ValueError(f'Expected exactly one {member} in official archive')
                    with bundle.open(match[0]) as source, extracted.open('wb') as output:
                        shutil.copyfileobj(source, output)
            else:
                archive.rename(extracted)
            digest = file_hash(extracted)
            extracted.rename(target)
            save(target.with_suffix(target.suffix + '.source.json'), dict(url=url, sha256=digest))
        print(f'Downloaded {target}', flush=True)


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def git_commit():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                cwd=Path(__file__).parent, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def environment():
    from threadpoolctl import threadpool_info
    return dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                cpu_count=os.cpu_count(), blas=threadpool_info(), cpu_model=cpu_model(),
                hostname=platform.node(), omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                git_commit=git_commit(),
                source_sha256={name: file_hash(Path(__file__).with_name(name)) for name in (
                    'nn_benchmark.py', 'neural_network.py', 'experiment_data.py', 'metrics.py',
                    'fhe_server.py', 'fhe_nn_worker.py', 'fides_backend.py')},
                gpu=subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                    '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
                    if shutil.which('nvidia-smi') else None)


@contextmanager
def gpu_monitor():
    samples, stopped = [], threading.Event()
    def poll():
        while not stopped.is_set():
            query = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
            for line in query.stdout.splitlines():
                index, memory, utilization = [int(part.strip()) for part in line.split(',')]
                samples.append(dict(time=time.time(), gpu=index, memory_mib=memory,
                                    utilization_percent=utilization))
            stopped.wait(2)
    thread = threading.Thread(target=poll, daemon=True)
    if shutil.which('nvidia-smi'):
        thread.start()
    try:
        yield samples
    finally:
        stopped.set()
        if thread.is_alive():
            thread.join(timeout=12)


def network(config, width, activation, outputs=1, loss='mse'):
    """Dense spec; ``hidden_layers: []`` gives a linear (softmax-regression) classifier."""
    hidden = config.get('hidden_layers', [config.get('hidden_units')])
    return NetworkSpec(width, tuple(LayerSpec(units, activation) for units in hidden) + (LayerSpec(outputs),),
                       config['initialization_scale'], loss)


def loss_for(config, activation):
    """Regression and polynomial (fully encrypted) networks use MSE, on one-hot targets
    for classification; exact activations default to softmax cross-entropy."""
    if dataset_task(config['dataset']) == 'regression':
        return 'mse'
    has_hidden = config.get('hidden_layers', [config.get('hidden_units')]) != []
    if activation in POLYNOMIAL_COEFFICIENTS and has_hidden:
        return 'mse'
    return config.get('loss', 'softmax_xent')


def output_units(data, loss):
    if data.task == 'regression':
        return 1
    return 1 if loss == 'sigmoid_xent' else data.n_classes


def model_for(config, data, activation):
    loss = loss_for(config, activation)
    return network(config, data.X_train.shape[1], activation, output_units(data, loss), loss)


def targets(data, split, loss):
    """Training targets: standardized values for regression, encoded labels for classification."""
    y = getattr(data, 'y_' + split)
    if data.task == 'regression':
        return y
    return encode_targets(y, loss, data.n_classes)


def spec_dict(spec):
    return dict(input_dim=spec.input_dim, initialization_scale=spec.initialization_scale, loss=spec.loss,
                layers=[dict(units=layer.units, activation=layer.activation) for layer in spec.layers])


def metrics(data, split, model, confusion=False):
    if data.task == 'classification':
        scores = output_scores(model.spec.loss, model.predict(getattr(data, 'X_' + split)))
        return classification_metrics(getattr(data, 'y_' + split), scores, data.n_classes,
                                      probabilities=model.spec.loss != 'mse', confusion=confusion)
    scale, mean = data.metadata['target_std'], data.metadata['target_mean']
    prediction = model.predict(getattr(data, 'X_' + split)).reshape(-1)
    return regression_metrics(getattr(data, 'y_' + split) * scale + mean, prediction * scale + mean)


def prediction_agreement(data, split, model, reference):
    """Fraction of rows where two classifiers predict the same class."""
    X = getattr(data, 'X_' + split)
    return float(np.mean(model.predict_class(X) == reference.predict_class(X)))


def baselines(data):
    """Trivial and linear references on the same rows and preprocessing."""
    result = {}
    if data.task == 'classification':
        from sklearn.linear_model import LogisticRegression
        logistic = LogisticRegression(max_iter=1000).fit(data.X_train, data.y_train)
        prior = np.bincount(data.y_train, minlength=data.n_classes) / len(data.y_train)
        for split in ('validation', 'test'):
            X, y = getattr(data, 'X_' + split), getattr(data, 'y_' + split)
            result[split] = dict(
                majority=classification_metrics(y, np.tile(prior, (len(y), 1)), data.n_classes),
                logistic=classification_metrics(y, logistic.predict_proba(X), data.n_classes))
        return result
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=1.0).fit(data.X_train, data.y_train)
    for split in ('validation', 'test'):
        y = getattr(data, 'y_' + split)
        result[split] = dict(
            mean=regression_metrics(y * data.metadata['target_std'], np.zeros_like(y)),
            ridge=regression_metrics(y * data.metadata['target_std'],
                ridge.predict(getattr(data, 'X_' + split)) * data.metadata['target_std']))
    return result


def snapshot(model):
    return dict(network=spec_dict(model.spec), weights=[w.tolist() for w in model.weights],
                biases=[b.tolist() for b in model.biases])


def restore(model, artifact):
    for dest, source in zip(model.weights, artifact['weights']):
        dest[:] = source
    for dest, source in zip(model.biases, artifact['biases']):
        dest[:] = source


def privacy(encrypted=False, activation=None, weights='encrypted', trusted_resets=0):
    """What each party observes; mirrors the linear harness's privacy block."""
    block = dict(encrypted_data=encrypted, differential_privacy=False, noise_flooding=False,
                 malicious_worker_verification=False, security_bits=128 if encrypted else None)
    if encrypted:
        polynomial = activation in POLYNOMIAL_COEFFICIENTS
        block.update(worker_observes_weights=False, worker_observes_activations=False,
                     coordinator_decrypts='epoch-end aggregated gradient and loss' if polynomial
                     else 'per-layer activations and deltas (trusted reset)',
                     trusted_resets=trusted_resets)
    return block


def plaintext(config, root):
    root = Path(root) / config['name']
    root.mkdir(parents=True, exist_ok=True)
    trials = []
    for seed in config['seeds']:
        preparation_start = time.perf_counter()
        data = prepare_data(dict(config['dataset'], seed=seed))
        preparation_seconds = time.perf_counter() - preparation_start
        # Both baseline and NN metrics use the same rows and preprocessing.
        baseline = baselines(data)
        rule = quality_rule(config, data.task)
        metric = rule[0]
        for activation in config['activations']:
            path = root / f'{activation}-seed-{seed}.json'
            if path.exists():
                try:
                    trial = json.loads(path.read_text())
                except json.JSONDecodeError:
                    preserved = path.with_name(path.stem + f'.incomplete-{time.time_ns()}.json')
                    path.rename(preserved)
                    print(f'Preserved incomplete result at {preserved}; rerunning trial', flush=True)
                    trial = None
                if trial is not None:
                    if trial.get('config') != config:
                        raise ValueError(f'Existing trial uses different config: {path}')
                    trials.append(trial)
                    continue
            model = NeuralNetwork(model_for(config, data, activation), seed=seed)
            train_targets = targets(data, 'train', model.spec.loss)
            optimizer = AdamState(model.parameter_vector().size, lr=config['learning_rate'])
            history, best, first_hit = [], None, None
            best_score, best_epoch, no_improvement = worst(rule), 0, 0
            started = time.perf_counter()
            status = 'completed'
            for epoch in range(1, config['max_epochs'] + 1):
                compute_start = time.perf_counter()
                try:
                    with np.errstate(over='raise', invalid='raise'):
                        loss = model.train(data.X_train, train_targets, epochs=1, optimizer=optimizer)[0]
                        compute_seconds = time.perf_counter() - compute_start
                        validation_start = time.perf_counter()
                        validation = metrics(data, 'validation', model)
                        z = data.X_validation @ model.weights[0] + model.biases[0]
                except (FloatingPointError, ValueError) as exc:
                    status = 'diverged'
                    history.append(dict(epoch=epoch, failure=str(exc)))
                    break
                elapsed = time.perf_counter() - started
                row = dict(epoch=epoch, train_mse=loss, validation=validation,
                           compute_seconds=compute_seconds, validation_seconds=time.perf_counter() - validation_start,
                           elapsed_seconds=elapsed, validation_preactivation_abs_max=float(np.max(np.abs(z))),
                           validation_outside_fit_fraction=float(np.mean(np.abs(z) > 2)))
                history.append(row)
                if meets(validation[metric], rule) and first_hit is None:
                    first_hit = dict(epoch=epoch, training_seconds=sum(r['compute_seconds'] for r in history),
                                     elapsed_seconds=elapsed, **{'validation_' + metric: validation[metric]})
                if improves(validation[metric], best_score, rule, 1e-6):
                    best_score, best_epoch, no_improvement = validation[metric], epoch, 0
                    best = snapshot(model)
                else:
                    no_improvement += 1
                if no_improvement >= config['patience']:
                    break
            final = snapshot(model) if status == 'completed' else None
            if best is not None:
                restore(model, best)
            trial = dict(config=config, seed=seed, activation=activation, status=status,
                task=data.task, loss=model.spec.loss,
                dataset=data.metadata, preparation_seconds=preparation_seconds,
                history=history, best_epoch=best_epoch, first_quality_hit=first_hit,
                quality=dict(metric=metric, target=rule[1], greater_is_better=rule[2]),
                quality_rmse=config.get('quality_rmse'), best_model=best, final_model=final,
                baseline=baseline, environment=environment(), privacy=privacy(),
                test=metrics(data, 'test', model, confusion=data.task == 'classification')
                if best is not None else None)
            save(path, trial)
            trials.append(trial)
            print(json.dumps(dict(dataset=config['name'], activation=activation, seed=seed,
                status=status, best_epoch=best_epoch, test=trial['test'], first_quality_hit=first_hit)), flush=True)
    rule = quality_rule(config, dataset_task(config['dataset']))
    metric, best_of = rule[0], (max if rule[2] else min)
    # Polynomial networks train fully encrypted, so they are preferred when configured.
    eligible = (config.get('fhe_activations') or [a for a in ('poly_tanh3', 'poly_tanh5')
                if a in config['activations']] or config['activations'])
    candidates = {}
    for activation in eligible:
        rows = [r for r in trials if r['activation'] == activation]
        if len(rows) == len(config['seeds']) and all(r['status'] == 'completed' for r in rows):
            candidates[activation] = float(np.mean([best_of(h['validation'][metric] for h in r['history'])
                                                    for r in rows]))
    if not candidates:
        raise RuntimeError('No stable encrypted-training candidate across all seeds; see saved trials')
    chosen = best_of(candidates, key=candidates.get)
    selection = dict(config=config, activation=chosen, metric=metric,
                     selection_uses='validation only; all configured seeds',
                     encrypted_seed=config['seeds'][0], **{f'mean_best_validation_{metric}': candidates})
    save(root / 'selection.json', selection)
    return selection


class _RecordingAdam(AdamState):
    def step(self, weights, bias, gradient, gradient_bias):
        self.last_gradient = np.asarray(gradient).copy()
        return super().step(weights, bias, gradient, gradient_bias)


class _GradientProbe:
    """Optimizer stand-in that records the gradient and leaves the model unchanged."""
    def step(self, weights, bias, gradient, gradient_bias):
        self.last_gradient = np.asarray(gradient).copy()
        return weights, bias


def plaintext_gradient(spec, parameters, X, y):
    """Plaintext loss and full-batch gradient at the given parameter vector."""
    network = NeuralNetwork(spec)
    network.set_parameters(np.asarray(parameters, dtype=float))
    probe = _GradientProbe()
    loss = network.train(X, y, epochs=1, optimizer=probe)[0]
    return loss, probe.last_gradient


def gradient_limit(tolerance, expected):
    """Absolute limit for the gradient check: tolerance x max(1, largest expected entry)."""
    return tolerance * max(1.0, float(np.max(np.abs(expected))))


WEIGHT_MODES = ('encrypted',)  # Workers never see a plaintext weight.
# Per-run result names; progress and profile files use the same stem with another suffix.
FHE_RESULT = re.compile(r'fhe-(?P<activation>%s)(?P<encrypted_weights>-encw)?-s(?P<seed>\d+)-r(?P<run>\d+)\.json'
                        % '|'.join(map(re.escape, sorted(ACTIVATIONS, key=len, reverse=True))))


def fhe_stem(activation, seed, run, weights='encrypted'):
    return f'fhe-{activation}{"-encw" if weights == "encrypted" else ""}-s{seed}-r{run}'


def record_failure(root, config, crypto, history, exc, resource_samples=None, **run):
    path = root / 'fhe-failed.json'
    if path.exists():
        path = root / f'fhe-failed-{time.time_ns()}.json'
    save(path, dict(config=config, crypto=crypto, status='failed', error=str(exc), history=history,
                    resource_samples=resource_samples, **run))


def encrypted(config, root, crypto_override=None, residency='full', window_batches=2,
              seed=None, run=None, activation=None, weights='encrypted', input_cache=True, workers=1):
    """One encrypted run. Without seed/run/activation/weights it writes the legacy fhe.json."""
    from .fhe_common import Config
    from .fhe_profile import PipelineProfiler
    from .fhe_server import _run_resident_neural_network
    import ray

    root = Path(root).resolve() / config['name']
    selection = json.loads((root / 'selection.json').read_text())
    if selection['config'] != config:
        raise ValueError('Selection config mismatch')
    legacy = seed is None and run is None and activation is None
    seed = selection['encrypted_seed'] if seed is None else seed
    activation = activation or selection['activation']
    run = run or 0
    if seed not in config['seeds'] or activation not in config['activations']:
        raise ValueError('Encrypted seed and activation must come from the plaintext stage')
    if weights not in WEIGHT_MODES:
        raise ValueError(f'weights must be one of {WEIGHT_MODES}')
    reference = json.loads((root / f'{activation}-seed-{seed}.json').read_text())
    stem = 'fhe' if legacy else fhe_stem(activation, seed, run, weights)
    output = root / f'{stem}.json'
    progress_path, profile_path = ((root / 'fhe-progress.json', root / 'fhe-profile.json') if legacy else
                                   (root / f'{stem}.progress.json', root / f'{stem}.profile.json'))
    if output.exists():
        raise FileExistsError(output)
    run_fields = dict(seed=seed, repeat=run, activation=activation, weights=weights)
    # Legacy failures keep their old shape so the summary pairs them with fhe.json.
    failure_fields = {} if legacy else run_fields
    data = prepare_data(dict(config['dataset'], seed=seed))
    rule = quality_rule(config, data.task)
    metric = rule[0]
    # The drift check compares the gradient and loss at the encrypted model's own pre-step
    # parameters. A parameter limit is enforced only when the config sets one: Adam's first
    # step is about lr*sign(g), so CKKS noise on near-zero gradients flips whole steps.
    verification_limits = dict(dict(gradient=1e-3, loss=.001), **config.get('verification_tolerance', {}))
    crypto = dict(config['crypto'])
    crypto.update(crypto_override or {})
    previous_failures = sorted(p.name for p in root.glob('fhe-failed*.json') if legacy or all(
        json.loads(p.read_text()).get(key) == value for key, value in run_fields.items()))
    if previous_failures and profile_path.exists():
        profile_path.rename(root / f'{stem}-profile-failed-{time.time_ns()}.json')
    run_id = f'uci-{config["name"]}-{time.time_ns()}'
    cfg = Config(training_mode='nn', worker_backend='fideslib', num_workers=workers,
        nn_epochs=len(reference['history']), nn_dataset_residency=residency,
        nn_window_batches=window_batches,
        nn_persistent_session=False, nn_pack_gradients=True,
        ring_dim=crypto['ring_dim'], chunk_size=crypto['slots'],
        compute_depth_per_round=crypto['depth'], scaling_mod_size=crypto['scaling_mod_size'],
        first_mod_size=crypto['first_mod_size'], depth_buffer=0,
        optimizer='adam', optimizer_lr=config['learning_rate'],
        nn_learning_rate=config['learning_rate'], run_id=run_id, nn_bundle_run_id=run_id,
        nn_input_cache=input_cache,
        **({'ckks_complex': bool(crypto['complex'])} if 'complex' in crypto else {}))
    if not ray.is_initialized():
        ray.init(address=os.environ.get('RAY_ADDRESS', 'auto'), runtime_env={'env_vars': {
            name: os.environ[name] for name in ('PYTHONPATH', 'FHE_STORAGE_BACKEND', 'FHE_DATA_DIR',
                'TMPDIR', 'PYTHONUNBUFFERED') if name in os.environ}})
    profiler = PipelineProfiler(True)
    started = time.perf_counter()
    try:
        with profiler.step('crypto_setup'):
            model = FHENeuralNetwork.create(model_for(config, data, activation), cfg, seed=seed)
    except BaseException as exc:
        record_failure(root, config, crypto, [], exc, **failure_fields)
        save(profile_path, profiler.events)
        raise
    model.profiler = profiler
    history, best, first_hit = [], None, None
    best_score, best_epoch = worst(rule), 0
    train_targets = targets(data, 'train', model.spec.loss)
    evaluator = NeuralNetwork(model.spec, seed=seed)
    verification = NeuralNetwork(model.spec, seed=seed)
    verification_optimizer = _RecordingAdam(verification.parameter_vector().size, lr=config['learning_rate'])
    # The separately measured plaintext trajectory supplies epoch-by-epoch loss
    # checks; per-epoch plaintext verification is outside encrypted epoch timers.
    max_parameter_error = 0.0
    max_gradient_error = 0.0
    minimum_agreement = None
    observed_gradient = None
    observed_parameters = None
    resource_samples = []

    def record_gradient(gradients):
        nonlocal observed_gradient, observed_parameters
        observed_gradient = np.concatenate([v.ravel() for pair in gradients for v in pair])
        # Called before the optimizer step: the model still holds the parameters
        # this gradient was evaluated at.
        observed_parameters = model.parameter_vector().copy()

    def progress(phase, current, total, *epoch):
        if phase == 'encrypt' and (current in (1, total) or current % 10 == 0):
            print(f'[benchmark] encrypted input batch {current}/{total}', flush=True)

    def completed_epoch(current, epoch, loss):
        nonlocal best, best_score, best_epoch, first_hit, max_parameter_error, max_gradient_error
        nonlocal minimum_agreement
        verification_start = time.perf_counter()
        # Lock-step plaintext trajectory, for reporting only.
        verification.train(data.X_train, train_targets, epochs=1, optimizer=verification_optimizer)
        error = float(np.max(np.abs(current.parameter_vector() - verification.parameter_vector())))
        max_parameter_error = max(max_parameter_error, error)
        # The check: same parameters, so the only difference is CKKS noise.
        expected_loss, expected_gradient = plaintext_gradient(
            current.spec, observed_parameters, data.X_train, train_targets)
        gradient_error = float(np.max(np.abs(observed_gradient - expected_gradient)))
        max_gradient_error = max(max_gradient_error, gradient_error)
        limit = gradient_limit(verification_limits['gradient'], expected_gradient)
        if (gradient_error > limit or abs(loss - expected_loss) > verification_limits['loss']
                or error > verification_limits.get('parameter', np.inf)):
            save(root / f'fhe-diagnostic-{time.time_ns()}.json', dict(epoch=epoch,
                crypto=crypto, parameter_max_error=error, gradient_max_error=gradient_error,
                gradient_limit=limit, expected_gradient=expected_gradient.tolist(),
                encrypted_gradient=observed_gradient.tolist(),
                expected_model=snapshot(verification), encrypted_model=snapshot(current)))
            raise RuntimeError(f'Encrypted numerical drift at epoch {epoch}: gradient={gradient_error} '
                               f'(limit {limit}), loss={loss - expected_loss}, parameters={error}')
        restore(evaluator, snapshot(current))
        validation = metrics(data, 'validation', evaluator)
        # The same epoch of the plaintext trajectory, for a side-by-side comparison.
        plaintext_validation = metrics(data, 'validation', verification)
        agreement = None
        if data.task == 'classification':
            agreement = prediction_agreement(data, 'validation', evaluator, verification)
            minimum_agreement = agreement if minimum_agreement is None else min(minimum_agreement, agreement)
        epoch_event = [e for e in profiler.events if e['step'] == 'nn_epoch'][-1]
        elapsed = time.perf_counter() - started
        row = dict(epoch=epoch, train_mse=loss, validation=validation,
            plaintext_validation=plaintext_validation, validation_prediction_agreement=agreement,
            epoch_seconds=epoch_event['seconds'], elapsed_seconds=elapsed,
            parameter_max_error=error, loss_absolute_error=abs(loss - expected_loss),
            gradient_max_error=gradient_error,
            verification_validation_seconds=time.perf_counter() - verification_start)
        history.append(row)
        if improves(validation[metric], best_score, rule):
            best_score, best_epoch, best = validation[metric], epoch, snapshot(current)
        if first_hit is None and meets(validation[metric], rule):
            first_hit = dict(epoch=epoch, training_seconds=sum(r['epoch_seconds'] for r in history),
                elapsed_seconds=elapsed, **{'validation_' + metric: validation[metric]})
        save(progress_path, dict(config=config, history=history,
            first_quality_hit=first_hit, best_epoch=best_epoch))
        return False

    try:
        with gpu_monitor() as resource_samples:
            losses = _run_resident_neural_network(model, data.X_train, train_targets, cfg,
                cfg.sample_capacity, progress, epoch_callback=completed_epoch,
                gradient_callback=record_gradient)
        final = snapshot(model)
        evaluation_start = time.perf_counter()
        restore(evaluator, best)
        test = metrics(data, 'test', evaluator, confusion=data.task == 'classification')
        evaluation_seconds = time.perf_counter() - evaluation_start
        epoch_times = [h['epoch_seconds'] for h in history]

        def seconds(step):
            return float(sum(e['seconds'] for e in profiler.events if e['step'] == step))
        setup = dict(crypto_setup_seconds=seconds('crypto_setup'),
                     input_encryption_seconds=seconds('nn_encrypt_input'),
                     input_cache_hit=any(e['step'] == 'nn_input_cache_hit' for e in profiler.events),
                     gpu_workers=cfg.num_workers)
        uploads = [e['bytes'] for e in profiler.events if e['step'] == 'nn_weight_upload']
        encryption_summary = profiler.summarize_encryption()
        encryption_dict = encryption_summary.to_dict() if encryption_summary and encryption_summary.total_ciphertexts > 0 else None
        if encryption_dict:
            print(f"[benchmark] input encryption: {encryption_summary.total_ciphertexts} ciphertexts, "
                  f"{encryption_summary.total_samples} samples in {encryption_summary.total_wall_seconds:.3f}s "
                  f"(pure encrypt: {encryption_summary.pure_encrypt_seconds:.3f}s, "
                  f"encode: {encryption_summary.encode_seconds:.3f}s, "
                  f"serialize: {encryption_summary.serialize_seconds:.3f}s, "
                  f"io: {encryption_summary.io_seconds:.3f}s, "
                  f"throughput: {encryption_summary.throughput_ciphertexts_per_sec:.1f} cts/s, "
                  f"{encryption_summary.throughput_samples_per_sec/1e3:.1f} ksamples/s)", flush=True)
        trial = dict(config=config, selection=selection, dataset=data.metadata, environment=environment(),
            status='completed', history=history, losses=losses, best_epoch=best_epoch,
            best_model=best, final_model=final, task=data.task, loss=model.spec.loss, test=test,
            **run_fields, **setup, evaluation_seconds=evaluation_seconds,
            # Training-only epochs plus setup and final evaluation; excludes per-epoch verification.
            e2e_seconds=sum(setup.values()) + sum(epoch_times) + evaluation_seconds,
            weight_bytes_per_epoch=float(np.median(uploads)) if uploads else None,
            weight_encrypt_seconds=seconds('nn_weight_encrypt'),
            gpu_peak_mib=max((s['memory_mib'] for s in resource_samples), default=None),
            privacy=privacy(True, activation, weights, model.trusted_reset.reset_count),
            first_quality_hit=first_hit, trusted_resets=model.trusted_reset.reset_count,
            maximum_parameter_error=max_parameter_error, maximum_gradient_error=max_gradient_error,
            verification_tolerance=verification_limits, elapsed_seconds=time.perf_counter() - started,
            minimum_validation_prediction_agreement=minimum_agreement,
            epoch_median_seconds=float(np.median(epoch_times)),
            warm_epoch_median_seconds=float(np.median(epoch_times[1:] or epoch_times)),
            parameter_count=model.parameter_vector().size,
            previous_failed_attempts=previous_failures,
            resource_samples=resource_samples,
            crypto=dict(crypto, security_bits=128, gradient_export='slot-packed per layer',
                        pack_block=cfg.nn_pack_block or None, weight_block=cfg.nn_weight_block or None),
            encryption=encryption_dict,
            gradient_normalization=('2 / target_count applied after epoch-end decryption'
                                    if model.spec.polynomial_mode else
                                    f'{model.spec.loss} output delta normalized by the trusted reset'),
            evaluation='trusted plaintext validation/test of decrypted model parameters')
        save(output, trial)
        print(json.dumps(dict(dataset=config['name'], status=trial['status'], test=trial['test'],
            first_quality_hit=first_hit, epoch_median_seconds=trial['epoch_median_seconds'])), flush=True)
    except BaseException as exc:
        record_failure(root, config, crypto, history, exc, resource_samples, **failure_fields)
        raise
    finally:
        save(profile_path, profiler.events)


MATRIX_KEYS = ('fhe_seeds', 'fhe_repeats', 'fhe_weights', 'fhe_ablation_activations')


def fhe_schedule(config, selection):
    """Selected activation x fhe_seeds x repeats, plus one exact-activation
    ablation run per seed; shuffled with order_seed so no mode always runs first."""
    seeds = config.get('fhe_seeds', [selection['encrypted_seed']])
    runs = [dict(activation=selection['activation'], seed=seed, run=run, weights=weights)
            for weights in config.get('fhe_weights', ['encrypted']) for seed in seeds
            for run in range(config.get('fhe_repeats', 1))]
    runs += [dict(activation=activation, seed=seed, run=0, weights='encrypted')
             for activation in config.get('fhe_ablation_activations', []) for seed in seeds]
    random.Random(config.get('order_seed', 0)).shuffle(runs)
    return runs


def fhe_matrix(config, root, extra_args=()):
    """Run each scheduled encrypted run in its own process; existing results are skipped.

    Returns the schedule entries that failed. Logs go to root/<name>/logs.
    """
    directory = Path(root).resolve() / config['name']
    selection = json.loads((directory / 'selection.json').read_text())
    if selection['config'] != config:
        raise ValueError('Selection config mismatch')
    config_path = directory / 'matrix-config.json'
    save(config_path, config)
    failures = []
    for entry in fhe_schedule(config, selection):
        stem = fhe_stem(**entry)
        if (directory / f'{stem}.json').exists():
            continue
        log = directory / 'logs' / f'{stem}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'heferl.nn_benchmark', 'fhe', '--config', str(config_path),
                   '--output', str(Path(root).resolve()), '--seed', str(entry['seed']),
                   '--run', str(entry['run']), '--activation', entry['activation'],
                   '--weights', entry['weights'], *extra_args]
        print(f'[fhe-matrix] {config["name"]} {stem}', flush=True)
        with log.open('a') as handle:
            code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code:
            print(f'[fhe-matrix] {stem} failed ({code}); see {log}', flush=True)
            failures.append(entry)
    return failures


def summarize(root):
    root = Path(root)
    rows = []
    names = set(SOURCES) | {path.name for path in root.iterdir()
                            if path.is_dir() and (path / 'selection.json').exists()}

    def row(name, method, task, metric, scores, **fields):
        # Every row has the same columns so regression and classification share one CSV.
        mean = float(np.mean(scores)) if scores else None
        std = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
        regression = metric == 'rmse'
        return dict(dataset=name, task=task, method=method, metric=metric, runs=fields.pop('runs'),
                    failures=fields.pop('failures'), test_metric_mean=mean, test_metric_std=std,
                    test_rmse_mean=mean if regression else None, test_rmse_std=std if regression else None,
                    **fields)

    for name in sorted(names):
        path = root / name
        if not path.is_dir():
            continue
        task, metric = 'regression', 'rmse'
        for activation in ACTIVATIONS:
            trials = [json.loads(p.read_text()) for p in sorted(path.glob(f'{activation}-seed-*.json'))]
            completed = [r for r in trials if r['status'] == 'completed']
            if not trials:
                continue
            task = trials[0].get('task', 'regression')
            metric = trials[0].get('quality', {}).get('metric', 'rmse')
            scores = [r['test'][metric] for r in completed]
            epoch_times = [h['compute_seconds'] for r in completed for h in r['history'] if 'compute_seconds' in h]
            rows.append(row(name, activation, task, metric, scores, runs=len(trials),
                failures=len(trials) - len(completed),
                quality_hits=sum(r['first_quality_hit'] is not None for r in completed),
                epoch_median_seconds=float(np.median(epoch_times)) if epoch_times else None))
        if (path / 'fhe.json').exists():
            result = json.loads((path / 'fhe.json').read_text())
            failures = len(list(path.glob('fhe-failed*.json')))
            metric = result['selection'].get('metric', 'rmse')
            rows.append(row(name, 'fhe-' + result['selection']['activation'], result.get('task', 'regression'),
                metric, [result['test'][metric]], runs=1 + failures, failures=failures,
                quality_hits=int(result['first_quality_hit'] is not None),
                epoch_median_seconds=result['warm_epoch_median_seconds']))
        elif (path / 'fhe-failed.json').exists():
            failures = len(list(path.glob('fhe-failed*.json')))
            rows.append(row(name, 'fhe-failed', task, metric, [], runs=failures, failures=failures,
                quality_hits=0, epoch_median_seconds=None))
    save(root / 'summary.json', rows)
    if rows:
        with (root / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(rows, indent=2))


def profile_encryption(config=None, crypto_override=None, num_ciphertexts=20, output=None, threads=None):
    from .fhe_common import Config
    from .fhe_profile import PipelineProfiler
    from .fhe_server import setup_crypto_context
    from openfhe import Serialize, BINARY

    if threads is not None:
        os.environ['OMP_NUM_THREADS'] = str(threads)

    crypto = dict(ring_dim=16384, slots=8192, depth=2, scaling_mod_size=30, first_mod_size=35)
    if config and 'crypto' in config:
        crypto.update(config['crypto'])
    crypto.update(crypto_override or {})

    print(f"[profile-encryption] setting up CKKS context: ring_dim={crypto['ring_dim']}, "
          f"slots={crypto['slots']}, depth={crypto['depth']}, "
          f"scaling_mod_size={crypto['scaling_mod_size']}, first_mod_size={crypto['first_mod_size']}...",
          flush=True)
    setup_start = time.perf_counter()
    cfg = Config(ring_dim=crypto['ring_dim'], chunk_size=crypto['slots'],
                 compute_depth_per_round=crypto['depth'], scaling_mod_size=crypto['scaling_mod_size'],
                 first_mod_size=crypto['first_mod_size'], depth_buffer=0)
    cc, keys = setup_crypto_context(cfg)
    setup_seconds = time.perf_counter() - setup_start

    slots = crypto['slots']
    rng = np.random.default_rng(42)

    # Cold run
    cold_vec = rng.standard_normal(slots).tolist()
    cold_start = time.perf_counter()
    cold_pt = cc.MakeCKKSPackedPlaintext(cold_vec)
    cold_ct = cc.Encrypt(keys.publicKey, cold_pt)
    cold_ser = Serialize(cold_ct, BINARY)
    cold_seconds = time.perf_counter() - cold_start

    encode_times = []
    encrypt_times = []
    serialize_times = []
    total_times = []
    bytes_sizes = []

    profiler = PipelineProfiler(True)
    for _ in range(num_ciphertexts):
        vec = rng.standard_normal(slots).tolist()
        t0 = time.perf_counter()
        with profiler.step("crypto_encode", ciphertexts=1, samples=slots):
            pt = cc.MakeCKKSPackedPlaintext(vec)
        t1 = time.perf_counter()
        with profiler.step("crypto_encrypt", ciphertexts=1, samples=slots):
            ct = cc.Encrypt(keys.publicKey, pt)
        t2 = time.perf_counter()
        with profiler.step("crypto_serialize", ciphertexts=1):
            ser = Serialize(ct, BINARY)
        t3 = time.perf_counter()

        encode_times.append(t1 - t0)
        encrypt_times.append(t2 - t1)
        serialize_times.append(t3 - t2)
        total_times.append(t3 - t0)
        bytes_sizes.append(len(ser))

    summary = profiler.summarize_encryption().to_dict()
    ciphertext_bytes = int(np.mean(bytes_sizes)) if bytes_sizes else 0

    stats = dict(
        crypto=crypto,
        setup_seconds=setup_seconds,
        cold_latency_ms=cold_seconds * 1000.0,
        ciphertext_bytes=ciphertext_bytes,
        ciphertext_mb=ciphertext_bytes / (1024 * 1024),
        num_ciphertexts=num_ciphertexts,
        encode_ms=dict(
            mean=float(np.mean(encode_times) * 1000.0),
            std=float(np.std(encode_times, ddof=1) * 1000.0) if len(encode_times) > 1 else 0.0,
            median=float(np.median(encode_times) * 1000.0),
            min=float(np.min(encode_times) * 1000.0),
            max=float(np.max(encode_times) * 1000.0),
            p95=float(np.percentile(encode_times, 95) * 1000.0),
        ),
        encrypt_ms=dict(
            mean=float(np.mean(encrypt_times) * 1000.0),
            std=float(np.std(encrypt_times, ddof=1) * 1000.0) if len(encrypt_times) > 1 else 0.0,
            median=float(np.median(encrypt_times) * 1000.0),
            min=float(np.min(encrypt_times) * 1000.0),
            max=float(np.max(encrypt_times) * 1000.0),
            p95=float(np.percentile(encrypt_times, 95) * 1000.0),
        ),
        serialize_ms=dict(
            mean=float(np.mean(serialize_times) * 1000.0),
            std=float(np.std(serialize_times, ddof=1) * 1000.0) if len(serialize_times) > 1 else 0.0,
            median=float(np.median(serialize_times) * 1000.0),
            min=float(np.min(serialize_times) * 1000.0),
            max=float(np.max(serialize_times) * 1000.0),
            p95=float(np.percentile(serialize_times, 95) * 1000.0),
        ),
        total_ms=dict(
            mean=float(np.mean(total_times) * 1000.0),
            std=float(np.std(total_times, ddof=1) * 1000.0) if len(total_times) > 1 else 0.0,
            median=float(np.median(total_times) * 1000.0),
            min=float(np.min(total_times) * 1000.0),
            max=float(np.max(total_times) * 1000.0),
            p95=float(np.percentile(total_times, 95) * 1000.0),
        ),
        throughput=dict(
            ciphertexts_per_sec=float(1.0 / np.mean(total_times)) if total_times else 0.0,
            pure_encrypt_cts_per_sec=float(1.0 / np.mean(encrypt_times)) if encrypt_times else 0.0,
            samples_per_sec=float(slots / np.mean(total_times)) if total_times else 0.0,
            mb_per_sec=float((ciphertext_bytes / (1024 * 1024)) / np.mean(serialize_times)) if serialize_times else 0.0,
        ),
        profiler_summary=summary,
    )

    print()
    print("=" * 72)
    print("                 FHE CKKS ENCRYPTION PROFILING REPORT")
    print("=" * 72)
    print(f" Ring Dim: {crypto['ring_dim']} | Slots: {crypto['slots']} | Depth: {crypto['depth']} | Security: 128-bit")
    print(f" Moduli: first={crypto['first_mod_size']}b, scaling={crypto['scaling_mod_size']}b | Ciphertext Size: {stats['ciphertext_mb']:.2f} MB")
    print(f" Crypto Setup: {setup_seconds:.3f} s | Cold Run Latency: {stats['cold_latency_ms']:.2f} ms")
    print("-" * 72)
    print(f" {'Phase':<14} | {'Mean (ms)':<10} | {'Median (ms)':<11} | {'Min (ms)':<9} | {'Max (ms)':<9} | {'% Total':<7}")
    print("-" * 72)
    tot_mean = stats['total_ms']['mean']
    for phase, pkey in [('Encode', 'encode_ms'), ('Pure Encrypt', 'encrypt_ms'), ('Serialize', 'serialize_ms')]:
        pdata = stats[pkey]
        pct = (pdata['mean'] / tot_mean * 100.0) if tot_mean else 0.0
        print(f" {phase:<14} | {pdata['mean']:<10.2f} | {pdata['median']:<11.2f} | {pdata['min']:<9.2f} | {pdata['max']:<9.2f} | {pct:<7.1f}%")
    print("-" * 72)
    print(f" {'Total (warm)':<14} | {stats['total_ms']['mean']:<10.2f} | {stats['total_ms']['median']:<11.2f} | {stats['total_ms']['min']:<9.2f} | {stats['total_ms']['max']:<9.2f} | 100.0%")
    print("=" * 72)
    print(f" Throughput: {stats['throughput']['ciphertexts_per_sec']:.1f} cts/s (pure encrypt: {stats['throughput']['pure_encrypt_cts_per_sec']:.1f} cts/s)")
    print(f"             {stats['throughput']['samples_per_sec']/1000.0:.1f} ksamples/s | {stats['throughput']['mb_per_sec']:.1f} MB/s (serialization)")
    print("=" * 72)
    print()

    if output:
        output = Path(output)
        if output.is_dir() or not output.suffix:
            output = output / 'encryption-profile.json'
        save(output, stats)
        print(f"Saved profiling results to {output}", flush=True)

    return stats


def validate_config(config):
    """Reject malformed benchmark configs before any data is loaded."""
    task = dataset_task(config['dataset'])
    for key in ('max_epochs', 'patience') + (() if 'hidden_layers' in config else ('hidden_units',)):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if 'hidden_layers' in config:
        hidden = config['hidden_layers']
        if not isinstance(hidden, list) or any(type(units) is not int or units < 1 for units in hidden):
            raise ValueError('hidden_layers must be a list of positive integers')
        if not hidden and task != 'classification':
            raise ValueError('hidden_layers may be empty only for classification')
    for key in ('learning_rate', 'initialization_scale'):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    metric, target, _ = quality_rule(config, task)
    if task == 'regression' and metric == 'rmse' and target <= 0:
        raise ValueError('quality_rmse must be positive and finite')
    if not config.get('activations') or any(a not in ACTIVATIONS for a in config['activations']):
        raise ValueError(f'activations must be a nonempty subset of {sorted(ACTIVATIONS)}')
    if 'loss' in config and (task != 'classification' or config['loss'] not in LOSSES):
        raise ValueError(f'loss applies to classification only and must be one of {sorted(LOSSES)}')
    def subset(key, allowed):
        values = config[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values) or any(
                value not in allowed for value in values):
            raise ValueError(f'{key} must be a nonempty unique subset of {list(allowed)}')
    if 'fhe_seeds' in config:
        subset('fhe_seeds', config['seeds'])
    if 'fhe_ablation_activations' in config:
        subset('fhe_ablation_activations', config['activations'])
    if 'fhe_weights' in config:
        subset('fhe_weights', WEIGHT_MODES)
    if 'fhe_repeats' in config and (type(config['fhe_repeats']) is not int or config['fhe_repeats'] < 1):
        raise ValueError('fhe_repeats must be a positive integer')
    if 'order_seed' in config and type(config['order_seed']) is not int:
        raise ValueError('order_seed must be an integer')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('download', 'plaintext', 'fhe', 'fhe-matrix', 'summary',
                                            'profile-encryption'))
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/uci-nn'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--datasets', nargs='+', choices=tuple(SOURCES), default=list(SOURCES))
    parser.add_argument('--scaling-mod-size', type=int, help='explicit encrypted-only precision retry')
    parser.add_argument('--first-mod-size', type=int, help='explicit encrypted-only precision retry')
    parser.add_argument('--slots', type=int, help='explicit encrypted-only packing-capacity retry')
    parser.add_argument('--ring-dim', type=int, help='explicit encrypted-only ring dimension')
    parser.add_argument('--depth', type=int, help='explicit encrypted-only multiplicative depth')
    parser.add_argument('--num-ciphertexts', type=int, default=20, help='number of ciphertexts for profile-encryption')
    parser.add_argument('--threads', type=int, help='OMP thread count override')
    parser.add_argument('--residency', choices=('full', 'windowed'), default='full')
    parser.add_argument('--window-batches', type=int, default=2)
    parser.add_argument('--seed', type=int, help='fhe: plaintext seed to run encrypted')
    parser.add_argument('--run', type=int, help='fhe: rerun index of the same seed')
    parser.add_argument('--activation', choices=tuple(ACTIVATIONS), help='fhe: overrides the selection')
    parser.add_argument('--weights', choices=WEIGHT_MODES, default='encrypted',
                        help='fhe: workers get only weight ciphertexts; encrypted sends the worker only weight ciphertexts')
    parser.add_argument('--workers', type=int, default=1,
                        help='fhe: GPU workers (one Ray GPU each); batches are split across them')
    parser.add_argument('--no-input-cache', dest='input_cache', action='store_false',
                        help='fhe: generate fresh keys and re-encrypt the inputs instead of reusing '
                             'cached ones (FHE_NN_KEY_CACHE, $FHE_DATA_DIR/nn-input-cache)')
    args = parser.parse_args()
    if args.command == 'download':
        download(args.data_dir, args.datasets)
        return
    if args.command == 'summary':
        summarize(args.output)
        return
    if args.command == 'profile-encryption':
        config = json.loads(args.config.read_text()) if args.config else None
        override = {key: value for key, value in (
            ('scaling_mod_size', args.scaling_mod_size), ('first_mod_size', args.first_mod_size),
            ('slots', args.slots), ('ring_dim', args.ring_dim), ('depth', args.depth)) if value is not None}
        profile_encryption(config, override, num_ciphertexts=args.num_ciphertexts,
                           output=args.output, threads=args.threads)
        return
    if args.config is None:
        parser.error('--config is required')
    config = json.loads(args.config.read_text())
    try:
        validate_config(config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == 'plaintext':
        plaintext(config, args.output)
        return
    names = ('scaling_mod_size', 'first_mod_size', 'slots', 'ring_dim', 'depth')
    override = {key: getattr(args, key) for key in names if getattr(args, key) is not None}
    if args.command == 'fhe-matrix':
        extra = [item for key, value in override.items() for item in ('--' + key.replace('_', '-'), str(value))]
        extra += ['--residency', args.residency, '--window-batches', str(args.window_batches)]
        extra += ['--workers', str(args.workers)]
        if not args.input_cache:
            extra.append('--no-input-cache')
        failures = fhe_matrix(config, args.output, extra)
        raise SystemExit(1 if failures else 0)
    encrypted(config, args.output, override, args.residency, args.window_batches,
              args.seed, args.run, args.activation, args.weights, args.input_cache, args.workers)


if __name__ == '__main__':
    main()
