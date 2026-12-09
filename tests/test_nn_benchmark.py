"""Benchmark split/selection rules must never learn from test labels."""
import json

import numpy as np
import pandas as pd
from unittest.mock import patch

from heferl.experiment_data import prepare_data
from heferl.nn_benchmark import network, plaintext, summarize


def test_two_layer_cubic_benchmark_has_expected_depth():
    spec = network({'hidden_units': 8, 'hidden_layers': [8, 8],
                    'initialization_scale': .125}, 90, 'poly_tanh3')
    assert [(layer.units, layer.activation) for layer in spec.layers] == [
        (8, 'poly_tanh3'), (8, 'poly_tanh3'), (1, 'linear')]
    assert spec.polynomial_depth + 1 == 17  # Packed-gradient depth guard.


def test_explicit_split_and_fixed_clip_preserve_training_statistics(tmp_path):
    path = tmp_path / 'data.csv'
    pd.DataFrame({'x': np.r_[np.arange(18), 1000., 2000.], 'y': np.arange(20)}).to_csv(path, index=False)
    data = prepare_data(dict(kind='csv', path=str(path), target='y', split='chronological',
                             train_fraction=.7, validation_fraction=.2, feature_clip=2.))
    assert [len(data.X_train), len(data.X_validation), len(data.X_test)] == [14, 4, 2]
    assert data.metadata['raw_mean'] == [6.5]
    assert np.max(data.X_test) == 2


def test_benchmark_selection_and_time_to_quality_ignore_test_labels(tmp_path):
    data = prepare_data(dict(kind='synthetic', n_rows=30, n_features=2, seed=4))
    config = dict(name='synthetic-check', dataset={}, seeds=[7], hidden_units=2,
        initialization_scale=.125, learning_rate=.01, max_epochs=3, patience=3,
        quality_rmse=100., activations=['tanh', 'poly_tanh3', 'poly_tanh5'])
    with patch('heferl.nn_benchmark.prepare_data', return_value=data), patch(
            'heferl.nn_benchmark.environment', return_value={}):
        a = plaintext(config, tmp_path / 'a')
        data.y_test += 1000
        b = plaintext(config, tmp_path / 'b')
    assert a == b
    for activation in config['activations']:
        name = f'synthetic-check/{activation}-seed-7.json'
        first = json.loads((tmp_path / 'a' / name).read_text())
        second = json.loads((tmp_path / 'b' / name).read_text())
        assert first['best_model'] == second['best_model']
        assert first['best_epoch'] == second['best_epoch']
        assert first['first_quality_hit']['epoch'] == second['first_quality_hit']['epoch'] == 1
        assert first['test'] != second['test']
        assert all('test' not in row for row in first['history'])


def test_summary_preserves_encrypted_failure(tmp_path):
    root = tmp_path / 'concrete'
    root.mkdir()
    (root / 'fhe-failed.json').write_text(json.dumps({'status': 'failed', 'error': 'depth'}))
    (root / 'fhe-failed-retry.json').write_text(json.dumps({'status': 'failed', 'error': 'memory'}))
    summarize(tmp_path)
    rows = json.loads((tmp_path / 'summary.json').read_text())
    assert len(rows) == 1
    assert rows[0]['method'] == 'fhe-failed'
    assert rows[0]['failures'] == rows[0]['runs'] == 2
    assert rows[0]['test_rmse_mean'] is None


def test_interrupted_plaintext_result_is_preserved_and_resumed(tmp_path):
    root = tmp_path / 'resume-check'
    root.mkdir()
    broken = root / 'poly_tanh3-seed-7.json'
    broken.write_text('')
    data = prepare_data(dict(kind='synthetic', n_rows=20, n_features=2, seed=1))
    config = dict(name='resume-check', dataset={}, seeds=[7], hidden_units=2,
        initialization_scale=.125, learning_rate=.01, max_epochs=1, patience=1,
        quality_rmse=100., activations=['poly_tanh3'])
    with patch('heferl.nn_benchmark.prepare_data', return_value=data), patch(
            'heferl.nn_benchmark.environment', return_value={}):
        plaintext(config, tmp_path)
    assert json.loads(broken.read_text())['status'] == 'completed'
    preserved = list(root.glob('poly_tanh3-seed-7.incomplete-*.json'))
    assert len(preserved) == 1 and preserved[0].read_text() == ''


TIER0 = dict(name='tiny', dataset=dict(kind='synthetic', n_rows=40, n_features=2, seed=4), seeds=[7, 11],
             hidden_units=2, initialization_scale=.125, learning_rate=.01, max_epochs=2, patience=2,
             quality_rmse=100., activations=['tanh', 'poly_tanh3'], fhe_seeds=[7, 11], fhe_repeats=2,
             fhe_weights=['encrypted'], fhe_ablation_activations=['tanh'],
             crypto=dict(ring_dim=32768, slots=8, depth=12, scaling_mod_size=40, first_mod_size=50))


def test_tier0_config_validation():
    from heferl.nn_benchmark import validate_config
    import pytest
    validate_config(TIER0)
    for bad in (dict(fhe_seeds=[5]), dict(fhe_repeats=0), dict(fhe_ablation_activations=['relu']),
                dict(fhe_weights=['hidden']), dict(fhe_weights=['plaintext'])):
        with pytest.raises(ValueError):
            validate_config(dict(TIER0, **bad))


def test_fhe_schedule_is_deterministic_and_covers_every_mode():
    from heferl.nn_benchmark import fhe_schedule
    selection = dict(activation='poly_tanh3', encrypted_seed=7)
    runs = fhe_schedule(TIER0, selection)
    assert runs == fhe_schedule(TIER0, selection) != fhe_schedule(dict(TIER0, order_seed=1), selection)
    assert len(runs) == 2 * 2 + 2
    assert sum(r['activation'] == 'tanh' for r in runs) == 2
    assert all(r['weights'] == 'encrypted' for r in runs if r['activation'] == 'tanh')
    legacy = fhe_schedule(dict(seeds=[7]), selection)
    assert legacy == [dict(activation='poly_tanh3', seed=7, run=0, weights='encrypted')]


def test_fhe_matrix_runs_missing_entries_once(tmp_path):
    from heferl.nn_benchmark import fhe_matrix, fhe_stem
    root = tmp_path / 'tiny'
    root.mkdir()
    (root / 'selection.json').write_text(json.dumps(dict(config=TIER0, activation='poly_tanh3', encrypted_seed=7)))
    (root / 'fhe-poly_tanh3-encw-s7-r0.json').write_text('{}')
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        value = dict(zip(command[4::2], command[5::2]))
        stem = fhe_stem(value['--activation'], value['--seed'], value['--run'], value['--weights'])
        (root / f'{stem}.json').write_text('{}')
        return type('Done', (), {'returncode': 1 if stem == 'fhe-tanh-encw-s11-r0' else 0})()
    with patch('heferl.nn_benchmark.subprocess.run', side_effect=fake_run):
        failures = fhe_matrix(TIER0, tmp_path, ['--depth', '12'])
        assert len(commands) == 5 and all(c[-2:] == ['--depth', '12'] for c in commands)
        assert failures == [dict(activation='tanh', seed=11, run=0, weights='encrypted')]
        assert fhe_matrix(TIER0, tmp_path) == [] and len(commands) == 5
    assert (root / 'matrix-config.json').exists()


def test_encrypted_run_names_files_per_seed_run_and_records_tier0_fields(tmp_path):
    from heferl.nn_benchmark import encrypted, _RecordingAdam, model_for, targets
    from heferl.neural_network import NeuralNetwork
    config = dict(TIER0, seeds=[7], fhe_seeds=[7], activations=['poly_tanh3'], fhe_ablation_activations=['poly_tanh3'])
    data = prepare_data(dict(config['dataset'], seed=7))
    with patch('heferl.nn_benchmark.prepare_data', return_value=data), patch(
            'heferl.nn_benchmark.environment', return_value={}):
        plaintext(config, tmp_path)
    def fake_training(model, X, y, cfg, batch_size, progress, epoch_callback, gradient_callback):
        twin = NeuralNetwork(model.spec, seed=7)
        optimizer = _RecordingAdam(twin.parameter_vector().size, lr=cfg.nn_learning_rate)
        model.profiler.add('nn_encrypt_input', .5)
        losses = []
        for epoch in range(cfg.nn_epochs):
            losses += twin.train(X, y, epochs=1, optimizer=optimizer)
            gradient_callback([(optimizer.last_gradient, np.zeros(0))])
            model.set_parameters(twin.parameter_vector())
            model.profiler.add('nn_weight_upload', .1, bytes=1000)
            model.profiler.add('nn_epoch', 2., epoch=epoch + 1)
            epoch_callback(model, epoch + 1, losses[-1])
        return losses
    with patch('heferl.nn_benchmark.prepare_data', return_value=data), patch(
            'heferl.nn_benchmark.environment', return_value={}), patch(
            'heferl.fhe_server._run_resident_neural_network', side_effect=fake_training), patch(
            'ray.is_initialized', return_value=True):
        encrypted(config, tmp_path, seed=7, run=1, weights='encrypted')
        encrypted(config, tmp_path, seed=7, run=0)
        import pytest
        with pytest.raises(FileExistsError):
            encrypted(config, tmp_path, seed=7, run=0)
    root = tmp_path / 'tiny'
    result = json.loads((root / 'fhe-poly_tanh3-encw-s7-r1.json').read_text())
    assert (root / 'fhe-poly_tanh3-encw-s7-r1.profile.json').exists()
    assert (root / 'fhe-poly_tanh3-encw-s7-r1.progress.json').exists()
    assert not (root / 'fhe.json').exists()
    assert (result['seed'], result['repeat'], result['weights']) == (7, 1, 'encrypted')
    assert result['privacy']['worker_observes_weights'] is False
    assert result['input_encryption_seconds'] == .5 and result['weight_bytes_per_epoch'] == 1000
    assert result['e2e_seconds'] >= result['crypto_setup_seconds'] + .5 + 2 * len(result['history'])
    again = json.loads((root / 'fhe-poly_tanh3-encw-s7-r0.json').read_text())
    assert again['privacy']['worker_observes_weights'] is False
    assert json.loads((root / 'poly_tanh3-seed-7.json').read_text())['privacy']['encrypted_data'] is False
