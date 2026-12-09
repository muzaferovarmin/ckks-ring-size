"""Classification losses, data, benchmark selection and encrypted output resets."""
import gzip
import json
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from heferl.experiment_data import prepare_data
from heferl.metrics import classification_metrics, meets, quality_rule
from heferl.neural_network import (FHENeuralNetwork, LayerSpec, NetworkSpec, NeuralNetwork,
                                   encode_targets, loss_denominator, loss_terms)
from heferl.nn_benchmark import loss_for, plaintext, prediction_agreement, summarize, validate_config


def _loss(model, X, y):
    total, _ = loss_terms(model.spec.loss, model.predict(X), y, len(X))
    return total / loss_denominator(model.spec.loss, len(X), y.shape[1])


@pytest.mark.parametrize('loss, outputs, hidden', [
    ('softmax_xent', 3, ()), ('softmax_xent', 3, (LayerSpec(3, 'tanh'),)),
    ('sigmoid_xent', 1, ()), ('sigmoid_xent', 1, (LayerSpec(2, 'sigmoid'),))])
def test_cross_entropy_gradients_match_finite_differences(loss, outputs, hidden):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 4))
    labels = rng.integers(0, max(outputs, 2), size=12)
    y = encode_targets(labels, loss, max(outputs, 2))
    model = NeuralNetwork(NetworkSpec(4, hidden + (LayerSpec(outputs),), loss=loss), seed=5)
    original = model.parameter_vector()
    expected_loss = _loss(model, X, y)
    learning_rate = 1e-3
    reported = model.train(X, y, epochs=1, learning_rate=learning_rate)[0]
    analytic = (original - model.parameter_vector()) / learning_rate
    numeric = np.zeros_like(original)
    for index in range(len(original)):
        for sign in (1, -1):
            shifted = original.copy()
            shifted[index] += sign * 1e-6
            model.set_parameters(shifted)
            numeric[index] += sign * _loss(model, X, y) / 2e-6
    assert reported == pytest.approx(expected_loss)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6, rtol=1e-4)


def test_classification_specs_are_validated():
    with pytest.raises(ValueError, match='two output units'):
        NetworkSpec(2, (LayerSpec(1),), loss='softmax_xent')
    with pytest.raises(ValueError, match='exactly one'):
        NetworkSpec(2, (LayerSpec(2),), loss='sigmoid_xent')
    with pytest.raises(ValueError, match='only the mse loss'):
        NetworkSpec(2, (LayerSpec(2, 'poly_tanh3'), LayerSpec(3)), loss='softmax_xent')
    spec = NetworkSpec.from_dict({'input_dim': 2, 'loss': 'softmax_xent', 'layers': [{'units': 3}]})
    assert spec.loss == 'softmax_xent' and len(spec.layers) == 1


def test_stratified_split_keeps_class_balance_and_raw_labels():
    data = prepare_data(dict(kind='synthetic_classification', n_rows=300, n_classes=3, seed=2))
    assert data.task == 'classification' and data.n_classes == 3
    assert data.metadata['split_policy'] == 'stratified'
    assert 'target_mean' not in data.metadata
    for split in ('train', 'validation', 'test'):
        labels = getattr(data, 'y_' + split)
        assert labels.dtype.kind == 'i'
        fractions = np.bincount(labels, minlength=3) / len(labels)
        np.testing.assert_allclose(fractions, 1 / 3, atol=.04)
    assert not set(data.split_ids['train']) & set(data.split_ids['test'])


def _write_idx(path, values, magic):
    with gzip.open(path, 'wb') as handle:
        handle.write(struct.pack('>II', magic, len(values)))
        if magic == 2051:
            handle.write(struct.pack('>II', 28, 28))
        handle.write(np.asarray(values, dtype=np.uint8).tobytes())


def test_mnist_uses_official_test_rows_and_pooling(tmp_path):
    rng = np.random.default_rng(0)
    for prefix, count in (('train', 40), ('t10k', 20)):
        _write_idx(tmp_path / f'{prefix}-images-idx3-ubyte.gz', rng.integers(0, 256, (count, 28, 28)), 2051)
        _write_idx(tmp_path / f'{prefix}-labels-idx1-ubyte.gz', np.arange(count) % 10, 2049)
    data = prepare_data(dict(kind='mnist', path=str(tmp_path), downsample=2, validation_fraction=.25, seed=1))
    assert data.X_train.shape == (30, 196)
    assert len(data.X_validation) == 10 and len(data.X_test) == 20
    assert data.split_ids['test'].tolist() == list(range(40, 60))
    assert data.metadata['classes'] == list(range(10)) and data.metadata['split_policy'] == 'official'


def test_metrics_and_quality_rules():
    scores = np.array([[.8, .2], [.3, .7], [.6, .4]])
    result = classification_metrics([0, 1, 1], scores, 2, confusion=True)
    assert result['accuracy'] == pytest.approx(2 / 3)
    assert result['confusion_matrix'] == [[1, 0], [1, 1]]
    assert result['roc_auc'] == pytest.approx(1.0)
    assert quality_rule({'quality': {'metric': 'accuracy', 'target': .9}}, 'classification') == ('accuracy', .9, True)
    assert quality_rule({'quality_rmse': 8.}) == ('rmse', 8., False)
    with pytest.raises(ValueError):
        quality_rule({'quality_rmse': 8.}, 'classification')
    # Classification may omit the target: the metric then only ranks epochs.
    assert quality_rule({}, 'classification') == ('accuracy', None, True)
    assert quality_rule({'quality': {'metric': 'macro_f1'}}, 'classification') == ('macro_f1', None, True)
    assert not meets(1.0, ('accuracy', None, True))
    with pytest.raises(ValueError, match='target'):
        quality_rule({'quality': {'metric': 'rmse'}}, 'regression')


def test_prediction_agreement_compares_classes_per_row():
    data = prepare_data(dict(kind='synthetic_classification', n_rows=120, n_classes=3, seed=1))
    spec = NetworkSpec(data.X_train.shape[1], (LayerSpec(3),), loss='softmax_xent')
    model, same = NeuralNetwork(spec, seed=2), NeuralNetwork(spec, seed=2)
    assert prediction_agreement(data, 'validation', model, same) == 1.0
    other = NeuralNetwork(spec, seed=3)
    expected = np.mean(model.predict_class(data.X_validation) == other.predict_class(data.X_validation))
    assert prediction_agreement(data, 'validation', model, other) == expected


def _config(**overrides):
    config = dict(name='cls-check', dataset=dict(kind='synthetic_classification'), seeds=[7],
                  hidden_layers=[], initialization_scale=.5, learning_rate=.05, max_epochs=5, patience=5,
                  activations=['linear'])
    config.update(overrides)
    return config


def test_zero_hidden_layers_only_for_classification():
    validate_config(_config())
    validate_config(_config(hidden_layers=[4, 4], activations=['tanh']))
    regression = _config(dataset=dict(kind='synthetic'), quality=dict(metric='rmse', target=1.))
    with pytest.raises(ValueError, match='only for classification'):
        validate_config(regression)
    assert loss_for(_config(), 'poly_tanh3') == 'softmax_xent'  # no hidden layer, nothing polynomial
    assert loss_for(_config(hidden_layers=[3]), 'poly_tanh3') == 'mse'
    assert loss_for(_config(hidden_layers=[3]), 'tanh') == 'softmax_xent'


def test_plaintext_classification_selects_by_accuracy_and_summarizes(tmp_path):
    data = prepare_data(dict(kind='synthetic_classification', n_rows=240, n_classes=3, seed=4))
    config = _config(hidden_layers=[4], activations=['tanh', 'poly_tanh3'])
    with patch('heferl.nn_benchmark.prepare_data', return_value=data), patch(
            'heferl.nn_benchmark.environment', return_value={}):
        selection = plaintext(config, tmp_path)
        linear = plaintext(_config(name='cls-linear'), tmp_path)
    assert selection['activation'] == 'poly_tanh3' and selection['metric'] == 'accuracy'
    assert linear['activation'] == 'linear'
    poly = json.loads((tmp_path / 'cls-check' / 'poly_tanh3-seed-7.json').read_text())
    exact = json.loads((tmp_path / 'cls-check' / 'tanh-seed-7.json').read_text())
    assert (poly['loss'], exact['loss']) == ('mse', 'softmax_xent')
    assert poly['test']['log_loss'] is None and exact['test']['log_loss'] is not None
    assert len(exact['test']['confusion_matrix']) == 3
    assert exact['baseline']['test']['logistic']['accuracy'] > exact['baseline']['test']['majority']['accuracy']
    assert exact['quality'] == dict(metric='accuracy', target=None, greater_is_better=True)
    assert exact['first_quality_hit'] is None
    summarize(tmp_path)
    rows = {(r['dataset'], r['method']): r for r in json.loads((tmp_path / 'summary.json').read_text())}
    row = rows['cls-check', 'tanh']
    assert (row['task'], row['metric'], row['test_rmse_mean']) == ('classification', 'accuracy', None)
    assert row['test_metric_mean'] == exact['test']['accuracy']


def _crypto():
    return SimpleNamespace(chunk_size=4, ring_dim=8192, compute_depth_per_round=4,
                           depth_buffer=0, scaling_mod_size=25)


def test_fhe_softmax_training_matches_plaintext_trajectory():
    spec = NetworkSpec(2, (LayerSpec(3, 'tanh'), LayerSpec(3)), loss='softmax_xent')
    model = FHENeuralNetwork.create(spec, _crypto(), seed=1)
    plain = NeuralNetwork(spec, seed=1)
    X = np.array([[-.5, .2], [.1, -.4], [.6, .3], [-.2, .5], [.3, .1]])
    y = encode_targets([0, 1, 2, 1, 0], 'softmax_xent', 3)
    losses = model.train(X, y, epochs=2, learning_rate=.1, batch_size=3)
    expected = plain.train(X, y, epochs=2, learning_rate=.1)
    np.testing.assert_allclose(losses, expected, atol=1e-4)
    np.testing.assert_allclose(model.parameter_vector(), plain.parameter_vector(), atol=1e-4)


@pytest.mark.parametrize('loss, units', [('softmax_xent', 3), ('sigmoid_xent', 1), ('mse', 2)])
def test_python_trusted_output_reset_applies_loss(loss, units):
    from heferl.fhe_profile import PipelineProfiler
    from heferl.storage import deserialize_ciphertext_vector_bytes, serialize_ciphertext_vector_bytes
    from heferl.trusted_reset import PythonTrustedReset, output_operation
    spec = NetworkSpec(2, (LayerSpec(units),), loss=loss)
    reset = FHENeuralNetwork.create(spec, _crypto(), seed=0).trusted_reset
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(4, units))
    targets = (encode_targets([0, 1, 2, 1], loss, 3) if loss == 'softmax_xent' else
               encode_targets([0, 1, 1, 0], loss, 2) if loss == 'sigmoid_xent' else rng.normal(size=(4, units)))
    total = 10
    denominator = loss_denominator(loss, total, units)
    encrypted = serialize_ciphertext_vector_bytes([reset.encrypt_vector(column) for column in logits.T])
    service = PythonTrustedReset(reset, PipelineProfiler(False))
    response = service.submit(output_operation(loss), encrypted, 4, targets.T, denominator).result()
    expected_loss, expected_delta = loss_terms(loss, logits, targets, total)
    delta = np.column_stack([reset._decrypt(ct, 4) for ct in deserialize_ciphertext_vector_bytes(response['values'])])
    assert response['loss'] == pytest.approx(expected_loss, abs=1e-4)  # CKKS noise on a loss of ~16 reaches 2e-5
    np.testing.assert_allclose(delta, expected_delta, atol=1e-5)
