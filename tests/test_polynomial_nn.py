"""Polynomial protocol checks including real CKKS and partial batches."""
from unittest.mock import patch

import numpy as np
import pytest

from heferl.fhe_common import Config
from heferl.neural_network import (ACTIVATIONS, FHENeuralNetwork, LayerSpec,
                                  NetworkSpec, NeuralNetwork)


@pytest.mark.parametrize('activation', ['poly_tanh3', 'poly_tanh5', 'taylor_tanh3'])
def test_polynomial_derivative_and_training_gradient(activation):
    function, derivative = ACTIVATIONS[activation]
    x = np.linspace(-2, 2, 101)
    np.testing.assert_allclose((function(x + 1e-5) - function(x - 1e-5)) / 2e-5,
                               derivative(x), atol=1e-8)
    X = np.array([[-.3, .2], [.1, -.4], [.5, .3]])
    y = np.array([[.2], [-.1], [.3]])
    model = NeuralNetwork(NetworkSpec(2, (LayerSpec(2, activation), LayerSpec(1))), seed=7)
    origin = model.parameter_vector()
    numeric = []
    for index in range(len(origin)):
        values = origin.copy()
        values[index] += 1e-5
        model.set_parameters(values)
        plus = np.mean((model.predict(X) - y) ** 2)
        values[index] -= 2e-5
        model.set_parameters(values)
        minus = np.mean((model.predict(X) - y) ** 2)
        numeric.append((plus - minus) / 2e-5)
    model.set_parameters(origin)
    model.train(X, y, epochs=1, learning_rate=.01)
    np.testing.assert_allclose((origin - model.parameter_vector()) / .01, numeric, atol=1e-8)


@pytest.mark.parametrize('activation', ['poly_tanh3', 'poly_tanh5'])
def test_ckks_polynomial_epochs_without_trusted_resets(activation):
    spec = NetworkSpec(2, (LayerSpec(2, activation), LayerSpec(2)))
    cfg = Config(chunk_size=4, nn_weight_block=0, ring_dim=32768, compute_depth_per_round=12,
                 scaling_mod_size=40, first_mod_size=50)
    model = FHENeuralNetwork.create(spec, cfg, seed=7)
    plain = NeuralNetwork(spec, seed=7)
    # Nonzero biases make padded predictions nonzero, testing the encrypted mask.
    model.biases[0][:] = plain.biases[0][:] = .2
    model.biases[1][:] = plain.biases[1][:] = .3
    X = np.array([[-.3, .2], [.1, -.4], [.5, .3], [-.2, .4], [.1, .2]])
    y = np.array([[.2, -.1], [-.1, .2], [.3, .4], [.1, -.3], [.2, .1]])
    with patch.object(model.trusted_reset, 'activate', side_effect=AssertionError('trusted activation')), \
         patch.object(model.trusted_reset, 'reset_delta', side_effect=AssertionError('trusted delta')):
        losses = model.train(X, y, epochs=2, batch_size=3)
        expected = plain.train(X, y, epochs=2)
        np.testing.assert_allclose(losses, expected, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(model.parameter_vector(), plain.parameter_vector(), atol=2e-5)
        np.testing.assert_allclose(model.predict(X), plain.predict(X), atol=2e-5)
    assert model.trusted_reset.reset_count == 0


def test_reject_insufficient_depth_and_mixed_trust_modes():
    spec = NetworkSpec(2, (LayerSpec(4, 'poly_tanh3'), LayerSpec(1)))
    with pytest.raises(ValueError, match='FHE_COMPUTE_DEPTH'):
        FHENeuralNetwork.create(spec, Config(nn_weight_block=0))
    with pytest.raises(ValueError, match='throughout'):
        NetworkSpec(2, (LayerSpec(4, 'poly_tanh3'), LayerSpec(2, 'tanh'), LayerSpec(1)))
    with pytest.raises(ValueError, match='FHE_COMPUTE_DEPTH >= 11'):
        FHENeuralNetwork.create(spec, Config(nn_weight_block=0, compute_depth_per_round=10, nn_pack_gradients=True))


def test_json_initialization_scale_is_explicit_and_reproducible():
    config = {'input_dim': 2, 'layers': [{'units': 4, 'activation': 'poly_tanh3'}, {'units': 1}]}
    original = NeuralNetwork(NetworkSpec.from_dict(config), seed=7)
    config['initialization_scale'] = .25
    scaled = NeuralNetwork(NetworkSpec.from_dict(config), seed=7)
    np.testing.assert_array_equal(scaled.parameter_vector(), original.parameter_vector() * .25)
    for invalid in (0, -1, float('nan'), float('inf')):
        config['initialization_scale'] = invalid
        with pytest.raises(ValueError, match='initialization_scale'):
            NetworkSpec.from_dict(config)


@pytest.mark.parametrize('hidden', [(2,), (3, 2)])
def test_ckks_encrypted_weights_match_plaintext_trajectory(hidden):
    """Workers see only ciphertext weights; deeper layers mix fresh weights with lower-level inputs."""
    spec = NetworkSpec(2, tuple(LayerSpec(units, 'poly_tanh3') for units in hidden) + (LayerSpec(1),), .5)
    # Two hidden layers need depth 16, which fits ring 32768 only with smaller moduli.
    # Block packing (on by default) costs one more level than polynomial_depth.
    cfg = Config(chunk_size=4, nn_weight_block=0, nn_pack_block=0, ring_dim=32768, compute_depth_per_round=spec.polynomial_depth,
                 scaling_mod_size=35, first_mod_size=45)
    model = FHENeuralNetwork.create(spec, cfg, seed=7)
    model.encrypted_weights = True
    plain = NeuralNetwork(spec, seed=7)
    X = np.array([[-.3, .2], [.1, -.4], [.5, .3], [-.2, .4], [.1, .2]])
    y = np.array([[.2], [-.1], [.3], [.1], [.2]])
    batch = model.worker.polynomial_batch

    def ciphertext_only(inputs, targets, spec, weights, biases, *args, **kwargs):
        values = [v for layer in weights for row in layer for v in row] + [v for b in biases for v in b]
        assert not any(isinstance(v, (int, float, np.number, np.ndarray)) for v in values)
        return batch(inputs, targets, spec, weights, biases, *args, **kwargs)
    with patch.object(model.worker, 'polynomial_batch', side_effect=ciphertext_only) as worker:
        losses = model.train(X, y, epochs=2, batch_size=3)
    assert worker.call_count == 4
    np.testing.assert_allclose(losses, plain.train(X, y, epochs=2), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(model.parameter_vector(), plain.parameter_vector(), atol=2e-5)


def test_encrypted_weights_reject_exact_activations():
    spec = NetworkSpec(2, (LayerSpec(2, 'tanh'), LayerSpec(1)))
    model = FHENeuralNetwork.create(spec, Config(chunk_size=4), seed=7)
    model.encrypted_weights = True
    with pytest.raises(ValueError, match='polynomial'):
        model.train(np.array([[.1, .2]]), np.array([[.3]]), epochs=1)
