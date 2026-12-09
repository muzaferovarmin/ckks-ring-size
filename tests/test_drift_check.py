"""The encrypted-run drift check compares gradients at the encrypted model's own parameters."""
import numpy as np

from heferl.neural_network import NetworkSpec, NeuralNetwork
from heferl.nn_benchmark import _RecordingAdam, gradient_limit, plaintext_gradient


def _problem():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = (X @ [.5, -.2, .1])[:, None]
    spec = NetworkSpec.from_dict({'input_dim': 3, 'layers': [
        {'units': 4, 'activation': 'poly_tanh3'}, {'units': 1}]})
    return spec, X, y


def test_gradient_probe_matches_a_training_step_and_leaves_parameters():
    spec, X, y = _problem()
    model = NeuralNetwork(spec, seed=7)
    parameters = model.parameter_vector().copy()
    loss, gradient = plaintext_gradient(spec, parameters, X, y)
    optimizer = _RecordingAdam(parameters.size, lr=.01)
    expected_loss = model.train(X, y, epochs=1, optimizer=optimizer)[0]
    assert loss == expected_loss
    np.testing.assert_array_equal(gradient, optimizer.last_gradient)


def test_adam_sign_flip_moves_parameters_but_not_the_gradient_check():
    # Regression for the ring-16384 aborts: a 1e-6 error on a near-zero gradient flips
    # Adam's first step, a 2*lr parameter error, yet the gradients agree within limit.
    spec, X, y = _problem()
    model = NeuralNetwork(spec, seed=7)
    parameters = model.parameter_vector().copy()
    _, gradient = plaintext_gradient(spec, parameters, X, y)
    noisy = gradient.copy()
    gradient[-1], noisy[-1] = 5e-7, -5e-7
    steps = []
    for g in (gradient, noisy):
        adam = _RecordingAdam(parameters.size, lr=.01)
        steps.append(np.asarray(adam.step(parameters, 0.0, g, 0.0)[0]))
    assert np.max(np.abs(steps[0] - steps[1])) > .005  # the old parameter check fails
    assert np.max(np.abs(noisy - gradient)) <= gradient_limit(1e-3, gradient)


def test_gradient_limit_scales_with_large_gradients_only():
    assert gradient_limit(1e-3, np.array([.1, -.2])) == 1e-3
    assert gradient_limit(1e-3, np.array([10., -40.])) == 4e-2
