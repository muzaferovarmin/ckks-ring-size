import unittest

import numpy as np
from types import SimpleNamespace

from heferl.neural_network import LayerSpec, NetworkSpec, NeuralNetwork, FHENeuralNetwork


class NeuralNetworkTests(unittest.TestCase):
    def test_spec_parses_simple_network(self):
        spec = NetworkSpec.from_dict({"input_dim": 2, "layers": [
            {"units": 3, "activation": "tanh"}, {"units": 1}]})
        self.assertEqual(spec.layers[-1].activation, "linear")

    def test_training_fits_a_small_linear_problem_through_protocol(self):
        X = np.linspace(-1, 1, 30).reshape(-1, 1)
        y = 2 * X[:, 0] - 0.5
        model = NeuralNetwork(NetworkSpec(1, (LayerSpec(1),)), seed=2)
        losses = model.train(X, y, epochs=250, learning_rate=0.08)
        np.testing.assert_allclose(model.predict(X).ravel(), y, atol=1e-4)
        self.assertLess(losses[-1], losses[0])
        self.assertEqual(model.trusted_reset.reset_count, 251)

    def test_invalid_output_activation_is_rejected(self):
        with self.assertRaises(ValueError):
            NetworkSpec(1, (LayerSpec(1, "relu"),))

    def test_fhe_prototype_executes_packed_forward_and_training(self):
        cfg = SimpleNamespace(chunk_size=4, ring_dim=8192,
                              compute_depth_per_round=4, depth_buffer=0,
                              scaling_mod_size=25)
        model = FHENeuralNetwork.create(
            NetworkSpec(1, (LayerSpec(2, "tanh"), LayerSpec(1))), cfg, seed=0)
        X = np.array([[-1.], [-.25], [.25], [1.]])
        y = .5 * X[:, 0]
        losses = model.train(X, y, epochs=2, learning_rate=.01)
        self.assertEqual(model.predict(X).shape, (4, 1))
        self.assertLess(losses[-1], losses[0])

    def test_fhe_scheduler_reuses_multiple_packed_batches(self):
        cfg = SimpleNamespace(chunk_size=4, ring_dim=8192,
                              compute_depth_per_round=4, depth_buffer=0,
                              scaling_mod_size=25)
        model = FHENeuralNetwork.create(
            NetworkSpec(1, (LayerSpec(1),)), cfg, seed=0)
        X = np.linspace(-1, 1, 5).reshape(-1, 1)
        y = X[:, 0]
        packed = model.pack_dataset(X, y)
        self.assertEqual(len(packed.batches), 2)
        losses = model.train_packed(packed, epochs=2, learning_rate=.01)
        self.assertEqual(model.predict(X).shape, (5, 1))
        self.assertTrue(np.isfinite(losses).all())


if __name__ == "__main__":
    unittest.main()
