"""Numerical and archive lifecycle checks for the optimized NN protocol."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from heferl.fhe_common import Config
from heferl.fhe_nn_worker import FHENeuralWorker
from heferl.fhe_server import make_nn_optimizer, run_distributed_neural_network, setup_crypto_context
from heferl.neural_network import NetworkSpec, LayerSpec, NeuralNetwork, FHENeuralNetwork
from heferl.storage import (load_ciphertext_vector, serialize_ciphertext_vector_bytes,
                            deserialize_ciphertext_vector_bytes)


class InlineActor:
    """Run actual worker/storage math synchronously; Ray transport is tested separately."""
    def __init__(self, *args):
        worker = FHENeuralWorker.__ray_metadata__.modified_class(*args)
        self.affine = SimpleNamespace(remote=worker.affine)
        self.backward = SimpleNamespace(remote=worker.backward)


class NNOptimizationTests(unittest.TestCase):
    X = np.array([[-.8, .2], [-.1, .5], [.3, -.4], [.9, .7], [.2, -.3]])
    y = np.array([[-.3, .1], [.2, -.2], [.5, .4], [-.1, .3], [.2, .1]])
    spec = NetworkSpec(2, (LayerSpec(3, 'tanh'), LayerSpec(2)))

    def test_resident_multibatch_epochs_match_plaintext(self):
        self.check_resident_epochs('windowed')

    def test_full_resident_epochs_match_plaintext(self):
        self.check_resident_epochs('full')

    def test_polynomial_resident_epochs_match_plaintext(self):
        for residency in ('windowed', 'full'):
            with self.subTest(residency=residency):
                self.check_resident_epochs(residency, polynomial=True)

    def test_packed_polynomial_resident_epochs_match_plaintext(self):
        self.check_resident_epochs('full', polynomial=True, packed=True)

    def test_encrypted_weight_resident_epochs_match_plaintext(self):
        self.check_resident_epochs('full', polynomial=True, packed=True)

    def test_block_packed_reduce_and_weights_match_plaintext(self):
        # chunk_size 4 with block 2: two values per ciphertext, odd counts leave a partial one.
        for pack_block, weight_block in ((1, 0), (2, 0), (2, 2), (4, 1)):
            with self.subTest(pack_block=pack_block, weight_block=weight_block):
                self.check_resident_epochs('full', polynomial=True,
                                           pack_block=pack_block, weight_block=weight_block)

    def check_resident_epochs(self, residency, polynomial=False, packed=False,
                              pack_block=0, weight_block=0):
        from heferl.fhe_server import _run_resident_neural_network
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            'FHE_STORAGE_BACKEND': 'local', 'FHE_DATA_DIR': root,
        }):
            cfg = Config(chunk_size=4, num_workers=1, nn_epochs=2,
                         nn_persistent_session=False, optimizer='gd',
                         nn_dataset_residency=residency, nn_pack_gradients=packed,
                         nn_pack_block=pack_block,
                         nn_weight_block=weight_block)
            spec = self.spec
            if polynomial:
                spec = NetworkSpec(2, (LayerSpec(3, 'poly_tanh3'), LayerSpec(2)), .25)
                cfg.compute_depth_per_round, cfg.ring_dim = 12, 32768
            model = FHENeuralNetwork.create(spec, cfg, seed=12)
            plain = NeuralNetwork(spec, seed=12)
            cc = model.worker.cc
            tensors = {}
            totals = {}
            loads = []
            loss_totals = []

            loaded_weights = []

            from heferl.neural_network import nest_parameters

            def load_weights(payloads, block, count, spec_config):
                values = deserialize_ciphertext_vector_bytes(payloads)
                if weight_block:
                    self.assertEqual((block, len(values)), (weight_block, -(-count // (4 // block))))
                    values = model.worker.expand_weights(values, model.slots, block, count)
                loaded_weights.append(nest_parameters(spec, values))

            def polynomial_batch(window, spec_config, samples, total_samples):
                weights, biases = loaded_weights[-1]  # ciphertexts only: the call carries no weight
                def accumulate(layer, inputs, delta):
                    packed = [cc.EvalMult(v, x) for x in inputs for v in delta] + delta
                    totals[layer] = packed if layer not in totals else [
                        cc.EvalAdd(a, b) for a, b in zip(totals[layer], packed)]
                values = tensors[window, None]
                loss, _ = model.worker.polynomial_batch(values[:spec.input_dim],
                    values[spec.input_dim:], spec, weights, biases, samples, total_samples,
                    model.slots, accumulate=accumulate)
                loss_totals.append(loss)
                return {}

            def finish_loss():
                from heferl.neural_network import sum_ciphertexts
                value = cc.EvalSum(sum_ciphertexts(cc, loss_totals), model.slots)
                loss_totals.clear()
                return serialize_ciphertext_vector_bytes([value])[0]

            def finish_packed_layer(layer):
                if pack_block:
                    return serialize_ciphertext_vector_bytes(
                        model.worker.pack_blocks(totals.pop(layer), model.slots, pack_block))
                values = [cc.EvalSum(v, model.slots) for v in totals.pop(layer)]
                return serialize_ciphertext_vector_bytes(model.worker.pack_scalars(values, model.slots))

            def load(window, key, units):
                from heferl.storage import get_fs
                if (window, None) not in tensors:
                    tensors[window, None] = load_ciphertext_vector(get_fs(), cfg.bucket, key, units)
                    loads.append(window)

            def affine(window, input_id, output_id, layer):
                weights, biases = loaded_weights[-1]
                values = model.worker.affine(tensors[window, input_id], weights[layer], biases[layer])
                tensors[window, output_id] = values
                return {'values': serialize_ciphertext_vector_bytes(values)}

            def upload(window, tensor, values):
                tensors[window, tensor] = deserialize_ciphertext_vector_bytes(values)

            def backward(window, input_id, delta_id, output_id, layer):
                weights = loaded_weights[-1][0][layer]
                delta = tensors[window, delta_id]
                packed = [cc.EvalMult(v, x) for x in tensors[window, input_id] for v in delta] + delta
                totals[layer] = packed if layer not in totals else [cc.EvalAdd(a, b) for a, b in zip(totals[layer], packed)]
                previous = model.worker.propagate(delta, weights) if output_id is not None else []
                return {'values': [],
                        'previous': serialize_ciphertext_vector_bytes(previous)}

            def release(window):
                for key in list(tensors):
                    if key[0] == window:
                        del tensors[key]

            class Ref:
                def __init__(self, value):
                    self.value = value

            def remote(fn):
                return lambda *args: Ref(fn(*args))

            actor = SimpleNamespace(**{name: SimpleNamespace(remote=remote(fn)) for name, fn in {
                'load_resident_window': load, 'resident_affine': affine,
                'resident_import': upload, 'resident_backward': backward,
                'release_resident_window': release,
                'begin_epoch': totals.clear,
                'finish_layer': lambda layer: serialize_ciphertext_vector_bytes([
                    cc.EvalSum(v, model.slots) for v in totals.pop(layer)]),
                'profile': lambda: [],
                'resident_polynomial_batch': polynomial_batch,
                'finish_loss': finish_loss,
                'finish_layer_packed': finish_packed_layer,
                'load_weights': load_weights,
            }.items()})
            cfg.worker_backend = 'fideslib'
            with patch('heferl.fhe_server.ray') as ray_mock, patch(
                'heferl.fhe_server.gpu_actor') as actors:
                ray_mock.is_initialized.return_value = True
                ray_mock.get.side_effect = lambda value: ([v.value for v in value] if isinstance(value, list) else value.value)
                ray_mock.wait.side_effect = lambda values, **kwargs: (values[:1], values[1:])
                ray_mock.put.side_effect = lambda value: value
                actors.return_value.remote.return_value = actor
                losses = _run_resident_neural_network(model, self.X, self.y, cfg, 3, lambda *a: None)
            self.assertEqual(len(loaded_weights), 2)
            if polynomial:
                self.assertEqual(model.trusted_reset.reset_count, 0)
            plain_losses = plain.train(self.X, self.y, epochs=2,
                                      optimizer=make_nn_optimizer(cfg, plain))
            np.testing.assert_allclose(model.parameter_vector(), plain.parameter_vector(), atol=3e-4)
            np.testing.assert_allclose(losses, plain_losses, atol=3e-4)
            self.assertFalse(tensors)
            self.assertEqual(len(loads), 2 if residency == 'full' else 4)

    def test_h8_server_rejects_multioutput_before_loading_data(self):
        with tempfile.TemporaryDirectory() as root:
            config_path = Path(root) / 'network.json'
            config_path.write_text(json.dumps({
                'input_dim': 2,
                'layers': [{'units': 2}],
            }))
            cfg = Config(nn_config=str(config_path))
            with patch('heferl.fhe_server.load_data') as load_data:
                with self.assertRaisesRegex(ValueError, 'requires one output unit'):
                    from heferl.fhe_server import run_neural_network_pipeline
                    run_neural_network_pipeline(cfg)
                load_data.assert_not_called()

    def test_multioutput_gradient_matches_finite_differences(self):
        for activation in ('tanh', 'sigmoid', 'relu'):
            model = NeuralNetwork(NetworkSpec(2, (LayerSpec(3, activation), LayerSpec(2))), seed=12)
            initial = model.parameter_vector()
            numerical = np.zeros_like(initial)
            for index in range(len(initial)):
                plus, minus = initial.copy(), initial.copy()
                plus[index] += 1e-6
                minus[index] -= 1e-6
                model.set_parameters(plus)
                upper = np.mean((model.predict(self.X) - self.y) ** 2)
                model.set_parameters(minus)
                lower = np.mean((model.predict(self.X) - self.y) ** 2)
                numerical[index] = (upper - lower) / 2e-6
            model.set_parameters(initial)
            model.train(self.X, self.y, epochs=1, learning_rate=.01)
            np.testing.assert_allclose((initial - model.parameter_vector()) / .01, numerical, atol=1e-8)

    def test_packed_and_distributed_match_all_optimizers(self):
        for name in ('gd', 'adam', 'momentum', 'nesterov', 'adagrad', 'rmsprop'):
            with self.subTest(optimizer=name), tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
                'FHE_STORAGE_BACKEND': 'local', 'FHE_DATA_DIR': root,
            }):
                cfg = Config(chunk_size=4, num_workers=2, nn_epochs=2, optimizer=name,
                             nn_learning_rate=.01)
                plain = NeuralNetwork(self.spec, seed=12)
                local = FHENeuralNetwork.create(self.spec, cfg, seed=12)
                distributed = FHENeuralNetwork.create(self.spec, cfg, seed=12)
                plain.train(self.X, self.y, epochs=2, optimizer=make_nn_optimizer(cfg, plain))
                local.train(self.X, self.y, epochs=2, batch_size=3,
                            optimizer=make_nn_optimizer(cfg, local))
                with patch('heferl.fhe_server.ray') as ray_mock, patch(
                    'heferl.fhe_server.FHENeuralWorker') as actors, patch(
                    'heferl.fhe_nn_worker.load_bundle_from_bucket', return_value=(
                        distributed.worker.cc, distributed.trusted_reset.public_key)):
                    # OpenFHE forbids loading the same evaluation keys twice in
                    # one process. Real Ray actors each have their own process.
                    ray_mock.is_initialized.return_value = True
                    ray_mock.get.side_effect = lambda values: values
                    actors.remote.side_effect = InlineActor
                    with patch.object(distributed.trusted_reset, 'decrypt_scalar',
                                      wraps=distributed.trusted_reset.decrypt_scalar) as decrypt:
                        run_distributed_neural_network(distributed, self.X, self.y, cfg, 3, lambda *a: None)
                        self.assertEqual(decrypt.call_count, 2 * plain.parameter_vector().size)
                for actual in (local, distributed):
                    np.testing.assert_allclose(actual.parameter_vector(), plain.parameter_vector(), atol=3e-4)
                    # One hidden forward reset and one hidden backward reset per batch.
                    self.assertEqual(actual.trusted_reset.reset_count, 8)
                self.assertFalse(list(Path(root).glob('**/e*/**/*.zip')))
                self.assertEqual(len(list(Path(root).glob('**/input/*.zip'))), 2)

    def test_security_rejects_undersized_ring(self):
        with self.assertRaises(RuntimeError):
            setup_crypto_context(Config(ring_dim=1024, chunk_size=4))

    def test_nn_rate_precedence(self):
        model = NeuralNetwork(self.spec)
        self.assertEqual(make_nn_optimizer(Config(nn_learning_rate=.02), model).lr, .02)
        self.assertEqual(make_nn_optimizer(Config(nn_learning_rate=.02, optimizer_lr=.03), model).lr, .03)

    def test_resident_nn_configuration_defaults_to_windowed_persistent_sessions(self):
        cfg = Config()
        self.assertTrue(cfg.nn_resident)
        self.assertEqual(cfg.nn_dataset_residency, "windowed")
        self.assertEqual(cfg.nn_window_batches, 2)
        self.assertEqual(cfg.nn_activation_transport, "native_protocol")
        self.assertTrue(cfg.nn_persistent_session)

    def test_resident_nn_configuration_rejects_invalid_window(self):
        with self.assertRaisesRegex(ValueError, "WINDOW_BATCHES"):
            Config(nn_window_batches=0)


def test_pool_replaces_encrypted_weights_and_nests_them_per_layer():
    from unittest.mock import MagicMock
    from heferl.fhe_nn_worker import NeuralWorkerPool

    class Handle:
        def __init__(self, value):
            self.value, self._finalizer = value, MagicMock()

    adapter = MagicMock()
    adapter.cc.import_many.side_effect = lambda payloads: [Handle(p) for p in payloads]
    adapter.cc.slots = 4
    adapter.polynomial_batch.return_value = ('loss', None)
    pool = NeuralWorkerPool(0, Config(), [adapter])
    spec_config = {'input_dim': 2, 'loss': 'mse', 'initialization_scale': 1.0, 'layers': [
        {'units': 2, 'activation': 'poly_tanh3'}, {'units': 1, 'activation': 'linear'}]}
    pool.load_weights(['old'] * 9, 0, 9, spec_config)
    old = pool.slots[0].parameters
    pool.load_weights(list(range(9)), 0, 9, spec_config)
    assert all(h._finalizer.call_count == 1 for h in old)
    pool._assign('b0')
    pool.slots[0].windows['b0'] = ['x0', 'x1', 'y']
    spec = {'input_dim': 2, 'layers': [{'units': 2, 'activation': 'poly_tanh3'}, {'units': 1}]}
    pool.resident_polynomial_batch('b0', spec, 3, 3)
    weights, biases = adapter.polynomial_batch.call_args.args[3:5]
    assert [[[h.value for h in row] for row in layer] for layer in weights] == [[[0, 1], [2, 3]], [[6], [7]]]
    assert [[h.value for h in layer] for layer in biases] == [[4, 5], [8]]
