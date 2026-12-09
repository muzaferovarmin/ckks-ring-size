"""Complex CKKS slots: two real samples per slot, conjugated backward deltas."""
import unittest

import numpy as np

from heferl.fhe_common import Config
from heferl.fhe_profile import PipelineProfiler
from heferl.fhe_server import setup_crypto_context
from heferl.neural_network import FHENeuralNetwork, LayerSpec, NetworkSpec
from heferl.trusted_reset import PythonTrustedReset, COMPLEX_FLAG, NativeTrustedReset

SLOTS = 8


class ComplexSlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Config(training_mode='nn', ring_dim=16384, chunk_size=SLOTS, compute_depth_per_round=2,
                     scaling_mod_size=40, first_mod_size=50, ckks_complex=True,
                     worker_backend='fideslib')  # adds the conjugation key
        cls.cfg = cfg
        cc, cls.keys = setup_crypto_context(cfg)
        spec = NetworkSpec(2, (LayerSpec(2, 'tanh'), LayerSpec(1)), .25)
        cls.model = FHENeuralNetwork(spec, cc, cls.keys, SLOTS, seed=1, complex_slots=True)
        cls.reset = cls.model.trusted_reset
        cls.cc = cc

    def test_capacity_and_config(self):
        self.assertEqual(self.reset.sample_capacity, 2 * SLOTS)
        self.assertEqual(self.cfg.sample_capacity, 2 * SLOTS)

    def test_two_samples_per_slot_round_trip(self):
        values = np.random.default_rng(0).normal(size=2 * SLOTS - 3)
        for conj in (False, True):
            ct = self.reset.encrypt_vector(values, conj=conj)
            np.testing.assert_allclose(self.reset._decrypt(ct, len(values), conj=conj), values, atol=1e-6)
        # Read with the wrong convention, only the second half flips sign.
        ct = self.reset.encrypt_vector(values, conj=True)
        wrong = self.reset._decrypt(ct, len(values))
        np.testing.assert_allclose(wrong[:SLOTS], values[:SLOTS], atol=1e-6)
        np.testing.assert_allclose(wrong[SLOTS:], -values[SLOTS:], atol=1e-6)

    def test_too_many_samples_is_rejected(self):
        with self.assertRaises(ValueError):
            self.reset.encrypt_vector(np.zeros(2 * SLOTS + 1))

    def test_unit_ciphertext_is_one_plus_one_i(self):
        slots = self.reset._decrypt_slots(self.reset.encrypt_unit(), SLOTS)
        np.testing.assert_allclose(slots, np.full(SLOTS, 1 + 1j), atol=1e-6)

    def test_encrypted_weights_affine_matches_plaintext_for_both_samples_of_a_slot(self):
        # Weights are real broadcasts, biases are encrypted as b(1 + 1i): both samples of a slot
        # see the same affine map.
        from heferl.neural_network import nest_parameters
        model, reset = self.model, self.reset
        X = np.random.default_rng(5).normal(size=(2 * SLOTS - 2, 2))
        inputs = [reset.encrypt_vector(X[:, f]) for f in range(2)]
        weights, biases = nest_parameters(model.spec, model.encrypt_parameters(0))
        outputs = model.worker.affine(inputs, weights[0], biases[0])
        expected = X @ model.weights[0] + model.biases[0]
        for unit, ct in enumerate(outputs):
            np.testing.assert_allclose(reset._decrypt(ct, len(X)), expected[:, unit], atol=1e-4)

    def test_paired_weight_upload_expands_to_real_weights_and_complex_biases(self):
        from heferl.neural_network import bias_flags
        model, reset = self.model, self.reset
        values, flags = model.parameter_vector(), bias_flags(model.spec)
        for block in (2, 4):
            packed = model.encrypt_parameters(block)
            self.assertEqual(len(packed), -(-(-(-len(values) // 2)) // (SLOTS // block)))
            expanded = model.worker.expand_weights_paired(packed, SLOTS, block, len(values), flags)
            for value, flag, ct in zip(values, flags, expanded):
                plain = self.cc.Decrypt(self.keys.secretKey, ct)  # no headroom guard: the reference spends levels
                plain.SetLength(SLOTS)
                slots = np.asarray(plain.GetCKKSPackedValue())
                np.testing.assert_allclose(slots, np.full(SLOTS, value * (1 + 1j if flag else 1)), atol=1e-4)

    def test_gradient_is_real_part_of_feature_times_conjugated_delta(self):
        rng = np.random.default_rng(3)
        x, d = rng.normal(size=2 * SLOTS), rng.normal(size=2 * SLOTS)
        cc, reset = self.cc, self.reset
        product = cc.EvalMult(reset.encrypt_vector(x), reset.encrypt_vector(d, conj=True))
        total = cc.EvalSum(product, SLOTS)
        weight_gradient = reset._decrypt_slots(total, 1)[0].real
        self.assertAlmostEqual(weight_gradient, float(x @ d), places=5)
        bias_total = reset._decrypt_slots(cc.EvalSum(reset.encrypt_vector(d, conj=True), SLOTS), 1)[0]
        self.assertAlmostEqual(bias_total.real - bias_total.imag, float(d.sum()), places=5)

    def test_decode_packed_uses_real_for_weights_and_real_minus_imag_for_bias(self):
        packed = self.cc.Encrypt(self.keys.publicKey, self.cc.MakeCKKSPackedPlaintext(
            [3 + 2j, 5 + 1j, 7 + 0j] + [0j] * (SLOTS - 3)))
        flat = self.model.decode_packed([packed], 3, 1, 2)
        np.testing.assert_allclose(flat, [3.0, 5.0, 7.0 - 0.0], atol=1e-6)
        flat = self.model.decode_packed([packed], 3, 1, 1)
        np.testing.assert_allclose(flat, [3.0, 5.0 - 1.0, 7.0], atol=1e-6)

    def test_python_reset_ops_keep_the_conjugation_convention(self):
        service = PythonTrustedReset(self.reset, PipelineProfiler(False))
        from heferl.storage import deserialize_ciphertext_vector_bytes, serialize_ciphertext_vector_bytes
        rng = np.random.default_rng(5)
        z = rng.normal(size=2 * SLOTS - 2)
        target = rng.normal(size=2 * SLOTS - 2)
        payload = serialize_ciphertext_vector_bytes([self.reset.encrypt_vector(z)])
        out = service.submit('output', payload, len(z), target[None, :], 4.0).result()
        delta = self.reset._decrypt(deserialize_ciphertext_vector_bytes(out['values'])[0], len(z), conj=True)
        np.testing.assert_allclose(delta, 2 * (z - target) / 4.0, atol=1e-6)
        # The delta op reads and writes conjugated slots and multiplies by a real derivative.
        derivative = rng.uniform(.5, 1.5, size=len(z))
        stored = serialize_ciphertext_vector_bytes([self.reset.encrypt_vector(z, conj=True)])
        out = service.submit('delta', stored, len(z), derivative[None, :]).result()
        result = self.reset._decrypt(deserialize_ciphertext_vector_bytes(out['values'])[0], len(z), conj=True)
        np.testing.assert_allclose(result, z * derivative, atol=1e-6)

    def test_native_requests_carry_the_complex_flag(self):
        sent = []

        class Child:
            def reset(self, op, values, samples, slots, aux, denominator):
                sent.append((op, samples))
                return dict(values=values, derivatives=None, loss=0.0, timings={})

        service = object.__new__(NativeTrustedReset)
        from queue import Queue
        from concurrent.futures import ThreadPoolExecutor
        service.slots, service.complex_slots, service.sample_capacity = SLOTS, True, 2 * SLOTS
        service.reset_owner = self.reset
        service.executor = ThreadPoolExecutor(1)
        service.available = Queue()
        service.available.put(Child())
        service.submit('tanh', [b'x'], 2 * SLOTS).result()
        self.assertEqual(sent, [(2 | COMPLEX_FLAG, 2 * SLOTS)])
        with self.assertRaises(ValueError):
            service.submit('tanh', [b'x'], 2 * SLOTS + 1)
        service.executor.shutdown()


if __name__ == '__main__':
    unittest.main()
