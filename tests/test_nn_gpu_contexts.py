"""Multi-context GPU actor logic, exercised with fake FIDES contexts (no Ray, no GPU)."""
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from openfhe import CCParamsCKKSRNS, GenCryptoContext, PKESchemeFeature, SecurityLevel

from heferl import fhe_nn_worker
from heferl.fhe_common import Config
from heferl.fhe_nn_worker import NeuralWorkerPool
from heferl.fhe_profile import PipelineProfiler
from heferl.fides_backend import FidesContext
from heferl.neural_network import FHEWorkerAdapter
from heferl.storage import deserialize_ciphertext_bytes, serialize_ciphertext_bytes


def _local_context():
    params = CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(1)
    params.SetScalingModSize(40)
    params.SetRingDim(1024)
    params.SetBatchSize(8)
    params.SetSecurityLevel(SecurityLevel.HEStd_NotSet)
    cc = GenCryptoContext(params)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    return cc, cc.KeyGen()


CC, KEYS = _local_context()


def encrypt(values):
    return serialize_ciphertext_bytes(CC.Encrypt(KEYS.publicKey, CC.MakeCKKSPackedPlaintext(values)))


def decrypt(payload, count):
    plain = CC.Decrypt(deserialize_ciphertext_bytes(payload), KEYS.secretKey)
    plain.SetLength(count)
    return np.array(plain.GetRealPackedValue())


class Handle:
    def __init__(self, payload=None):
        self.payload = payload

    def _finalizer(self):
        pass


class FakeFides(FidesContext):
    """Records calls; ciphertext handles carry real serialized payloads."""
    def __init__(self, layer_values=None, delay=0.0):
        self.cpu, self.slots = CC, 8
        self.layer_values, self.delay = layer_values or {}, delay
        self.begun = 0
        self.finished = []
        self.export_kwargs = []
        self.closed = False
        self.active = 0
        self.max_active = 0
        self.spans = []

    def _busy(self):
        started = time.monotonic()
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.active -= 1
        self.spans.append((started, time.monotonic()))

    def nn_begin(self):
        self.begun += 1

    def nn_accumulate(self, layer, features, delta):
        pass

    def nn_finish(self, layer):
        self.finished.append(layer)
        if layer not in self.layer_values:
            raise RuntimeError("no accumulator")
        return [Handle(encrypt(v)) for v in self.layer_values[layer]]

    def nn_finish_packed(self, layer, block, bias_from=None):
        self.finished.append((layer, block) if bias_from is None else (layer, block, bias_from))
        if layer not in self.layer_values:
            raise RuntimeError("no accumulator")
        return [Handle(encrypt(v)) for v in self.layer_values[layer]]

    def nn_expand_weights(self, packed, block, count, flags=None):
        self.expanded = (len(packed), block, count)
        self.flags = flags
        return [Handle(b"w") for _ in range(count)]

    def export_many(self, values, limbs=None):
        self.export_kwargs.append(limbs)
        return [value.payload or b"x" for value in values]

    def EvalSum(self, value, slots):
        return value

    def synchronize(self):
        pass

    def load_files_prefetched(self, paths, profiler, **metadata):
        self._busy()
        return [Handle() for _ in paths]

    def import_many(self, payloads, profiler=None, **metadata):
        return [Handle(p) for p in payloads]

    def flush_drops(self):
        pass

    def close(self):
        self.closed = True


class StubAdapter(FHEWorkerAdapter):
    def affine(self, inputs, weights, bias):
        return [Handle(b"affine") for _ in range(weights.shape[1])]

    def propagate(self, delta, weights):
        return [Handle(b"prev")]

    def weight_gradients(self, inputs, delta, slots):
        return [[Handle(b"grad")]]

    def pack_scalars(self, values, slots):
        return values


@contextmanager
def fake_files(fs, bucket, key, count):
    yield [f"{key}-{i}" for i in range(count)]


SPEC_3 = {'input_dim': 2, 'loss': 'mse', 'initialization_scale': 1.0,
          'layers': [{'units': 1, 'activation': 'linear'}]}  # 2 weights + 1 bias
SPEC_2 = dict(SPEC_3, input_dim=1)


def make_pool(*contexts, limbs=0, block=0):
    cfg = SimpleNamespace(profile_enabled=True, nn_export_limbs=limbs, bucket="b", nn_pack_block=block)
    pool = NeuralWorkerPool(0, cfg, [StubAdapter(cc) for cc in contexts])
    for slot in pool.slots:  # stands in for load_weights: a one-layer model the fakes accept
        slot.nested = ([np.ones((2, 1))], [np.zeros(1)])
    return pool


class GpuContextPoolTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(fhe_nn_worker, "ciphertext_vector_files", fake_files)
        patcher.start()
        self.addCleanup(patcher.stop)

    def load(self, pool, *windows):
        for window in windows:
            pool.load_resident_window(window, f"k{window}", 2)

    def test_windows_balance_route_and_release(self):
        pool = make_pool(FakeFides(), FakeFides())
        self.load(pool, "w0", "w1", "w2", "w3")
        self.assertEqual([len(s.windows) for s in pool.slots], [2, 2])
        self.assertEqual(pool._routes["w0"], 0)
        self.assertEqual(pool._routes["w1"], 1)
        self.assertTrue(pool.load_resident_window("w1", "k", 2)["reused"])
        pool.release_resident_window("w0")
        self.assertNotIn("w0", pool._routes)
        self.assertEqual(len(pool.slots[0].windows), 1)
        self.load(pool, "w4")  # fills the context that just lost a window
        self.assertEqual(pool._routes["w4"], 0)
        with self.assertRaises(KeyError):
            pool.resident_affine("missing", None, "z0", 0)
        pool.release_resident_window("missing")

    def test_failed_load_frees_route(self):
        context = FakeFides()
        pool = make_pool(context)
        context.load_files_prefetched = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertRaises(RuntimeError):
            self.load(pool, "w0")
        self.assertNotIn("w0", pool._routes)
        self.assertFalse(pool.slots[0].lock.locked())

    def accumulate(self, pool, window, layer=0):
        pool.resident_affine(window, None, "z0", 0)
        pool.resident_import(window, "delta", [b"d"])
        pool.resident_backward(window, None, "delta", None, layer)

    def test_aggregated_finish_equals_single_context(self):
        a, b = [1.0, 2.0, 3.0], [0.5, -1.0, 4.0]
        single = make_pool(FakeFides({0: [a, b]}))
        self.load(single, "w0")
        self.accumulate(single, "w0")
        expected = [decrypt(p, 3) for p in single.finish_layer(0)]

        pair = make_pool(FakeFides({0: [a]}), FakeFides({0: [b]}))
        self.load(pair, "w0", "w1")
        self.accumulate(pair, "w0")
        self.accumulate(pair, "w1")
        total = pair.finish_layer(0)
        self.assertEqual(len(total), 1)
        np.testing.assert_allclose(decrypt(total[0], 3), np.array(a) + np.array(b), atol=1e-4)
        np.testing.assert_allclose(expected[0], a, atol=1e-4)

    def test_packed_finish_and_single_contributor_is_passthrough(self):
        pool = make_pool(FakeFides({0: [[1.0]]}), FakeFides())
        self.load(pool, "w0")
        self.accumulate(pool, "w0")
        with patch.object(fhe_nn_worker, "deserialize_ciphertext_vector_bytes") as deserialize:
            payload = pool.finish_layer_packed(0)
            deserialize.assert_not_called()
        np.testing.assert_allclose(decrypt(payload[0], 1), [1.0], atol=1e-4)

    def test_polynomial_batches_register_layers_for_epoch_end(self):
        # Regression: the polynomial path accumulates through polynomial_batch,
        # which must mark the layers so finish_layer visits the context.
        pool = make_pool(FakeFides({0: [[2.0]], 1: [[3.0]]}))
        self.load(pool, "w0")
        spec = {"input_dim": 1, "initialization_scale": 0.25, "layers": [
            {"units": 1, "activation": "poly_tanh3"}, {"units": 1, "activation": "linear"}]}

        def polynomial_batch(self, features, targets, spec, weights, biases, samples, total, slots,
                             accumulate=None):
            for layer in (1, 0):
                accumulate(layer, [Handle()], [Handle()])
            return Handle(encrypt([1.0])), None
        pool.slots[0].windows["w0"] = [Handle(), Handle()]
        with patch.object(StubAdapter, "polynomial_batch", polynomial_batch):
            pool.resident_polynomial_batch("w0", spec, 3, 3)
        np.testing.assert_allclose(decrypt(pool.finish_layer(0)[0], 1), [2.0], atol=1e-4)
        np.testing.assert_allclose(decrypt(pool.finish_layer_packed(1)[0], 1), [3.0], atol=1e-4)

    def test_actor_options_merge_gpu_and_concurrency(self):
        from heferl.fhe_server import _nn_actor
        cfg = Config(worker_backend="fideslib", nn_gpu_contexts=3)
        actor = _nn_actor(cfg)  # no Ray cluster needed to build the wrapper
        self.assertTrue(hasattr(actor, "remote"))
        single = _nn_actor(Config(worker_backend="fideslib"))
        self.assertTrue(hasattr(single, "remote"))

    def test_idle_context_is_skipped_and_epoch_resets(self):
        busy, idle = FakeFides({0: [[2.0]]}), FakeFides()
        pool = make_pool(busy, idle)
        pool.begin_epoch()
        self.assertEqual((busy.begun, idle.begun), (1, 1))
        self.load(pool, "w0")
        self.accumulate(pool, "w0")
        pool.finish_layer(0)
        self.assertEqual(idle.finished, [])
        pool.begin_epoch()
        with self.assertRaises(RuntimeError):
            pool.finish_layer(0)
        self.assertEqual(busy.finished, [0])

    def test_finish_failure_releases_locks(self):
        context = FakeFides()
        pool = make_pool(context)
        self.load(pool, "w0")
        pool.slots[0].layers.add(7)
        with self.assertRaises(RuntimeError):
            pool.finish_layer(7)
        self.assertFalse(pool.slots[0].lock.locked())

    def test_loss_is_summed_across_contexts(self):
        pool = make_pool(FakeFides(), FakeFides())
        for slot, value in zip(pool.slots, ([1.0], [2.5])):
            slot.loss_total = Handle(encrypt(value))
            slot.worker.cc.EvalSum = lambda handle, n: handle
            slot.worker.cc.export = lambda handle: handle.payload
            slot.worker.cc.levels_remaining = lambda handle: 1
        np.testing.assert_allclose(decrypt(pool.finish_loss(), 1), [3.5], atol=1e-4)
        with self.assertRaises(RuntimeError):
            pool.finish_loss()

    def test_different_contexts_overlap_same_context_serializes(self):
        contexts = [FakeFides(delay=0.15), FakeFides(delay=0.15)]
        pool = make_pool(*contexts)
        pool._assign("a"), pool._assign("b"), pool._assign("c")  # a->0, b->1, c->0

        def run(window):
            pool.load_resident_window(window, "k", 1)

        def timed(windows):
            threads = [threading.Thread(target=run, args=(w,)) for w in windows]
            started = time.monotonic()
            [t.start() for t in threads]
            [t.join() for t in threads]
            return time.monotonic() - started

        self.assertLess(timed(["a", "b"]), 0.28)
        self.assertEqual([c.max_active for c in contexts], [1, 1])
        pool._routes["d"] = 0
        self.assertGreaterEqual(timed(["c", "d"]), 0.28)  # both pinned to context 0
        self.assertEqual(contexts[0].max_active, 1)

    def test_export_limbs_plumbing(self):
        reduced = FakeFides()
        pool = make_pool(reduced, limbs=2)
        self.load(pool, "w0")
        pool.resident_affine("w0", None, "z0", 0)
        pool.resident_import("w0", "delta", [b"d"])
        pool.resident_backward("w0", None, "delta", "p", 0)
        # affine and previous are reduced; gradients stay on the GPU until the epoch-end reduce
        self.assertEqual(reduced.export_kwargs, [2, 2])

        full = FakeFides()
        pool = make_pool(full)
        self.load(pool, "w0")
        pool.resident_affine("w0", None, "z0", 0)
        self.assertEqual(full.export_kwargs, [None])

    def test_close_closes_every_context(self):
        contexts = [FakeFides(), FakeFides(), FakeFides()]
        make_pool(*contexts).close()
        self.assertTrue(all(c.closed for c in contexts))

    def test_config_defaults_and_validation(self):
        cfg = Config()
        self.assertEqual((cfg.nn_gpu_contexts, cfg.nn_export_limbs), (1, 1))
        with patch.dict("os.environ", {"FHE_NN_GPU_CONTEXTS": "0"}):
            with self.assertRaises(ValueError):
                Config()
        with patch.dict("os.environ", {"FHE_NN_EXPORT_LIMBS": "-1"}):
            with self.assertRaises(ValueError):
                Config()
        with patch.dict("os.environ", {"FHE_NN_GPU_CONTEXTS": "3", "FHE_NN_EXPORT_LIMBS": "1"}):
            cfg = Config()
            self.assertEqual((cfg.nn_gpu_contexts, cfg.nn_export_limbs), (3, 1))


class ProfilerThreadTests(unittest.TestCase):
    def test_nested_steps_do_not_cross_link_between_threads(self):
        profiler = PipelineProfiler()
        barrier = threading.Barrier(2)

        def nest(outer, inner):
            with profiler.step(outer):
                barrier.wait()
                with profiler.step(inner):
                    barrier.wait()

        threads = [threading.Thread(target=nest, args=("o1", "i1")),
                   threading.Thread(target=nest, args=("o2", "i2"))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        parents = {e["operation"]: e["parent_operation"] for e in profiler.events}
        self.assertEqual(parents, {"o1": None, "i1": "o1", "o2": None, "i2": "o2"})
        profiler.add("x", 0.0)
        self.assertIsNone(profiler.events[-1]["parent_operation"])


if __name__ == "__main__":
    unittest.main()

    def test_block_packed_finish_uses_one_native_request_per_context(self):
        a, b = [1.0, 2.0, 3.0], [0.5, -1.0, 4.0]
        first, second = FakeFides({0: [a]}), FakeFides({0: [b]})
        pool = make_pool(first, second, block=4)
        self.load(pool, "w0", "w1")
        self.accumulate(pool, "w0")
        self.accumulate(pool, "w1")
        with patch.object(StubAdapter, "pack_scalars", side_effect=AssertionError("Python pack")):
            total = pool.finish_layer_packed(0)
        self.assertEqual((first.finished, second.finished), ([(0, 4)], [(0, 4)]))
        np.testing.assert_allclose(decrypt(total[0], 3), np.add(a, b), atol=1e-4)
        event = [e for e in pool.profiler.events if e["step"] == "nn_packed_reduce_export"][-1]
        self.assertEqual(event["block"], 4)

    def test_paired_finish_passes_the_bias_index_and_needs_a_block(self):
        context = FakeFides({0: [[1.0, 2.0]]})
        pool = make_pool(context, block=4)
        self.load(pool, "w0")
        self.accumulate(pool, "w0")
        pool.finish_layer_packed(0, 6)
        self.assertEqual(context.finished, [(0, 4, 6)])
        event = [e for e in pool.profiler.events if e["step"] == "nn_packed_reduce_export"][-1]
        self.assertTrue(event["paired"])
        with self.assertRaises(ValueError):
            make_pool(context).finish_layer_packed(0, 6)

    def test_block_weights_are_expanded_on_every_context(self):
        contexts = FakeFides(), FakeFides()
        pool = make_pool(*contexts)
        pool.load_weights([b"p0", b"p1"], 4, 3, SPEC_3)
        for context, slot in zip(contexts, pool.slots):
            self.assertEqual(context.expanded, (2, 4, 3))
            self.assertEqual(len(slot.parameters), 3)
        pool.load_weights([b"a", b"b"], 0, 2, SPEC_2)
        self.assertEqual([h.payload for h in pool.slots[0].parameters], [b"a", b"b"])
