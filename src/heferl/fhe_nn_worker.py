"""Stateless untrusted Ray actor for packed neural-network layers."""
import threading

import numpy as np
import ray
import time

from .fides_backend import FidesContext, worker_context
from .fhe_common import CFG, bundle_prefix
from .storage import get_fs, load_bundle_from_bucket, load_ciphertext_vector, serialize_ciphertext_vector
from .neural_network import FHEWorkerAdapter, NetworkSpec, bias_flags, nest_parameters
from .storage import (ciphertext_vector_files, deserialize_ciphertext_vector_bytes,
                      serialize_ciphertext_vector_bytes)
from .fhe_profile import PipelineProfiler


class _Slot:
    """One FIDES context with its resident state; the lock covers every operation on it."""
    def __init__(self, adapter):
        self.worker = adapter
        self.lock = threading.Lock()
        self.windows = {}
        self.tensors = {}
        self.loss_total = None
        self.layers = set()
        self.parameters = None  # Encrypted weights: flat GPU handles in parameter order.
        self.nested = None  # The same handles as ([layer][feature][unit], [layer][unit]).


class NeuralWorkerPool:
    """N independent GPU contexts behind the FHENeuralWorker interface.

    Windows are pinned to the least-loaded context when loaded, so the CPU-bound
    (de)serialization of different batches can run in parallel.
    """
    def __init__(self, worker_id, cfg, adapters, fs=None, profiler=None):
        self.worker_id, self.cfg, self.fs = worker_id, cfg, fs
        self.slots = [_Slot(adapter) for adapter in adapters]
        self.contexts = adapters
        self.worker = adapters[0]
        self.profiler = profiler or PipelineProfiler(
            cfg.profile_enabled, scope=f"nn-worker-{worker_id}")
        self._routes = {}
        self._routes_lock = threading.Lock()
        self.last_loss_levels = None
        self._train_marks = None  # (wall, native CPU per context) at begin_epoch

    def close(self):
        for adapter in self.contexts:
            close = getattr(adapter.cc, "close", None)
            if close is not None:
                close()

    def _slot(self, window_id):
        with self._routes_lock:
            return self.slots[self._routes[window_id]]

    def _assign(self, window_id):
        with self._routes_lock:
            if window_id not in self._routes:
                loads = [0] * len(self.slots)
                for index in self._routes.values():
                    loads[index] += 1
                self._routes[window_id] = loads.index(min(loads))
            return self.slots[self._routes[window_id]]

    def _sum_payloads(self, payloads):
        """Add serialized ciphertext vectors of several contexts on the CPU."""
        if len(payloads) == 1:
            return payloads[0]
        cpu = self.worker.cc.cpu
        totals = deserialize_ciphertext_vector_bytes(payloads[0])
        for other in payloads[1:]:
            values = deserialize_ciphertext_vector_bytes(other)
            if len(values) != len(totals):
                raise RuntimeError("Contexts returned different ciphertext counts")
            totals = [cpu.EvalAdd(a, b) for a, b in zip(totals, values)]
        return serialize_ciphertext_vector_bytes(totals)

    def _export_limbs(self):
        limbs = getattr(self.cfg, "nn_export_limbs", 0)
        return {"limbs": limbs} if limbs else {}

    def begin_epoch(self):
        self._train_marks = (time.perf_counter(), self._native_cpu())
        for slot in self.slots:
            with slot.lock:
                slot.worker.cc.nn_begin()
                slot.loss_total = None
                slot.layers = set()

    def finish_loss(self):
        payloads = []
        for slot in self.slots:
            with slot.lock:
                if slot.loss_total is None:
                    continue
                cc = slot.worker.cc
                value = cc.EvalSum(slot.loss_total, cc.slots)
                self.last_loss_levels = cc.levels_remaining(value)
                self.profiler.add('nn_polynomial_levels', 0.0,
                                  loss_levels_remaining=self.last_loss_levels)
                slot.loss_total = None
                payloads.append([cc.export(value)])
        if not payloads:
            raise RuntimeError('No polynomial loss accumulated')
        return self._sum_payloads(payloads)[0]

    def load_weights(self, payloads, block, count, spec_config):
        """Replace the encrypted model on every context; the worker never sees a plaintext weight.

        With block > 0 the payloads are block-packed (design B) and are expanded here to
        ``count`` broadcast ciphertexts, so affine and propagate are unchanged.
        """
        for slot in self.slots:
            with slot.lock:
                cc = slot.worker.cc
                with self.profiler.step('nn_weight_import', ciphertexts=len(payloads)):
                    imported = cc.import_many(payloads)
                if block:
                    with self.profiler.step('nn_weight_expand', ciphertexts=len(payloads),
                                            parameters=count, block=block):
                        spec = NetworkSpec.from_dict(spec_config)
                        # Complex slots pair two weights per slot (half the upload and rotations).
                        flags = bias_flags(spec) if getattr(self.cfg, 'ckks_complex', False) else None
                        if hasattr(cc, 'nn_expand_weights'):
                            parameters = cc.nn_expand_weights(imported, block, count, flags)
                        elif flags is not None:
                            parameters = slot.worker.expand_weights_paired(imported, cc.slots, block, count, flags)
                        else:
                            parameters = slot.worker.expand_weights(imported, cc.slots, block, count)
                    for value in imported:
                        value._finalizer()
                else:
                    parameters = imported
                previous, slot.parameters = slot.parameters, parameters
                slot.nested = nest_parameters(NetworkSpec.from_dict(spec_config), parameters)
                for value in previous or []:
                    value._finalizer()
                cc.flush_drops()
        return {'worker_id': self.worker_id, 'ciphertexts': len(payloads)}

    def _encrypted_model(self, slot):
        if slot.nested is None:
            raise RuntimeError('Encrypted NN weights were not loaded')
        return slot.nested

    def resident_polynomial_batch(self, window_id, spec_config, samples, total_samples):
        spec = NetworkSpec.from_dict(spec_config)
        slot = self._slot(window_id)
        with slot.lock:
            weights, biases = self._encrypted_model(slot)
            values = slot.windows[window_id]
            if not spec.polynomial_mode or len(values) != spec.input_dim + spec.layers[-1].units:
                raise ValueError('Polynomial window must contain features and encrypted targets')
            worker = slot.worker

            def accumulate(layer, *tensors):
                # _finish only visits contexts that accumulated the layer.
                slot.layers.add(layer)
                return worker.cc.nn_accumulate(layer, *tensors)
            with self.profiler.step('nn_polynomial_batch', window=window_id):
                loss, _ = worker.polynomial_batch(values[:spec.input_dim], values[spec.input_dim:],
                    spec, weights, biases, samples, total_samples, worker.cc.slots,
                    accumulate=accumulate)
                slot.loss_total = loss if slot.loss_total is None else worker.cc.EvalAdd(slot.loss_total, loss)
                worker.cc.synchronize()
        return {'worker_id': self.worker_id}

    def _native_cpu(self):
        return [slot.worker.cc.cpu_seconds() if isinstance(slot.worker.cc, FidesContext) else None
                for slot in self.slots]

    def _record_training_cpu(self):
        """Native worker CPU time against wall time from begin_epoch to the first reduce.

        CPU close to wall means the context is bound by the host, not the GPU.
        """
        marks, self._train_marks = self._train_marks, None
        if marks is None:
            return
        wall = time.perf_counter() - marks[0]
        for index, (before, now) in enumerate(zip(marks[1], self._native_cpu())):
            if before is not None and now is not None:
                self.profiler.add('nn_native_train_cpu', now - before, wall_seconds=wall, context=index)

    def _finish(self, layer, packed, bias_from=None):
        block = getattr(self.cfg, 'nn_pack_block', 0) if packed else 0
        if bias_from is not None and not block:
            raise ValueError('Paired gradients need block packing')
        self._record_training_cpu()
        payloads = []
        for slot in self.slots:
            with slot.lock:
                # A context that saw no batch this epoch has no accumulator.
                if layer not in slot.layers:
                    continue
                worker = slot.worker
                started = time.perf_counter()
                if block:
                    # One native request: partial slot-sum and block packing on the GPU.
                    values = (worker.cc.nn_finish_packed(layer, block) if bias_from is None
                              else worker.cc.nn_finish_packed(layer, block, bias_from=bias_from))
                else:
                    values = worker.cc.nn_finish(layer)
                    if packed:
                        values = worker.pack_scalars(values, worker.cc.slots)
                        worker.cc.synchronize()
                worker.cc.synchronize()
                self.profiler.add('nn_reduce_gpu', time.perf_counter() - started)
                started = time.perf_counter()
                payloads.append(worker.cc.export_many(values))
                self.profiler.add('nn_reduce_export_many', time.perf_counter() - started)
        if not payloads:
            raise RuntimeError(f"No context accumulated layer {layer}")
        started = time.perf_counter()
        total = self._sum_payloads(payloads)
        self.profiler.add('nn_reduce_cpu_sum', time.perf_counter() - started)
        return total

    def finish_layer(self, layer):
        with self.profiler.step("nn_reduce_export", layer=layer):
            return self._finish(layer, False)

    def finish_layer_packed(self, layer, bias_from=None):
        """bias_from set: paired layout (see decode_packed), values from it on are biases."""
        with self.profiler.step('nn_packed_reduce_export', layer=layer,
                                block=getattr(self.cfg, 'nn_pack_block', 0),
                                paired=bias_from is not None):
            return self._finish(layer, True, bias_from)

    def profile(self):
        return self.profiler.drain()

    def affine(self, input_key, output_key, input_units, weights, bias):
        slot = self.slots[0]
        with slot.lock:
            inputs = load_ciphertext_vector(self.fs, self.cfg.bucket, input_key, input_units)
            if isinstance(slot.worker.cc, FidesContext):
                inputs = slot.worker.cc.prepare_many(inputs)
            output = slot.worker.affine(inputs, weights, bias)
            serialize_ciphertext_vector(self.fs, output, self.cfg.bucket, output_key)
        return {"worker_id": self.worker_id, "outputs": len(output)}

    def backward(self, input_key, delta_key, gradient_key, previous_key,
                 input_units, output_units, weights, slots):
        slot = self.slots[0]
        with slot.lock:
            worker = slot.worker
            inputs = load_ciphertext_vector(self.fs, self.cfg.bucket, input_key, input_units)
            delta = load_ciphertext_vector(self.fs, self.cfg.bucket, delta_key, output_units)
            if isinstance(worker.cc, FidesContext):
                inputs = worker.cc.prepare_many(inputs)
                delta = worker.cc.prepare_many(delta)
            gradients = worker.weight_gradients(inputs, delta, slots)
            bias = [worker.cc.EvalSum(value, slots) for value in delta]
            serialize_ciphertext_vector(self.fs, [item for row in gradients for item in row] + bias,
                                        self.cfg.bucket, gradient_key)
            if previous_key:
                serialize_ciphertext_vector(self.fs, worker.propagate(delta, weights),
                                            self.cfg.bucket, previous_key)
        return {"worker_id": self.worker_id}

    def load_resident_window(self, window_id, input_key, input_units):
        """Load one encrypted feature window and retain its GPU handles."""
        slot = self._assign(window_id)
        with slot.lock:
            if not isinstance(slot.worker.cc, FidesContext):
                raise RuntimeError("resident NN windows require the fideslib backend")
            if window_id in slot.windows:
                return {"worker_id": self.worker_id, "window_id": window_id,
                        "reused": True, "features": len(slot.windows[window_id])}
            try:
                with self.profiler.step("nn_window_load", window=window_id):
                    with ciphertext_vector_files(self.fs, self.cfg.bucket, input_key, input_units) as paths:
                        with self.profiler.step("nn_native_load", window=window_id):
                            slot.windows[window_id] = slot.worker.cc.load_files_prefetched(paths, self.profiler)
            except BaseException:
                with self._routes_lock:
                    self._routes.pop(window_id, None)
                raise
        return {"worker_id": self.worker_id, "window_id": window_id,
                "reused": False, "features": input_units}

    def release_resident_window(self, window_id):
        with self._routes_lock:
            index = self._routes.get(window_id)
        if index is not None:
            slot = self.slots[index]
            with slot.lock:
                values = slot.windows.pop(window_id, None)
                if values is not None:
                    for value in values:
                        value._finalizer()
                for key in [key for key in slot.tensors if key[0] == window_id]:
                    for value in slot.tensors.pop(key):
                        value._finalizer()
                # Return the GPU memory now; otherwise it waits for the next request.
                slot.worker.cc.flush_drops()
            with self._routes_lock:
                self._routes.pop(window_id, None)
        return {"worker_id": self.worker_id, "window_id": window_id}

    def resident_affine(self, window_id, tensor_id, output_id, layer):
        """Run an affine layer on resident handles and export one layer batch."""
        slot = self._slot(window_id)
        with slot.lock:
            worker = slot.worker
            if not isinstance(worker.cc, FidesContext):
                raise RuntimeError("resident NN operations require the fideslib backend")
            inputs = slot.windows[window_id] if tensor_id is None else slot.tensors[
                (window_id, tensor_id)]
            # Complex slots: the coordinator encrypts each bias as b(1 + 1i), so adding it is exact.
            weights, biases = self._encrypted_model(slot)
            started = time.perf_counter()
            outputs = worker.affine(inputs, weights[layer], biases[layer])
            worker.cc.synchronize()
            self.profiler.add("nn_affine", time.perf_counter() - started)
            for value in slot.tensors.pop((window_id, output_id), []):
                value._finalizer()
            slot.tensors[(window_id, output_id)] = outputs
            with self.profiler.step("nn_affine_export"):
                # Only the trusted child decrypts these, so a reduced export is enough.
                values = worker.cc.export_many(outputs, **self._export_limbs())
        return {"worker_id": self.worker_id, "tensor_id": output_id, "values": values}

    def resident_import(self, window_id, tensor_id, values):
        """Import trusted-reset outputs into the resident GPU session."""
        slot = self._slot(window_id)
        with slot.lock:
            if not isinstance(slot.worker.cc, FidesContext):
                raise RuntimeError("resident NN operations require the fideslib backend")
            old = slot.tensors.pop((window_id, tensor_id), None)
            if old is not None:
                for value in old:
                    value._finalizer()
            with self.profiler.step("nn_reset_import"):
                slot.tensors[(window_id, tensor_id)] = slot.worker.cc.import_many(values)
        return {"worker_id": self.worker_id, "tensor_id": tensor_id,
                "values": len(values)}

    def resident_backward(self, window_id, input_tensor_id, delta_tensor_id, output_id, layer):
        """Compute resident encrypted gradients and the previous-layer delta."""
        slot = self._slot(window_id)
        with slot.lock:
            worker = slot.worker
            if not isinstance(worker.cc, FidesContext):
                raise RuntimeError("resident NN operations require the fideslib backend")
            inputs = slot.windows[window_id] if input_tensor_id is None else slot.tensors[
                (window_id, input_tensor_id)]
            delta = slot.tensors[(window_id, delta_tensor_id)]
            with self.profiler.step("nn_native_accumulate", layer=layer):
                worker.cc.nn_accumulate(layer, inputs, delta)
            slot.layers.add(layer)
            started = time.perf_counter()
            previous = worker.propagate(delta, self._encrypted_model(slot)[0][layer]) if output_id is not None else []
            worker.cc.synchronize()
            self.profiler.add("nn_propagate", time.perf_counter() - started)
            if output_id is not None:
                for value in slot.tensors.pop((window_id, output_id), []):
                    value._finalizer()
                slot.tensors[(window_id, output_id)] = previous
            return {
                "worker_id": self.worker_id,
                "values": [],
                "previous": worker.cc.export_many(previous, **self._export_limbs()),
            }


@ray.remote(resources={"fhe_worker": 1})
class FHENeuralWorker:
    def __init__(self, worker_id, cfg=CFG):
        self.worker_id, self.cfg, self.fs = worker_id, cfg, get_fs()
        cc, public_key = load_bundle_from_bucket(self.fs, cfg.bucket, bundle_prefix(cfg))
        count = max(1, getattr(cfg, "nn_gpu_contexts", 1))
        if getattr(cfg, "worker_backend", "openfhe") != "fideslib":
            count = 1
        adapters = []
        try:
            for _ in range(count):
                adapters.append(FHEWorkerAdapter(worker_context(cc, public_key, cfg)))
        except BaseException:
            for adapter in adapters:
                getattr(adapter.cc, "close", lambda: None)()
            raise
        self.pool = NeuralWorkerPool(worker_id, cfg, adapters, self.fs)
        self.worker = self.pool.worker

    def close(self):
        self.pool.close()

    def begin_epoch(self):
        return self.pool.begin_epoch()

    def finish_loss(self):
        return self.pool.finish_loss()

    def load_weights(self, payloads, block, count, spec_config):
        return self.pool.load_weights(payloads, block, count, spec_config)

    def resident_polynomial_batch(self, window_id, spec_config, samples, total_samples):
        return self.pool.resident_polynomial_batch(window_id, spec_config, samples, total_samples)

    def finish_layer(self, layer):
        return self.pool.finish_layer(layer)

    def finish_layer_packed(self, layer, bias_from=None):
        return self.pool.finish_layer_packed(layer, bias_from)

    def profile(self):
        return self.pool.profile()

    def affine(self, input_key, output_key, input_units, weights, bias):
        return self.pool.affine(input_key, output_key, input_units, weights, bias)

    def backward(self, input_key, delta_key, gradient_key, previous_key,
                 input_units, output_units, weights, slots):
        return self.pool.backward(input_key, delta_key, gradient_key, previous_key, input_units, output_units, weights, slots)

    def load_resident_window(self, window_id, input_key, input_units):
        return self.pool.load_resident_window(window_id, input_key, input_units)

    def release_resident_window(self, window_id):
        return self.pool.release_resident_window(window_id)

    def resident_affine(self, window_id, tensor_id, output_id, layer):
        return self.pool.resident_affine(window_id, tensor_id, output_id, layer)

    def resident_import(self, window_id, tensor_id, values):
        return self.pool.resident_import(window_id, tensor_id, values)

    def resident_backward(self, window_id, input_tensor_id, delta_tensor_id, output_id, layer):
        return self.pool.resident_backward(window_id, input_tensor_id, delta_tensor_id, output_id, layer)
