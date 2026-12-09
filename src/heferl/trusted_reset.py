"""Private CPU reset children. Never construct this service in a Ray actor."""
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
import fcntl
import os
import select
import struct
import subprocess
import threading
import time

import numpy as np

STEPS = ('deserialize', 'decrypt', 'decode', 'transform', 'encode', 'encrypt', 'serialize')
ACTIVATION_OPS = {'relu': 1, 'tanh': 2, 'sigmoid': 3, 'linear': 4}
# Output resets decrypt logits, apply the loss and return its output delta.
OUTPUT_OPS = {'output': 6, 'output_softmax_xent': 7, 'output_sigmoid_xent': 8}
# Softmax couples every unit of a row, so its request is never split by unit.
ROW_COUPLED_OPS = {7}
# Added to the operation code: the ciphertexts use complex slots, two real samples each.
COMPLEX_FLAG = 0x100


def output_operation(loss):
    """Trusted operation name for a network loss."""
    return 'output' if loss == 'mse' else 'output_' + loss


class _Process:
    def __init__(self, executable, bundle, threads=None):
        env = None
        if threads is not None:
            # OpenFHE parallelizes poorly at these ring sizes; parallelism comes
            # from independent children, so cap each child's OpenMP team.
            env = dict(os.environ, OMP_NUM_THREADS=str(threads))
        self.process = subprocess.Popen([executable], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, close_fds=True, env=env)
        # A 64 KB pipe stalls the child on every chunk while the driver waits for the GIL.
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                fcntl.fcntl(pipe.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)
            except (AttributeError, OSError):
                pass  # Not Linux, or above /proc/sys/fs/pipe-max-size: keep the default.
        try:
            for payload in bundle:
                self.frame(payload)
            self.process.stdin.flush()
            self.status()
        except BaseException:
            self.close()
            raise

    def read(self, n):
        """n bytes as a bytearray, read in place: readv copies without the GIL, nothing else copies."""
        buffer = bytearray(n)
        view, got = memoryview(buffer), 0
        deadline = time.monotonic() + 120
        while got < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                self.process.kill()
                raise RuntimeError('Trusted reset child timed out')
            count = os.readv(self.process.stdout.fileno(), [view[got:]])
            if not count:
                raise RuntimeError('Trusted reset child exited unexpectedly')
            got += count
        return buffer

    def frame(self, payload):
        self.process.stdin.write(struct.pack('=Q', len(payload)))
        self.process.stdin.write(payload)

    def read_frame(self):
        size, = struct.unpack('=Q', self.read(8))
        if not 0 < size <= 1 << 30:
            raise RuntimeError('Invalid trusted reset response size')
        return self.read(size)

    def status(self):
        status, = struct.unpack('=I', self.read(4))
        if status:
            raise RuntimeError('Trusted reset: ' + self.read_frame().decode('utf-8', errors='replace'))

    def reset(self, op, values, samples, slots, aux, denominator):
        """op may carry COMPLEX_FLAG; the response layout depends on the operation only."""
        if self.process.poll() is not None:
            raise RuntimeError('Trusted reset child is closed')
        self.process.stdin.write(struct.pack('=IIIId', op, samples, slots, len(values), denominator))
        for value in values:
            self.frame(value)
        self.process.stdin.write(aux)
        self.process.stdin.flush()
        self.status()
        numbers = struct.unpack('=8d', self.read(64))
        output = [self.read_frame() for _ in values]
        derivatives = None
        if op & 0xff <= 4:
            derivatives = np.frombuffer(self.read(8 * samples * len(values)), dtype='=f8').copy().reshape(len(values), samples)
        return dict(values=output, derivatives=derivatives, loss=numbers[-1],
                    timings=dict(zip(STEPS, numbers[:-1])))

    def close(self):
        if not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()


MAX_PROCESSES = 256


def default_threads(processes):
    """Split the coordinator's CPUs evenly across trusted children."""
    return max(1, (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                   else os.cpu_count() or 1) // processes)


class NativeTrustedReset:
    """Bounded native process pool; each child owns an independent CPU context.

    Each request is split into one job per ciphertext, so a four-unit layer
    occupies up to four children and concurrent batches fill the rest.
    Softmax output requests go to one child, which needs every unit at once.
    """
    def __init__(self, reset, executable, processes=1, threads=None):
        if not 1 <= processes <= MAX_PROCESSES:
            raise ValueError(f'FHE_NN_TRUSTED_PROCESSES must be between 1 and {MAX_PROCESSES}')
        if threads is not None and threads < 1:
            raise ValueError('FHE_NN_TRUSTED_THREADS must be positive')
        from openfhe import Serialize, BINARY
        # Keys travel only over anonymous pipes; no secret bundle is persisted.
        bundle = [Serialize(value, BINARY) for value in (reset.cc, reset.public_key, reset.secret_key)]
        self.slots = reset.slots
        self.complex_slots = getattr(reset, 'complex_slots', False)
        self.sample_capacity = getattr(reset, 'sample_capacity', reset.slots)
        self.reset_owner = reset
        self.threads = threads or default_threads(processes)
        self.children = []
        self.available = Queue()
        self.executor = ThreadPoolExecutor(max_workers=processes)
        # Start children concurrently; each initialization deserializes keys.
        starting = [self.executor.submit(_Process, executable, bundle, self.threads)
                    for _ in range(processes)]
        failure = None
        for future in starting:
            try:
                child = future.result()
            except BaseException as error:
                failure = failure or error
                continue
            self.children.append(child)
            self.available.put(child)
        if failure is not None:
            self.close()
            raise failure

    def submit(self, operation, values, samples, aux=None, denominator=1.0):
        if not values or not 0 < samples <= self.sample_capacity:
            raise ValueError('Trusted resets require ciphertexts and valid samples')
        op = ACTIVATION_OPS.get(operation, dict(OUTPUT_OPS, delta=5).get(operation))
        if op is None:
            raise ValueError('Unsupported trusted operation')
        if op >= 5:
            array = np.asarray(aux, dtype='=f8')
            if array.shape != (len(values), samples) or not np.isfinite(array).all():
                raise ValueError('Invalid trusted reset auxiliary dimensions/values')
            payload = array.tobytes()
        else:
            payload = b''
        if op not in OUTPUT_OPS.values():
            self.reset_owner.reset_count += 1
        flag = COMPLEX_FLAG if self.complex_slots else 0

        if op in ROW_COUPLED_OPS:
            def run_all():
                child = self.available.get()
                try:
                    return child.reset(op | flag, values, samples, self.slots, payload, denominator)
                finally:
                    self.available.put(child)
            return self.executor.submit(run_all)

        def run(index):
            child = self.available.get()
            try:
                aux = payload[index * 8 * samples:(index + 1) * 8 * samples]
                return child.reset(op | flag, values[index:index + 1], samples, self.slots, aux,
                                   denominator)
            finally:
                self.available.put(child)
        return _combine([self.executor.submit(run, index) for index in range(len(values))])

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        for child in self.children:
            child.close()


def _combine(parts):
    """One future for per-ciphertext jobs, preserving unit order."""
    combined = Future()
    remaining = [len(parts)]
    lock = threading.Lock()

    def done(_):
        with lock:
            remaining[0] -= 1
            if remaining[0]:
                return
        # Exceptions raised in a done-callback are swallowed; always resolve.
        try:
            responses = [part.result() for part in parts]
            timings = {step: sum(r['timings'].get(step, 0.0) for r in responses) for step in STEPS}
            derivatives = (None if responses[0]['derivatives'] is None else
                           np.concatenate([r['derivatives'] for r in responses]))
            result = dict(values=[v for r in responses for v in r['values']],
                          derivatives=derivatives,
                          loss=sum(r['loss'] for r in responses), timings=timings)
        except BaseException as error:
            combined.set_exception(error)
            return
        combined.set_result(result)
    for part in parts:
        part.add_done_callback(done)
    return combined


class PythonTrustedReset:
    """Reference path using the same interface, on the owning coordinator thread."""
    def __init__(self, reset, profiler):
        self.reset, self.profiler = reset, profiler

    def submit(self, operation, values, samples, aux=None, denominator=1.0):
        from .storage import deserialize_ciphertext_vector_bytes, serialize_ciphertext_vector_bytes
        with self.profiler.step('trusted_deserialize'):
            inputs = deserialize_ciphertext_vector_bytes(values)
        derivatives, loss = None, 0.0
        if operation == 'delta':
            output = self.reset.reset_delta(inputs, aux, samples)
        elif operation == 'output':
            prediction = np.array([self.reset._decrypt(v, samples) for v in inputs])
            with self.profiler.step('trusted_transform'):
                error = prediction - np.asarray(aux)
                loss = float(np.sum(error ** 2))
                delta = 2 * error / denominator
            output = [self.reset.encrypt_vector(v, conj=True) for v in delta]
        elif operation in OUTPUT_OPS:
            from .neural_network import loss_terms
            logits = np.array([self.reset._decrypt(v, samples) for v in inputs])
            with self.profiler.step('trusted_transform'):
                # Rows are samples here; units are stored one per ciphertext.
                loss, delta = loss_terms(operation.removeprefix('output_'), logits.T,
                                         np.asarray(aux).T, denominator)
            output = [self.reset.encrypt_vector(v, conj=True) for v in delta.T]
        else:
            output, derivatives = self.reset.activate(inputs, operation, samples)
        with self.profiler.step('trusted_serialize'):
            result = dict(values=serialize_ciphertext_vector_bytes(output),
                          derivatives=derivatives, loss=loss)
        future = Future()
        future.set_result(result)
        return future

    def close(self):
        pass
